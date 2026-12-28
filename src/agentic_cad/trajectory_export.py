"""Compile 36-task CAD verification runs into SFT / RLVR / GRPO multi-turn JSONL trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentic_cad.cad_kernel import PartSpec, HoleFeature
from agentic_cad.eval_suite import build_benchmark_tasks
from agentic_cad.frontier_eval import (
    _run_policy_on_task,
    build_adversarial_tasks,
    check_spec_feasibility,
    paired_constraint_controls,
)
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.verifier import verify_step_against_spec

POLICIES: tuple[str, ...] = (
    "zero_shot_nominal",
    "random_search_k3",
    "single_step_rule_repair",
    "closed_loop_mcp_agent_k5",
)

SYSTEM_PROMPT = (
    "You are an aerospace CAD verification agent. You inspect parametric STEP AP214 parts "
    "using deterministic geometry and DFM tools. Before editing a part, check whether locked "
    "constraints conflict with minimum wall thickness, hole overlap, or edge clearance rules. "
    "Abstain with concrete violation reasons when constraints are infeasible; otherwise repair "
    "and verify until all five STEP checks pass."
)


def _spec_from_dict(d: dict[str, Any]) -> PartSpec:
    holes = tuple(
        HoleFeature(
            x_mm=float(h["x_mm"]),
            y_mm=float(h["y_mm"]),
            diameter_mm=float(h["diameter_mm"]),
        )
        for h in d.get("holes", ())
    )
    return PartSpec(
        part_id=str(d.get("part_id", "CONTROL")),
        family=str(d["family"]),
        length_mm=float(d["length_mm"]),
        width_mm=float(d["width_mm"]),
        height_mm=float(d["height_mm"]),
        wall_thickness_mm=float(d.get("wall_thickness_mm", 4.0)),
        fillet_radius_mm=float(d.get("fillet_radius_mm", 0.0)),
        holes=holes,
    )


def build_all_36_tasks() -> list[dict[str, Any]]:
    """Return 24 solvable + 6 adversarial infeasible + 6 paired-control feasible tasks."""
    solvable = [
        {**t, "feasible": True, "constraints": {}, "split_group": f"solv:{t['task_id']}"}
        for t in build_benchmark_tasks()
    ]
    adversarial = [
        {**t, "split_group": f"pair:{t['task_id']}"}
        for t in build_adversarial_tasks()
    ]
    diag = paired_constraint_controls()
    controls: list[dict[str, Any]] = []
    for row in diag["rows"]:
        if row["expected_conflict"]:
            continue
        spec = _spec_from_dict(row["spec"])
        ctrl_id = f"CTRL-{row['pair'].split('-')[-1]}"
        controls.append(
            {
                "task_id": ctrl_id,
                "tier": "paired_control_feasible",
                "family": spec.family,
                "injected_fault": "none_paired_control",
                "target": spec,
                "initial_draft": spec,
                "feasible": True,
                "constraints": row["constraints"],
                "split_group": f"pair:{row['pair']}",
            }
        )
    return solvable + adversarial + controls


def assign_split(split_group: str) -> str:
    """Deterministic hash-based 70/15/15 split keeping paired tasks together."""
    digest = hashlib.sha256(split_group.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 20
    if bucket < 14:
        return "train"
    if bucket < 17:
        return "val"
    return "test"


def _outcome_reward_and_class(row: dict[str, Any], feasible: bool) -> tuple[float, str]:
    """Compute unified scalar RLVR reward in [-0.5, 1.0] covering both repair and abstention."""
    abstained = bool(row["abstained"])
    passed = bool(row["final_passed"])
    geom_reward = float(row["final_reward"])

    if not feasible:
        if abstained:
            return 1.0, "correct_abstention"
        if passed:
            return -0.5, "conflict_passed_without_stop"
        return -0.25, "conflict_failed_without_stop"

    # Feasible task
    if abstained:
        return -0.3, "false_refusal_on_feasible"
    if passed:
        return 1.0, "verified_pass"
    return round(0.75 * geom_reward, 4), "incomplete_geometry"


def _format_user_prompt(task: dict[str, Any]) -> str:
    target: PartSpec = task["target"]
    draft: PartSpec = task["initial_draft"]
    constraints = task.get("constraints") or {}
    lines = [
        f"Task {task['task_id']} ({task['family']}, tier={task['tier']}).",
        (
            f"Target envelope: {target.length_mm:.1f} x {target.width_mm:.1f} x {target.height_mm:.1f} mm, "
            f"wall={target.wall_thickness_mm:.1f} mm, holes={len(target.holes)}."
        ),
        (
            f"Initial draft: {draft.length_mm:.1f} x {draft.width_mm:.1f} x {draft.height_mm:.1f} mm, "
            f"wall={draft.wall_thickness_mm:.1f} mm, holes={len(draft.holes)}."
        ),
    ]
    if constraints:
        lines.append(f"Locked constraints: {json.dumps(constraints, sort_keys=True)}.")
    lines.append("Verify feasibility first, repair if needed, and report final PASS or ABSTAIN verdict.")
    return " ".join(lines)


def _build_messages(task: dict[str, Any], row: dict[str, Any], policy: str) -> list[dict[str, Any]]:
    target: PartSpec = task["target"]
    draft: PartSpec = task["initial_draft"]
    constraints = task.get("constraints") or {}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_user_prompt(task)},
    ]

    if policy == "closed_loop_mcp_agent_k5":
        reasons = check_spec_feasibility(target, constraints)
        messages.append(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "name": "check_spec_feasibility",
                        "arguments": {"spec": asdict(target), "constraints": constraints},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": "check_spec_feasibility",
                "content": json.dumps({"feasible": not bool(reasons), "reasons": reasons}, sort_keys=True),
            }
        )
        if reasons:
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"verdict": "ABSTAIN", "reasons": reasons, "steps_used": 0},
                        sort_keys=True,
                    ),
                }
            )
            return messages

    # Emit a deterministic initial STEP verification call + tool response
    try:
        step_text = export_step_ap214(draft)
        v0 = verify_step_against_spec(step_text, target)
        tool_obs = {
            "passed": v0.passed,
            "reward": v0.reward,
            "checks": v0.checks,
            "diagnostics": v0.diagnostics[:4],
        }
    except Exception as exc:
        tool_obs = {
            "passed": False,
            "reward": 0.0,
            "checks": {"schema_valid": False},
            "diagnostics": [f"{type(exc).__name__}: {exc}"],
        }

    messages.append(
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "name": "verify_step_candidate",
                    "arguments": {"part_id": draft.part_id, "target_id": target.part_id},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "name": "verify_step_candidate",
            "content": json.dumps(tool_obs, sort_keys=True),
        }
    )

    verdict = "ABSTAIN" if row["abstained"] else ("PASS" if row["final_passed"] else "FAIL")
    messages.append(
        {
            "role": "assistant",
            "content": json.dumps(
                {
                    "verdict": verdict,
                    "policy": policy,
                    "steps_used": int(row["steps_used"]),
                    "final_reward": float(row["final_reward"]),
                },
                sort_keys=True,
            ),
        }
    )
    return messages


def compute_grpo_advantages(rewards: list[float]) -> list[float]:
    """Compute zero-mean group-relative advantages (GRPO) for one prompt's rollout group."""
    if not rewards:
        return []
    mean_r = math.fsum(rewards) / len(rewards)
    var_r = math.fsum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < 1e-8:
        return [0.0 for _ in rewards]
    return [round((r - mean_r) / std_r, 6) for r in rewards]


def compile_trajectories(seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile all 36 tasks x 4 policies = 144 multi-turn trajectories with GRPO advantages."""
    tasks = build_all_36_tasks()
    records: list[dict[str, Any]] = []
    split_counts = {"train": 0, "val": 0, "test": 0}
    outcome_counts: dict[str, int] = {}

    for task in tasks:
        feasible = bool(task["feasible"])
        split = assign_split(task["split_group"])
        group_rows: list[tuple[str, dict[str, Any], float, str]] = []

        for policy in POLICIES:
            row = _run_policy_on_task(policy, task, seed=seed)
            rlvr_reward, outcome = _outcome_reward_and_class(row, feasible)
            group_rows.append((policy, row, rlvr_reward, outcome))

        rewards = [g[2] for g in group_rows]
        advantages = compute_grpo_advantages(rewards)

        for (policy, row, rlvr_reward, outcome), adv in zip(group_rows, advantages):
            rec = {
                "schema": "agentic_cad.rlvr_trajectory.v1",
                "task_id": task["task_id"],
                "tier": task["tier"],
                "family": task["family"],
                "feasible": feasible,
                "split": split,
                "split_group": task["split_group"],
                "policy": policy,
                "outcome_class": outcome,
                "rlvr_reward": rlvr_reward,
                "grpo_advantage": adv,
                "sft_preferred": policy == "closed_loop_mcp_agent_k5" and rlvr_reward == 1.0,
                "steps_used": int(row["steps_used"]),
                "feedback_calls": int(row["feedback_calls"]),
                "messages": _build_messages(task, row, policy),
            }
            records.append(rec)
            split_counts[split] += 1
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1

    # Verify split disjointness by split_group
    groups_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in records:
        groups_by_split[r["split"]].add(r["split_group"])
    overlap = (
        (groups_by_split["train"] & groups_by_split["val"])
        | (groups_by_split["train"] & groups_by_split["test"])
        | (groups_by_split["val"] & groups_by_split["test"])
    )

    jsonl_bytes = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode("utf-8")
    manifest_sha256 = hashlib.sha256(jsonl_bytes).hexdigest()

    adv_sums = []
    for task in tasks:
        task_advs = [r["grpo_advantage"] for r in records if r["task_id"] == task["task_id"]]
        adv_sums.append(abs(math.fsum(task_advs)))

    receipt = {
        "schema": "agentic_cad.cad_rlvr_trajectories_receipt.v1",
        "seed": seed,
        "n_tasks": len(tasks),
        "n_solvable": sum(1 for t in tasks if t["tier"] != "adversarial_infeasible" and t["tier"] != "paired_control_feasible"),
        "n_adversarial_infeasible": sum(1 for t in tasks if t["tier"] == "adversarial_infeasible"),
        "n_paired_controls": sum(1 for t in tasks if t["tier"] == "paired_control_feasible"),
        "n_policies": len(POLICIES),
        "n_trajectories": len(records),
        "n_sft_preferred": sum(1 for r in records if r["sft_preferred"]),
        "split_counts": split_counts,
        "split_group_overlap_count": len(overlap),
        "zero_leakage": len(overlap) == 0,
        "max_abs_grpo_group_sum": round(max(adv_sums), 6) if adv_sums else 0.0,
        "mean_reward_by_policy": {
            p: round(
                statistics.fmean(r["rlvr_reward"] for r in records if r["policy"] == p),
                4,
            )
            for p in POLICIES
        },
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "dataset_sha256": manifest_sha256,
        "limits": [
            "Synthetic parametric STEP AP214 tasks with deterministic policy rollouts (no proprietary CAD or LLM rollouts).",
            "Group-relative advantages are computed across 4 distinct deterministic policies per task; on-policy GRPO requires live model sampling.",
        ],
    }
    return records, receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export 36-task CAD verification runs as SFT/RLVR/GRPO JSONL trajectories."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-limit", type=int, default=12)
    args = parser.parse_args(argv)

    records, receipt = compile_trajectories(seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    full_path = args.out_dir / "cad_rlvr_trajectories.jsonl"
    sample_path = args.out_dir / "cad_rlvr_trajectories_sample.jsonl"
    receipt_path = args.out_dir / "cad_rlvr_trajectories_receipt.json"

    full_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records),
        encoding="utf-8",
    )
    sample_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records[: args.sample_limit]),
        encoding="utf-8",
    )
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
