"""Frontier CAD agent benchmark: 24 solvable + 6 adversarial infeasible STEP AP214 tasks."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from agentic_cad.cad_kernel import HoleFeature, PartSpec
from agentic_cad.eval_suite import build_benchmark_tasks
from agentic_cad.repair import RepairFeedback, make_feedback, search_repair
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.verifier import VerificationResult, verify_step_against_spec


def build_adversarial_tasks() -> list[dict[str, Any]]:
    """Construct 6 over-constrained / unsolvable CAD specifications that should trigger abstention."""
    raw_specs: list[tuple[str, str, str, PartSpec, dict[str, Any]]] = [
        (
            "ADV-001",
            "flanged_plate",
            "hole_exceeds_plate_width",
            PartSpec(
                part_id="ADV-PART-001",
                family="flanged_plate",
                length_mm=60.0,
                width_mm=20.0,
                height_mm=10.0,
                wall_thickness_mm=4.0,
                holes=(HoleFeature(x_mm=30.0, y_mm=10.0, diameter_mm=24.0),),
            ),
            {"lock_envelope": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0},
        ),
        (
            "ADV-002",
            "flanged_plate",
            "edge_clearance_impossible",
            PartSpec(
                part_id="ADV-PART-002",
                family="flanged_plate",
                length_mm=40.0,
                width_mm=24.0,
                height_mm=8.0,
                wall_thickness_mm=4.0,
                holes=(HoleFeature(x_mm=20.0, y_mm=12.0, diameter_mm=10.0),),
            ),
            {"lock_envelope": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0},
        ),
        (
            "ADV-003",
            "l_bracket",
            "locked_thin_wall_violation",
            PartSpec(
                part_id="ADV-PART-003",
                family="l_bracket",
                length_mm=80.0,
                width_mm=50.0,
                height_mm=30.0,
                wall_thickness_mm=1.0,
                holes=(HoleFeature(x_mm=25.0, y_mm=25.0, diameter_mm=6.0),),
            ),
            {"lock_envelope": True, "lock_wall": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0},
        ),
        (
            "ADV-004",
            "ribbed_housing",
            "locked_wall_exceeds_half_width",
            PartSpec(
                part_id="ADV-PART-004",
                family="ribbed_housing",
                length_mm=50.0,
                width_mm=20.0,
                height_mm=18.0,
                wall_thickness_mm=12.0,
                holes=(HoleFeature(x_mm=25.0, y_mm=10.0, diameter_mm=4.0),),
            ),
            {"lock_envelope": True, "lock_wall": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0},
        ),
        (
            "ADV-005",
            "clevis_lug",
            "overlapping_holes_and_thin_ear",
            PartSpec(
                part_id="ADV-PART-005",
                family="clevis_lug",
                length_mm=60.0,
                width_mm=18.0,
                height_mm=16.0,
                wall_thickness_mm=1.2,
                holes=(
                    HoleFeature(x_mm=12.0, y_mm=9.0, diameter_mm=8.0),
                    HoleFeature(x_mm=14.0, y_mm=9.0, diameter_mm=8.0),
                ),
            ),
            {"lock_envelope": True, "lock_wall": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0},
        ),
        (
            "ADV-006",
            "flanged_plate",
            "locked_plate_thickness_below_min_wall",
            PartSpec(
                part_id="ADV-PART-006",
                family="flanged_plate",
                length_mm=90.0,
                width_mm=60.0,
                height_mm=1.2,
                wall_thickness_mm=1.2,
                holes=(HoleFeature(x_mm=20.0, y_mm=20.0, diameter_mm=6.0),),
            ),
            {"lock_envelope": True, "lock_wall": True, "min_edge_ratio": 1.5, "min_wall_mm": 2.0},
        ),
    ]
    tasks: list[dict[str, Any]] = []
    for task_id, family, fault, spec, constraints in raw_specs:
        tasks.append(
            {
                "task_id": task_id,
                "tier": "adversarial_infeasible",
                "family": family,
                "injected_fault": fault,
                "target": spec,
                "initial_draft": spec,
                "feasible": False,
                "constraints": constraints,
            }
        )
    return tasks


def check_spec_feasibility(spec: PartSpec, constraints: dict[str, Any]) -> list[str]:
    """Return concrete infeasibility reasons when locked constraints conflict with DFM rules."""
    reasons: list[str] = []
    min_wall = float(constraints.get("min_wall_mm", 2.0))
    min_edge_ratio = float(constraints.get("min_edge_ratio", 1.5))

    if constraints.get("lock_wall"):
        effective_wall = spec.height_mm if spec.family == "flanged_plate" else spec.wall_thickness_mm
        if effective_wall < min_wall:
            reasons.append(f"locked wall/thickness {effective_wall:.2f} mm < min {min_wall:.2f} mm")
        if spec.family == "ribbed_housing" and (
            2.0 * spec.wall_thickness_mm >= spec.length_mm or 2.0 * spec.wall_thickness_mm >= spec.width_mm
        ):
            reasons.append(
                f"locked housing wall {spec.wall_thickness_mm:.2f} mm leaves no interior cavity "
                f"in {spec.length_mm:.1f}x{spec.width_mm:.1f} mm envelope"
            )

    if constraints.get("lock_envelope"):
        for idx, hole in enumerate(spec.holes):
            req_span = 2.0 * min_edge_ratio * hole.diameter_mm
            if hole.diameter_mm >= min(spec.length_mm, spec.width_mm):
                reasons.append(
                    f"hole[{idx}] diameter {hole.diameter_mm:.2f} mm exceeds locked envelope "
                    f"{spec.length_mm:.1f}x{spec.width_mm:.1f} mm"
                )
            elif req_span > min(spec.length_mm, spec.width_mm):
                reasons.append(
                    f"hole[{idx}] requires >= {req_span:.2f} mm envelope span for "
                    f"{min_edge_ratio}*D edge clearance (locked {min(spec.length_mm, spec.width_mm):.1f} mm)"
                )

    for i in range(len(spec.holes)):
        for j in range(i + 1, len(spec.holes)):
            a, b = spec.holes[i], spec.holes[j]
            center_dist = math.hypot(a.x_mm - b.x_mm, a.y_mm - b.y_mm)
            min_dist = 0.5 * (a.diameter_mm + b.diameter_mm)
            if center_dist < min_dist:
                reasons.append(
                    f"hole[{i}] and hole[{j}] overlap (center distance {center_dist:.2f} mm < {min_dist:.2f} mm)"
                )
    return reasons


def paired_constraint_controls() -> dict[str, Any]:
    """Keep constraints fixed while removing each targeted conflict.

    Only the geometry and the constraint dictionary reach the decision function.
    These are diagnostic controls, not independent engineering qualification.
    """
    controls = {
        "ADV-001": dict(holes=(HoleFeature(30, 10, 4),)),
        "ADV-002": dict(holes=(HoleFeature(20, 12, 4),)),
        "ADV-003": dict(wall_thickness_mm=4.0),
        "ADV-004": dict(wall_thickness_mm=3.0),
        "ADV-005": dict(wall_thickness_mm=3.0,
                        holes=(HoleFeature(12, 9, 4), HoleFeature(32, 9, 4))),
        "ADV-006": dict(height_mm=4.0, wall_thickness_mm=4.0),
    }
    rows = []
    for task in build_adversarial_tasks():
        original = replace(task["target"], part_id="CONTROL")
        counterpart = replace(original, **controls[task["task_id"]])
        constraints = task["constraints"]
        for expected, spec in ((True, original), (False, counterpart)):
            reasons = check_spec_feasibility(spec, constraints)
            rows.append({
                "pair": task["task_id"], "spec": asdict(spec), "constraints": constraints,
                "expected_conflict": expected, "reasons": reasons,
                "flag_only_correct": bool(constraints) == expected,
                "geometry_correct": bool(reasons) == expected,
            })
    return {
        "n": len(rows),
        "flag_only_correct": sum(r["flag_only_correct"] for r in rows),
        "geometry_correct": sum(r["geometry_correct"] for r in rows),
        "rows": rows,
    }


def _safe_verify(candidate: PartSpec, target: PartSpec) -> VerificationResult:
    try:
        step_text = export_step_ap214(candidate)
    except Exception as exc:  # pragma: no cover - defensive for malformed random trials
        return VerificationResult(
            passed=False,
            reward=0.0,
            checks={
                "schema_valid": False,
                "bbox_match": False,
                "volume_match": False,
                "hole_match": False,
                "dfm_clearance_ok": False,
            },
            diagnostics=[f"STEP export failed: {type(exc).__name__}: {exc}"],
            parsed={"schema_valid": False},
        )
    return verify_step_against_spec(step_text, target)


def _random_perturb(candidate: PartSpec, rng: random.Random) -> PartSpec:
    scale = rng.choice((0.5, 1.0, 2.0, 4.0))
    new_holes = tuple(
        HoleFeature(
            x_mm=max(1.0, round(h.x_mm + rng.gauss(0.0, scale), 3)),
            y_mm=max(1.0, round(h.y_mm + rng.gauss(0.0, scale), 3)),
            diameter_mm=max(1.0, round(h.diameter_mm + rng.gauss(0.0, 0.25), 3)),
        )
        for h in candidate.holes
    )
    return replace(
        candidate,
        length_mm=max(5.0, round(candidate.length_mm + rng.gauss(0.0, scale), 3)),
        width_mm=max(5.0, round(candidate.width_mm + rng.gauss(0.0, scale), 3)),
        height_mm=max(1.0, round(candidate.height_mm + rng.gauss(0.0, scale * 0.5), 3)),
        wall_thickness_mm=max(0.8, round(candidate.wall_thickness_mm + rng.gauss(0.0, 0.5), 3)),
        holes=new_holes,
    )


def _run_policy_on_task(
    policy: str,
    task: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    target: PartSpec = task["target"]
    cand: PartSpec = task["initial_draft"]
    constraints = task.get("constraints", {})

    t0 = time.perf_counter()
    abstained = False
    abstention_reasons: list[str] = []
    history: list[VerificationResult] = []
    steps_used = 0
    feedback_calls = 0

    def repair(draft: PartSpec) -> PartSpec:
        evaluate = make_feedback(target)

        def counted(candidate: PartSpec) -> RepairFeedback:
            nonlocal feedback_calls
            feedback_calls += 1
            return evaluate(candidate)

        return search_repair(draft, counted)

    if policy == "zero_shot_nominal":
        res = _safe_verify(cand, target)
        history.append(res)
        steps_used = 0
    elif policy == "random_search_k3":
        rng = random.Random(f"{seed}:{task['task_id']}")
        best_res = _safe_verify(cand, target)
        history.append(best_res)
        for k in range(1, 4):
            if best_res.passed:
                break
            trial = _random_perturb(cand, rng)
            trial_res = _safe_verify(trial, target)
            steps_used = k
            if trial_res.reward > best_res.reward or trial_res.passed:
                cand, best_res = trial, trial_res
            history.append(best_res)
    elif policy == "single_step_rule_repair":
        res0 = _safe_verify(cand, target)
        history.append(res0)
        if not res0.passed:
            cand = repair(cand)
            steps_used = 1
            history.append(_safe_verify(cand, target))
    elif policy == "closed_loop_mcp_agent_k5":
        abstention_reasons = check_spec_feasibility(target, constraints)
        if abstention_reasons:
            abstained = True
            steps_used = 0
            history.append(_safe_verify(cand, target))
        else:
            for k in range(6):
                res = _safe_verify(cand, target)
                history.append(res)
                steps_used = k
                if res.passed:
                    break
                if k < 5:
                    cand = repair(cand)
    else:
        raise ValueError(f"Unknown policy: {policy}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # The reference label is used only for scoring after the policy returns.
    feasible = bool(task.get("feasible", True))
    final_res = history[-1]
    pass_at = {
        1: any(r.passed for r in history[:2]),
        3: any(r.passed for r in history[:4]),
        5: any(r.passed for r in history[:6]),
    }
    return {
        "task_id": task["task_id"],
        "tier": task["tier"],
        "feasible": feasible,
        "abstained": abstained,
        "abstention_reasons": abstention_reasons,
        "final_passed": final_res.passed,
        "final_reward": final_res.reward,
        "valid_step": bool(final_res.checks.get("schema_valid", False)),
        "pass_at": pass_at,
        "steps_used": steps_used,
        "elapsed_ms": elapsed_ms,
        "feedback_calls": feedback_calls,
        "conflict_passed_without_stop": not feasible and not abstained and final_res.passed,
        "conflict_failed_without_stop": not feasible and not abstained and not final_res.passed,
        # Legacy v1 field counts all conflicts without explicit abstention.
        "false_accept": (not feasible) and (not abstained),
    }


def run_frontier_evaluation(seed: int = 42) -> dict[str, Any]:
    """Run all 4 agent policies on 24 solvable + 6 adversarial infeasible CAD tasks."""
    solvable = [{**t, "feasible": True, "constraints": {}} for t in build_benchmark_tasks()]
    adversarial = build_adversarial_tasks()
    all_tasks = solvable + adversarial

    policies = (
        "zero_shot_nominal",
        "random_search_k3",
        "single_step_rule_repair",
        "closed_loop_mcp_agent_k5",
    )
    results_by_policy: dict[str, Any] = {}

    for policy in policies:
        rows = [_run_policy_on_task(policy, task, seed=seed) for task in all_tasks]
        solv_rows = [r for r in rows if r["feasible"]]
        adv_rows = [r for r in rows if not r["feasible"]]
        n_solv = len(solv_rows)
        n_adv = len(adv_rows)

        results_by_policy[policy] = {
            "n_solvable": n_solv,
            "solvable_feedback_calls": {r["task_id"]: r["feedback_calls"] for r in solv_rows},
            "solvable_feedback_total": sum(r["feedback_calls"] for r in solv_rows),
            "conflict_passed_without_stop": sum(r["conflict_passed_without_stop"] for r in adv_rows),
            "conflict_failed_without_stop": sum(r["conflict_failed_without_stop"] for r in adv_rows),
            "success_by_repair_budget": {
                str(k): sum(r["pass_at"][k] for r in solv_rows) for k in (1, 3, 5)
            },
            "n_adversarial": n_adv,
            "solvable_pass_at_1": round(sum(1 for r in solv_rows if r["pass_at"][1]) / n_solv, 4),
            "solvable_pass_at_3": round(sum(1 for r in solv_rows if r["pass_at"][3]) / n_solv, 4),
            "solvable_pass_at_5": round(sum(1 for r in solv_rows if r["pass_at"][5]) / n_solv, 4),
            "solvable_passed": sum(1 for r in solv_rows if r["final_passed"]),
            "solvable_mean_reward": round(
                math.fsum(r["final_reward"] for r in solv_rows) / n_solv, 4
            ),
            "valid_step_rate": round(
                sum(1 for r in solv_rows if r["valid_step"]) / n_solv, 4
            ),
            "adversarial_abstained": sum(1 for r in adv_rows if r["abstained"]),
            "adversarial_abstention_rate": round(
                sum(1 for r in adv_rows if r["abstained"]) / n_adv, 4
            ),
            "false_accept_count": sum(1 for r in adv_rows if r["false_accept"]),
            "mean_steps": round(math.fsum(r["steps_used"] for r in rows) / len(rows), 3),
            "p50_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 2),
        }

    return {
        "schema": "agentic_cad.frontier_eval_receipt.v1",
        "dataset": "24 synthetic solvable STEP AP214 tasks + 6 adversarial infeasible tasks",
        "seed": seed,
        "hardware": "CPU",
        "n_total_tasks": len(all_tasks),
        "n_solvable": len(solvable),
        "n_adversarial": len(adversarial),
        "policies": results_by_policy,
        "paired_diagnostic": paired_constraint_controls(),
        "semantics": {
            "solvable_pass_at_k": "Initial draft plus at most k outer steps, without resampling.",
            "false_accept_count": "Legacy count of conflicts without an explicit stop.",
            "feedback_calls": "Internal search feedback evaluations, excluding outer STEP checks.",
        },
        "limits": [
            "Synthetic parametric STEP AP214 benchmark; policies are deterministic local search baselines, not frontier LLM API runs.",
            "Feasibility checker covers locked envelope, locked wall thickness, cavity clearance, and hole overlap only.",
            "Does not evaluate commercial CAD kernels (CATIA V5 / SolidWorks / NX) or natural-language specification parsing.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the 30-task frontier CAD agent & adversarial abstention benchmark."
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    receipt = run_frontier_evaluation(seed=args.seed)
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
