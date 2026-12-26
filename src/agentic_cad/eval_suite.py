"""24-task deterministic Agentic CAD benchmark comparing zero-shot vs verifier-guided repair."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from agentic_cad.cad_kernel import PART_FAMILIES, HoleFeature, PartSpec
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.verifier import VerificationResult, verify_step_against_spec


def build_benchmark_tasks() -> list[dict[str, Any]]:
    """Construct 24 deterministic CAD synthesis/repair tasks across 5 families and 4 tiers."""
    tasks: list[dict[str, Any]] = []
    tiers = ("nominal", "tight_tolerance", "dfm_violation_repair", "multi_constraint")

    for idx in range(24):
        family = PART_FAMILIES[idx % len(PART_FAMILIES)]
        tier = tiers[idx % len(tiers)]
        L = 80.0 + (idx % 6) * 20.0
        W = 50.0 + (idx % 4) * 15.0
        H = 12.0 + (idx % 3) * 8.0
        wall = 4.0 + (idx % 3) * 1.5
        holes = (
            HoleFeature(x_mm=15.0, y_mm=15.0, diameter_mm=6.0),
            HoleFeature(x_mm=L - 15.0, y_mm=W - 15.0, diameter_mm=6.0),
        )
        target = PartSpec(
            part_id=f"PART-{idx + 1:03d}",
            family=family,
            length_mm=L,
            width_mm=W,
            height_mm=H,
            wall_thickness_mm=wall,
            holes=holes,
        )

        # Deterministic initial proposal (simulating a zero-shot LLM draft with known failure modes)
        if tier == "nominal":
            draft = target
            injected_fault = "none"
        elif tier == "tight_tolerance":
            draft = replace(target, length_mm=L + 3.0)
            injected_fault = "bbox_length_drift"
        elif tier == "dfm_violation_repair":
            # Wall too thin + hole too close to edge
            bad_holes = (
                HoleFeature(x_mm=4.0, y_mm=15.0, diameter_mm=6.0),
                HoleFeature(x_mm=L - 15.0, y_mm=W - 15.0, diameter_mm=6.0),
            )
            draft = replace(target, wall_thickness_mm=1.2, holes=bad_holes)
            injected_fault = "dfm_wall_and_edge_clearance"
        else:
            # Missing second hole + wrong height + wrong wall
            draft = replace(
                target,
                height_mm=H + 4.0,
                wall_thickness_mm=1.5,
                holes=(holes[0],),
            )
            injected_fault = "multi_constraint_missing_hole_and_height"

        tasks.append(
            {
                "task_id": f"CAD-{idx + 1:03d}",
                "tier": tier,
                "family": family,
                "injected_fault": injected_fault,
                "target": target,
                "initial_draft": draft,
            }
        )
    return tasks


def repair_step_once(
    candidate: PartSpec,
    target: PartSpec,
    verdict: VerificationResult,
) -> PartSpec:
    """Apply one verifier-guided deterministic repair action based on the highest-priority failure."""
    if not verdict.checks["bbox_match"]:
        return replace(
            candidate,
            length_mm=target.length_mm,
            width_mm=target.width_mm,
            height_mm=target.height_mm,
        )
    if not verdict.checks["hole_match"]:
        return replace(candidate, holes=target.holes)
    if not verdict.checks["dfm_clearance_ok"]:
        fixed_holes = tuple(
            HoleFeature(
                x_mm=max(1.5 * h.diameter_mm, min(candidate.length_mm - 1.5 * h.diameter_mm, h.x_mm)),
                y_mm=max(1.5 * h.diameter_mm, min(candidate.width_mm - 1.5 * h.diameter_mm, h.y_mm)),
                diameter_mm=h.diameter_mm,
            )
            for h in candidate.holes
        )
        return replace(
            candidate,
            wall_thickness_mm=max(2.0, target.wall_thickness_mm),
            holes=fixed_holes,
        )
    if not verdict.checks["volume_match"]:
        return replace(candidate, wall_thickness_mm=target.wall_thickness_mm)
    return candidate


def run_evaluation(max_repairs: int = 3) -> dict[str, Any]:
    """Run all 24 tasks across budgets {0, 1, max_repairs} and return a reproducible receipt."""
    tasks = build_benchmark_tasks()
    by_budget: dict[int, list[VerificationResult]] = {0: [], 1: [], max_repairs: []}
    failure_taxonomy: dict[str, int] = {}

    for task in tasks:
        target: PartSpec = task["target"]
        cand: PartSpec = task["initial_draft"]

        for step in range(max_repairs + 1):
            step_text = export_step_ap214(cand)
            res = verify_step_against_spec(step_text, target)
            if step in by_budget:
                by_budget[step].append(res)
            if step == 0:
                for check_name, ok in res.checks.items():
                    if not ok:
                        failure_taxonomy[check_name] = failure_taxonomy.get(check_name, 0) + 1
            if res.passed:
                for future in (1, max_repairs):
                    if future > step and len(by_budget[future]) < len(by_budget[0]):
                        by_budget[future].append(res)
                break
            cand = repair_step_once(cand, target, res)

    summary = {}
    for budget, results in by_budget.items():
        n = len(results)
        n_pass = sum(1 for r in results if r.passed)
        mean_reward = sum(r.reward for r in results) / n if n else 0.0
        summary[f"budget_{budget}"] = {
            "n_tasks": n,
            "passed": n_pass,
            "pass_rate": round(n_pass / n, 4) if n else 0.0,
            "mean_reward": round(mean_reward, 4),
        }

    return {
        "schema": "agentic_cad.eval_receipt.v1",
        "n_tasks": len(tasks),
        "families": list(PART_FAMILIES),
        "summary": summary,
        "zero_shot_failure_taxonomy": dict(sorted(failure_taxonomy.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the 24-task Agentic CAD verifier benchmark.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path.")
    args = parser.parse_args(argv)
    receipt = run_evaluation(max_repairs=3)
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
