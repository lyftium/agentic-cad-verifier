"""Deterministic STEP geometry & DFM verifier with RLVR/GRPO programmatic reward."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from agentic_cad.cad_kernel import PartSpec, analytical_properties
from agentic_cad.step_ap214 import parse_step_ap214


@dataclass(frozen=True)
class VerificationResult:
    """Structured verification report and dense RLVR reward in [0.0, 1.0]."""

    passed: bool
    reward: float
    checks: dict[str, bool]
    diagnostics: list[str]
    parsed: dict[str, Any]


def verify_step_against_spec(
    step_text: str,
    target_spec: PartSpec,
    *,
    bbox_tol_mm: float = 0.25,
    volume_rel_tol: float = 0.02,
    min_edge_ratio: float = 1.5,
) -> VerificationResult:
    """Verify a candidate STEP AP214 file against a target PartSpec and DFM rules."""
    for name, tol in (("bbox_tol_mm", bbox_tol_mm), ("volume_rel_tol", volume_rel_tol), ("min_edge_ratio", min_edge_ratio)):
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
            raise ValueError(f"{name} must be a finite number >= 0")
    target_errors = target_spec.validate()
    if target_errors:
        raise ValueError("invalid target spec: " + "; ".join(target_errors))
    parsed = parse_step_ap214(step_text)
    target = analytical_properties(target_spec)
    diagnostics: list[str] = []

    schema_ok = bool(
        parsed["schema_valid"]
        and parsed.get("geometry_valid")
        and parsed["solid_count"] == 1
    )
    if not schema_ok:
        reason = parsed.get("geometry_error") or "missing closed solid"
        diagnostics.append(f"invalid STEP AP214 solid: {reason}")

    # Bounding-box extents check
    bbox_ok = False
    if parsed["extents_mm"] is not None:
        deltas = [abs(a - b) for a, b in zip(parsed["extents_mm"], target["extents_mm"])]
        bbox_ok = all(d <= bbox_tol_mm for d in deltas)
        if not bbox_ok:
            diagnostics.append(
                f"bbox extents mismatch: got {parsed['extents_mm']} vs target {target['extents_mm']} (tol={bbox_tol_mm} mm)"
            )
    else:
        diagnostics.append("no CARTESIAN_POINT entities found for bounding box")

    # Volume check
    vol_ok = False
    cand_vol = parsed["analytical_volume_mm3"]
    target_vol = target["volume_mm3"]
    if cand_vol is not None and target_vol > 0:
        rel_err = abs(cand_vol - target_vol) / target_vol
        vol_ok = rel_err <= volume_rel_tol
        if not vol_ok:
            diagnostics.append(
                f"volume mismatch: got {cand_vol:.2f} mm^3 vs target {target_vol:.2f} mm^3 (rel_err={rel_err:.4f})"
            )
    else:
        diagnostics.append("cannot compute volume from a closed STEP solid")

    # Hole count, diameter and position match
    cand_cyls = parsed["cylinders"]
    centers = parsed["hole_centers"]
    hole_ok = len(cand_cyls) == len(target_spec.holes) == len(centers)
    if hole_ok and target_spec.holes:
        # Bipartite matching allows every target hole to match one measured hole.
        assigned: dict[int, int] = {}

        def match(i: int, seen: set[int]) -> bool:
            th = target_spec.holes[i]
            for j, (cyl, center) in enumerate(zip(cand_cyls, centers)):
                if j in seen:
                    continue
                if (
                    abs(cyl["diameter_mm"] - th.diameter_mm) <= bbox_tol_mm
                    and math.hypot(center[0] - th.x_mm, center[1] - th.y_mm) <= bbox_tol_mm
                ):
                    seen.add(j)
                    if j not in assigned or match(assigned[j], seen):
                        assigned[j] = i
                        return True
            return False

        hole_ok = all(match(i, set()) for i in range(len(target_spec.holes)))
    if not hole_ok:
        diagnostics.append(
            f"hole feature mismatch: got {len(cand_cyls)} holes vs target {len(target_spec.holes)}; "
            "count, diameter and position must match"
        )

    # DFM clearance check (wall thickness >= 2.0 mm + hole edge distance >= 1.5*D)
    dfm_ok = schema_ok
    wall = parsed["wall_thickness_mm"]
    if wall is None or wall < 2.0:
        dfm_ok = False
        diagnostics.append(f"DFM wall thickness violation: {wall} mm < 2.0 mm")
    if parsed["bbox_mm"] is not None and cand_cyls and len(parsed["hole_centers"]) == len(cand_cyls):
        x0, x1 = parsed["bbox_mm"]["x_min"], parsed["bbox_mm"]["x_max"]
        y0, y1 = parsed["bbox_mm"]["y_min"], parsed["bbox_mm"]["y_max"]
        for idx, ((hx, hy), cyl) in enumerate(zip(parsed["hole_centers"], cand_cyls)):
            d = cyl["diameter_mm"]
            edge_dist = min(hx - x0, x1 - hx, hy - y0, y1 - hy)
            if d > 0 and (edge_dist / d) < min_edge_ratio:
                dfm_ok = False
                diagnostics.append(
                    f"DFM hole[{idx}] edge clearance {edge_dist:.2f} mm < {min_edge_ratio}*D ({min_edge_ratio * d:.2f} mm)"
                )

    checks = {
        "schema_valid": schema_ok,
        "bbox_match": bbox_ok,
        "volume_match": vol_ok,
        "hole_match": hole_ok,
        "dfm_clearance_ok": dfm_ok,
    }
    weights = {
        "schema_valid": 0.15,
        "bbox_match": 0.25,
        "volume_match": 0.20,
        "hole_match": 0.20,
        "dfm_clearance_ok": 0.20,
    }
    reward = round(sum(weights[k] for k, ok in checks.items() if ok), 4)
    passed = all(checks.values())

    return VerificationResult(
        passed=passed,
        reward=reward,
        checks=checks,
        diagnostics=diagnostics,
        parsed=parsed,
    )
