"""Bounded numerical search for CAD repair.

The search receives only a candidate and a scoring callback. It never receives the
target specification, and every trial is a newly generated candidate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable

from agentic_cad.cad_kernel import HoleFeature, PartSpec, analytical_properties
from agentic_cad.mesh import GeometryError, build_mesh


@dataclass(frozen=True)
class RepairFeedback:
    passed: bool
    loss: float


@dataclass(frozen=True)
class TraceStep:
    """One recorded candidate trial inside a TraceCAD-style repair loop."""

    step: int
    parameter: str
    hole_index: int | None
    delta: float
    prev_loss: float
    new_loss: float
    outcome: str
    passed: bool


@dataclass(frozen=True)
class RepairTrace:
    """Persistent execution trace capturing accepted, reverted, and invalid CAD trials."""

    initial_loss: float
    final_loss: float
    passed: bool
    evaluations: int
    accepted_steps: int
    reverted_steps: int
    steps: tuple[TraceStep, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "initial_loss": round(self.initial_loss, 6),
            "final_loss": round(self.final_loss, 6),
            "passed": self.passed,
            "evaluations": self.evaluations,
            "accepted_steps": self.accepted_steps,
            "reverted_steps": self.reverted_steps,
            "steps": [
                {
                    "step": s.step,
                    "parameter": s.parameter,
                    "hole_index": s.hole_index,
                    "delta": s.delta,
                    "prev_loss": round(s.prev_loss, 6),
                    "new_loss": round(s.new_loss, 6),
                    "outcome": s.outcome,
                    "passed": s.passed,
                }
                for s in self.steps
            ],
        }


def make_feedback(target: PartSpec) -> Callable[[PartSpec], RepairFeedback]:
    """Create a callback that returns only whether a trial passes and a scalar loss."""
    from agentic_cad.step_ap214 import export_step_ap214
    from agentic_cad.verifier import verify_step_against_spec

    target_props = analytical_properties(target)
    cache: dict[PartSpec, RepairFeedback] = {}

    def hole_cost(a: HoleFeature, b: HoleFeature) -> float:
        return math.hypot(a.x_mm - b.x_mm, a.y_mm - b.y_mm) + abs(a.diameter_mm - b.diameter_mm)

    def feedback(candidate: PartSpec) -> RepairFeedback:
        try:
            if candidate in cache:
                return cache[candidate]
        except TypeError:
            pass

        try:
            build_mesh(candidate)
        except (GeometryError, ValueError):
            result = RepairFeedback(False, 1.0e6)
        else:
            props = analytical_properties(candidate)
            loss = 0.0
            for a, b in zip(props["extents_mm"], target_props["extents_mm"]):
                loss += abs(a - b)

            tv = target_props["volume_mm3"]
            if tv > 0:
                loss += 20.0 * abs(props["volume_mm3"] - tv) / tv

            # Greedy minimum-cost matching between candidate and target holes.
            pairs = sorted(
                (hole_cost(a, b), i, j)
                for i, a in enumerate(candidate.holes)
                for j, b in enumerate(target.holes)
            )
            used_a: set[int] = set()
            used_b: set[int] = set()
            for cost, i, j in pairs:
                if i not in used_a and j not in used_b:
                    used_a.add(i)
                    used_b.add(j)
                    loss += cost
            unmatched = len(candidate.holes) + len(target.holes) - 2 * len(used_a)
            loss += 30.0 * unmatched

            wall = _physical_wall(candidate)
            if wall < 2.0:
                loss += 5.0 * (2.0 - wall) + 0.5
            for h in candidate.holes:
                edge = min(
                    h.x_mm,
                    candidate.length_mm - h.x_mm,
                    h.y_mm,
                    candidate.width_mm - h.y_mm,
                )
                required = 1.5 * h.diameter_mm
                if edge < required:
                    loss += 2.0 * (required - edge) + 0.5

            passed = False
            # Full STEP verification is only needed when the scalar loss is small.
            if loss < 5.0:
                passed = verify_step_against_spec(export_step_ap214(candidate), target).passed
            result = RepairFeedback(passed, 0.0 if passed else loss)

        try:
            cache[candidate] = result
        except TypeError:
            pass
        return result

    return feedback


def _physical_wall(spec: PartSpec) -> float:
    if spec.family == "flanged_plate":
        return min(spec.length_mm, spec.width_mm, spec.height_mm)
    if spec.family == "stepped_shaft":
        return 0.7 * spec.width_mm
    if spec.family == "clevis_lug":
        return min(spec.wall_thickness_mm, spec.width_mm / 3.0)
    return spec.wall_thickness_mm


class _Stop(Exception):
    pass


def search_repair_with_trace(
    candidate: PartSpec,
    evaluate: Callable[[PartSpec], RepairFeedback],
    max_evaluations: int = 180,
) -> tuple[PartSpec, RepairTrace]:
    """Run bounded numerical CAD repair while logging every accepted, reverted, or invalid trial."""
    best = candidate
    best_fb = evaluate(candidate)
    initial_loss = best_fb.loss
    trace_steps: list[TraceStep] = []
    accepted = 0
    reverted = 0
    if best_fb.passed:
        return candidate, RepairTrace(
            initial_loss=initial_loss,
            final_loss=best_fb.loss,
            passed=True,
            evaluations=0,
            accepted_steps=0,
            reverted_steps=0,
            steps=(),
        )
    evaluations = 0

    def consider(
        trial: PartSpec,
        parameter: str = "unknown",
        hole_index: int | None = None,
        delta: float = 0.0,
    ) -> bool:
        nonlocal best, best_fb, evaluations, accepted, reverted
        if evaluations >= max_evaluations:
            raise _Stop
        evaluations += 1
        prev_loss = best_fb.loss
        if trial.validate():
            reverted += 1
            trace_steps.append(
                TraceStep(evaluations, parameter, hole_index, delta, prev_loss, prev_loss, "invalid", False)
            )
            return False
        fb = evaluate(trial)
        if fb.loss < best_fb.loss - 1e-9 or (fb.passed and not best_fb.passed):
            best, best_fb = trial, fb
            accepted += 1
            trace_steps.append(
                TraceStep(evaluations, parameter, hole_index, delta, prev_loss, fb.loss, "accepted", fb.passed)
            )
            if fb.passed:
                raise _Stop
            return True
        reverted += 1
        trace_steps.append(
            TraceStep(evaluations, parameter, hole_index, delta, prev_loss, fb.loss, "reverted", fb.passed)
        )
        return False

    def with_hole(spec: PartSpec, index: int, **changes) -> PartSpec:
        holes = list(spec.holes)
        holes[index] = replace(holes[index], **changes)
        return replace(spec, holes=tuple(holes))

    def parameters():
        names = ["length_mm", "width_mm", "height_mm"]
        if best.family in ("l_bracket", "clevis_lug", "ribbed_housing"):
            names.append("wall_thickness_mm")
        if best.family == "flanged_plate" and best.fillet_radius_mm > 0:
            names.append("fillet_radius_mm")
        out = []
        for name in names:
            out.append((name, None))
        for i in range(len(best.holes)):
            for field in ("x_mm", "y_mm", "diameter_mm"):
                out.append((field, i))
        return out

    def changed(name, index, delta):
        if index is None:
            return replace(best, **{name: round(getattr(best, name) + delta, 6)})
        return with_hole(best, index, **{name: round(getattr(best.holes[index], name) + delta, 6)})

    def coordinate_search():
        for step in (4.0, 2.0, 1.0, 0.5, 0.2, 0.1):
            for name, index in parameters():
                if index is not None and index >= len(best.holes):
                    continue
                for direction in (1.0, -1.0):
                    dval = direction * step
                    if consider(changed(name, index, dval), parameter=name, hole_index=index, delta=dval):
                        for _ in range(12):
                            if not consider(changed(name, index, dval), parameter=name, hole_index=index, delta=dval):
                                break
                        break

    try:
        for i in range(len(best.holes) - 1, -1, -1):
            if i < len(best.holes):
                holes = best.holes[:i] + best.holes[i + 1 :]
                consider(replace(best, holes=holes), parameter="remove_hole", hole_index=i, delta=-1.0)

        coordinate_search()

        diameter = best.holes[0].diameter_mm if best.holes else 6.0
        L, W = best.length_mm, best.width_mm
        start_count = len(best.holes)
        proposals = []
        for fx in (0.15, 0.2, 0.3, 0.5, 0.8):
            for fy in (0.25, 0.5, 0.75):
                proposals.append((fx * L, fy * W))
        for x, y in proposals:
            x, y = round(x, 6), round(y, 6)
            if len(best.holes) == start_count:
                trial = replace(best, holes=best.holes + (HoleFeature(x, y, diameter),))
                consider(trial, parameter="add_hole", hole_index=len(best.holes), delta=1.0)
            else:
                trial = with_hole(best, len(best.holes) - 1, x_mm=x, y_mm=y)
                consider(trial, parameter="move_hole", hole_index=len(best.holes) - 1, delta=0.0)

        if len(best.holes) > start_count:
            coordinate_search()
    except _Stop:
        pass
    trace = RepairTrace(
        initial_loss=initial_loss,
        final_loss=best_fb.loss,
        passed=best_fb.passed,
        evaluations=evaluations,
        accepted_steps=accepted,
        reverted_steps=reverted,
        steps=tuple(trace_steps),
    )
    return best, trace


def search_repair(
    candidate: PartSpec,
    evaluate: Callable[[PartSpec], RepairFeedback],
    max_evaluations: int = 180,
) -> PartSpec:
    """Improve a candidate by trying parameter changes and keeping lower-loss trials."""
    return search_repair_with_trace(candidate, evaluate, max_evaluations=max_evaluations)[0]
