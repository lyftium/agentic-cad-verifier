"""Defensive regression tests for invalid inputs and for geometry-based verification."""

from __future__ import annotations

import math
import re
from dataclasses import replace

import pytest

from agentic_cad.cad_kernel import HoleFeature, PartSpec, generate_build123d_script
from agentic_cad.eval_suite import build_benchmark_tasks
from agentic_cad.mcp_server import handle_jsonrpc_request
from agentic_cad.repair import make_feedback, search_repair
from agentic_cad.step_ap214 import export_step_ap214, parse_step_ap214
from agentic_cad.verifier import verify_step_against_spec

NAN = float("nan")
INF = float("inf")


def _plate() -> PartSpec:
    return PartSpec(
        part_id="PART-001",
        family="flanged_plate",
        length_mm=100.0,
        width_mm=60.0,
        height_mm=10.0,
        holes=(HoleFeature(20.0, 30.0, 6.0), HoleFeature(80.0, 30.0, 6.0)),
    )


def _mcp(name: str, args: dict) -> dict:
    return handle_jsonrpc_request(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
    )


def _base_args() -> dict:
    return {"part_id": "P", "family": "flanged_plate", "length_mm": 100.0, "width_mm": 60.0, "height_mm": 10.0}


# --- geometry is measured from the solid, not from comments -------------------------------


def test_exported_shell_lists_faces_and_declares_millimetres() -> None:
    for task in build_benchmark_tasks():
        step = export_step_ap214(task["target"])
        shell = re.search(r"CLOSED_SHELL\('[^']*',\(([^)]*)\)\)", step)
        assert shell is not None and shell.group(1).strip(), task["task_id"]
        assert step.count("ADVANCED_FACE") >= 6
        assert "SI_UNIT(.MILLI.,.METRE.)" in step


def test_metadata_comments_do_not_change_measurements() -> None:
    plate = _plate()
    step = export_step_ap214(plate)
    tampered = step.replace(
        "\nDATA;\n",
        "\nDATA;\n/* ANALYTICAL_VOLUME_MM3=1.0 */\n/* WALL_THICKNESS_MM=0.1 */\n",
        1,
    )
    assert tampered != step
    a, b = parse_step_ap214(step), parse_step_ap214(tampered)
    assert b["geometry_valid"] is True
    assert a["volume_mm3"] == b["volume_mm3"]
    assert a["wall_thickness_mm"] == b["wall_thickness_mm"]


def test_stretched_geometry_changes_measured_volume_despite_comments() -> None:
    plate = _plate()
    step = export_step_ap214(plate)

    def scale_z(match: re.Match) -> str:
        x, y, z = match.group(1).split(",")
        return f"CARTESIAN_POINT('',({x},{y},{float(z) * 1.5:.6f}))"

    stretched = re.sub(r"CARTESIAN_POINT\('',\(([^)]*)\)\)", scale_z, step)
    stretched = stretched.replace("\nDATA;\n", "\nDATA;\n/* ANALYTICAL_VOLUME_MM3=59438.1398 */\n", 1)
    parsed = parse_step_ap214(stretched)
    assert parsed["volume_mm3"] == pytest.approx(1.5 * parse_step_ap214(step)["volume_mm3"], rel=1e-6)
    assert verify_step_against_spec(stretched, plate).checks["volume_match"] is False


@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "-inf", "1e999"])
@pytest.mark.parametrize("point_index", [0, 5])
def test_non_finite_step_coordinates_are_rejected(bad: str, point_index: int) -> None:
    plate = _plate()
    step = export_step_ap214(plate)
    points = list(re.finditer(r"CARTESIAN_POINT\('',\(([^,]+),([^,]+),([^)]+)\)\)", step))
    m = points[point_index]
    tampered = step[: m.start()] + f"CARTESIAN_POINT('',({bad},{m.group(2)},{m.group(3)}))" + step[m.end() :]
    parsed = parse_step_ap214(tampered)
    assert parsed["geometry_valid"] is False
    verdict = verify_step_against_spec(tampered, plate)
    assert verdict.passed is False
    assert verdict.reward < 1.0


# --- invalid specifications ---------------------------------------------------------------


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
@pytest.mark.parametrize("axis", ["x_mm", "y_mm"])
def test_validate_rejects_non_finite_hole_coordinates(bad: float, axis: str) -> None:
    hole = replace(HoleFeature(20.0, 30.0, 6.0), **{axis: bad})
    spec = replace(_plate(), holes=(hole,))
    assert any(f"hole[0].{axis} must be finite" in e for e in spec.validate())


@pytest.mark.parametrize("tol", [NAN, INF, -0.1, True, "0.25"])
def test_verifier_rejects_invalid_tolerances(tol) -> None:
    plate = _plate()
    step = export_step_ap214(plate)
    with pytest.raises(ValueError):
        verify_step_against_spec(step, plate, bbox_tol_mm=tol)
    with pytest.raises(ValueError):
        verify_step_against_spec(step, plate, volume_rel_tol=tol)


def test_verifier_rejects_invalid_target_spec() -> None:
    plate = _plate()
    step = export_step_ap214(plate)
    with pytest.raises(ValueError):
        verify_step_against_spec(step, replace(plate, length_mm=NAN))
    with pytest.raises(ValueError):
        verify_step_against_spec(step, replace(plate, holes=(HoleFeature(NAN, 30.0, 6.0),)))


def test_huge_tolerance_cannot_be_smuggled_as_text() -> None:
    plate = _plate()
    step = export_step_ap214(plate)
    wrong = replace(plate, length_mm=300.0)
    assert verify_step_against_spec(step, wrong).checks["bbox_match"] is False


# --- MCP input types ----------------------------------------------------------------------


@pytest.mark.parametrize("value", ["100", True, NAN, INF, None, [100]])
def test_mcp_generate_rejects_non_numeric_or_non_finite_dimensions(value) -> None:
    resp = _mcp("generate_part_step", {**_base_args(), "length_mm": value})
    assert "error" in resp, resp
    assert resp["error"]["code"] == -32602


@pytest.mark.parametrize("value", ["20", True, NAN])
def test_mcp_generate_rejects_bad_hole_coordinates(value) -> None:
    args = {**_base_args(), "holes": [{"x_mm": value, "y_mm": 30.0, "diameter_mm": 6.0}]}
    resp = _mcp("generate_part_step", args)
    assert "error" in resp, resp


def test_mcp_generate_accepts_valid_numbers() -> None:
    resp = _mcp("generate_part_step", {**_base_args(), "holes": [{"x_mm": 20, "y_mm": 30.0, "diameter_mm": 6}]})
    assert "result" in resp, resp


@pytest.mark.parametrize(
    "extra",
    [
        {"target_spec_length": NAN},
        {"bbox_tol_mm": INF},
        {"bbox_tol_mm": NAN},
        {"volume_rel_tol": -1},
        {"bbox_tol_mm": "0.25"},
        {"bbox_tol_mm": True},
    ],
)
def test_mcp_verify_rejects_invalid_target_or_tolerances(extra: dict) -> None:
    plate = _plate()
    target = _base_args()
    if "target_spec_length" in extra:
        target = {**target, "length_mm": extra["target_spec_length"]}
    args = {"target_spec": target, "step_text": export_step_ap214(plate)}
    args.update({k: v for k, v in extra.items() if k != "target_spec_length"})
    resp = _mcp("verify_step_candidate", args)
    assert "error" in resp, resp


def test_mcp_verify_valid_candidate_passes() -> None:
    plate = _plate()
    target = {**_base_args(), "holes": [{"x_mm": 20.0, "y_mm": 30.0, "diameter_mm": 6.0}, {"x_mm": 80.0, "y_mm": 30.0, "diameter_mm": 6.0}]}
    resp = _mcp("verify_step_candidate", {"target_spec": target, "step_text": export_step_ap214(plate)})
    assert "result" in resp, resp
    import json

    assert json.loads(resp["result"]["content"][0]["text"])["passed"] is True


# --- generated scripts reflect the design ---------------------------------------------------


def test_build123d_scripts_are_family_specific() -> None:
    seen = {}
    for task in build_benchmark_tasks():
        spec = task["target"]
        script = generate_build123d_script(spec)
        ast_ok = compile(script, "<script>", "exec")
        assert ast_ok is not None
        seen.setdefault(spec.family, script)
    assert "Cylinder(" in seen["stepped_shaft"] and "boxes = " not in seen["stepped_shaft"]
    for family in ("l_bracket", "clevis_lug", "ribbed_housing"):
        boxes = re.search(r"boxes = (\[.*\])", seen[family]).group(1)
        assert boxes.count("(") >= 2, family


# --- repair does not copy the answer ---------------------------------------------------------


def test_repair_feedback_only_returns_pass_and_loss() -> None:
    task = build_benchmark_tasks()[3]
    fb = make_feedback(task["target"])(task["initial_draft"])
    assert set(vars(fb)) == {"passed", "loss"}


def test_repair_results_are_verified_and_not_always_identical_to_target() -> None:
    tasks = build_benchmark_tasks()
    identical = 0
    for task in tasks:
        target, draft = task["target"], task["initial_draft"]
        repaired = draft
        for _ in range(3):
            if verify_step_against_spec(export_step_ap214(repaired), target).passed:
                break
            repaired = search_repair(repaired, make_feedback(target))
        assert verify_step_against_spec(export_step_ap214(repaired), target).passed, task["task_id"]
        if (repaired.length_mm, repaired.width_mm, repaired.height_mm, repaired.wall_thickness_mm, repaired.holes) == (
            target.length_mm,
            target.width_mm,
            target.height_mm,
            target.wall_thickness_mm,
            target.holes,
        ):
            identical += 1
    # A copying oracle would reproduce every target exactly; the search stops within tolerance.
    assert identical < len(tasks)
