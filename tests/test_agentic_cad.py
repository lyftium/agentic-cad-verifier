"""End-to-end tests for STEP AP214 generation, verifier rewards, eval suite, and MCP server."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import pytest

from agentic_cad.cad_kernel import (
    PART_FAMILIES,
    HoleFeature,
    PartSpec,
    analytical_properties,
    generate_build123d_script,
)
from agentic_cad.eval_suite import run_evaluation
from agentic_cad.mcp_server import handle_jsonrpc_request
from agentic_cad.mesh import GeometryError
from agentic_cad.repair import search_repair
from agentic_cad.step_ap214 import export_step_ap214, parse_step_ap214
from agentic_cad.verifier import verify_step_against_spec


def _sample_plate() -> PartSpec:
    return PartSpec(
        part_id="PART-001",
        family="flanged_plate",
        length_mm=100.0,
        width_mm=60.0,
        height_mm=10.0,
        wall_thickness_mm=4.0,
        holes=(
            HoleFeature(x_mm=15.0, y_mm=15.0, diameter_mm=6.0),
            HoleFeature(x_mm=85.0, y_mm=45.0, diameter_mm=6.0),
        ),
    )


def test_all_five_part_families_roundtrip_step_and_pass_verifier() -> None:
    for idx, family in enumerate(PART_FAMILIES):
        spec = PartSpec(
            part_id=f"PART-FAM-{idx + 1:02d}",
            family=family,
            length_mm=100.0,
            width_mm=60.0,
            height_mm=20.0,
            wall_thickness_mm=4.0,
            holes=(
            HoleFeature(
                x_mm=20.0,
                y_mm=30.0 if family == "stepped_shaft" else 20.0,
                diameter_mm=6.0,
            ),
        ),
        )
        assert spec.validate() == []
        step = export_step_ap214(spec)
        parsed = parse_step_ap214(step)
        assert parsed["schema_valid"] is True
        assert parsed["solid_count"] == 1
        assert parsed["geometry_valid"] is True
        assert parsed["face_count"] >= 6
        assert parsed["plane_count"] == parsed["face_count"]
        if family != "flanged_plate":
            assert parsed["face_count"] > 6
        assert len(parsed["cylinders"]) == 1

        verdict = verify_step_against_spec(step, spec)
        assert verdict.passed is True
        assert verdict.reward == 1.0
        assert verdict.diagnostics == []


def test_verifier_catches_dfm_edge_clearance_and_wall_violations() -> None:
    target = _sample_plate()
    bad_spec = PartSpec(
        part_id="PART-BAD",
        family="flanged_plate",
        length_mm=100.0,
        width_mm=60.0,
        height_mm=1.0,
        wall_thickness_mm=1.0,
        holes=(
            HoleFeature(x_mm=6.0, y_mm=15.0, diameter_mm=6.0),
            HoleFeature(x_mm=85.0, y_mm=45.0, diameter_mm=6.0),
        ),
    )
    verdict = verify_step_against_spec(export_step_ap214(bad_spec), target)
    assert verdict.passed is False
    assert verdict.checks["dfm_clearance_ok"] is False
    assert 0.0 < verdict.reward < 1.0
    assert any("wall thickness" in d for d in verdict.diagnostics)
    assert any("edge clearance" in d for d in verdict.diagnostics)


def test_build123d_codegen_is_valid_python_ast() -> None:
    script = generate_build123d_script(_sample_plate(), "plate.step")
    tree = ast.parse(script)
    assert any(isinstance(node, ast.FunctionDef) and node.name == "build_part" for node in tree.body)


def test_24_task_evaluation_improves_with_search_repair() -> None:
    receipt = run_evaluation(max_repairs=3)
    assert receipt["n_tasks"] == 24
    b0 = receipt["summary"]["budget_0"]
    b1 = receipt["summary"]["budget_1"]
    b3 = receipt["summary"]["budget_3"]
    assert b0["passed"] == 6
    assert b1["passed"] > b0["passed"]
    assert b0["passed"] <= b1["passed"] <= b3["passed"] <= 24
    assert b3["mean_reward"] > b0["mean_reward"]
    saved = json.loads((Path(__file__).parents[1] / "results" / "eval_receipt.json").read_text())
    assert receipt == saved


def test_mcp_server_initialize_list_and_tool_calls() -> None:
    init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "agentic-cad-verifier"

    listed = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {
        "list_part_families",
        "generate_part_step",
        "verify_step_candidate",
        "audit_dxf_drawing",
        "export_qif3_from_summary",
    }


def test_mcp_audit_dxf_and_export_qif3() -> None:
    dxf_sample = "\n".join(
        [
            "0", "SECTION", "2", "ENTITIES",
            "0", "TEXT", "5", "T1", "1", "DATUM A",
            "0", "DIMENSION", "5", "D1", "42", "20.0", "1", "19.5",
            "0", "TOLERANCE", "5", "F1", "1", r"{\Fgdt;j}%%v{\Fgdt;n}0.2%%vA%%vD",
            "0", "ENDSEC", "0", "EOF",
        ]
    )
    r1 = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "audit_dxf_drawing", "arguments": {"dxf_text": dxf_sample}},
        }
    )
    assert r1 is not None and r1["result"]["isError"] is False
    p1 = json.loads(r1["result"]["content"][0]["text"])
    assert p1["n_fake_dims"] == 1
    assert p1["n_gdt_issues"] == 1
    assert p1["human_verified"] is False
    assert len(p1["sha256"]) == 64

    r2 = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "export_qif3_from_summary",
                "arguments": {
                    "part_name": "RIB-01",
                    "revision": "B",
                    "datums": ["A", "B"],
                    "tolerances": [{"name": "Hole Pos", "magnitude": 0.2}],
                },
            },
        }
    )
    assert r2 is not None and r2["result"]["isError"] is False
    p2 = json.loads(r2["result"]["content"][0]["text"])
    assert p2["schema"] == "qif.3.0"
    assert p2["n_datums"] == 2
    assert p2["n_characteristics"] == 1
    assert 'versionQIF="3.0.0"' in p2["qif_xml"]
    assert len(p2["sha256"]) == 64

    spec_dict = {
        "part_id": "PART-MCP-01",
        "family": "flanged_plate",
        "length_mm": 100.0,
        "width_mm": 60.0,
        "height_mm": 10.0,
        "wall_thickness_mm": 4.0,
        "holes": [{"x_mm": 15.0, "y_mm": 15.0, "diameter_mm": 6.0}],
    }
    gen = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "generate_part_step", "arguments": spec_dict},
        }
    )
    gen_payload = json.loads(gen["result"]["content"][0]["text"])
    assert gen_payload["properties"]["volume_mm3"] == analytical_properties(
        PartSpec(
            part_id="PART-MCP-01",
            family="flanged_plate",
            length_mm=100.0,
            width_mm=60.0,
            height_mm=10.0,
            wall_thickness_mm=4.0,
            holes=(HoleFeature(15.0, 15.0, 6.0),),
        )
    )["volume_mm3"]

    ver = handle_jsonrpc_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "verify_step_candidate",
                "arguments": {
                    "step_text": gen_payload["step_ap214"],
                    "target_spec": spec_dict,
                },
            },
        }
    )
    ver_payload = json.loads(ver["result"]["content"][0]["text"])
    assert ver_payload["passed"] is True
    assert ver_payload["reward"] == 1.0


def _plate() -> PartSpec:
    return PartSpec(
        part_id="BLOCK",
        family="flanged_plate",
        length_mm=100.0,
        width_mm=60.0,
        height_mm=10.0,
        wall_thickness_mm=4.0,
    )


def test_step_contains_closed_solid_with_measured_volume() -> None:
    plate = _plate()
    parsed = parse_step_ap214(export_step_ap214(plate))
    assert parsed["geometry_valid"] is True
    assert parsed["face_count"] == 6
    assert parsed["volume_mm3"] == pytest.approx(60000.0)
    assert parsed["wall_thickness_mm"] == pytest.approx(10.0)

    drilled = replace(plate, holes=(HoleFeature(20.0, 20.0, 6.0),))
    step = export_step_ap214(drilled)
    parsed = parse_step_ap214(step)
    assert parsed["geometry_valid"] is True
    polygon_area = 32 * 3.0**2 * math.sin(2 * math.pi / 32) / 2
    assert parsed["volume_mm3"] == pytest.approx(60000.0 - 10.0 * polygon_area, abs=0.01)
    assert parsed["hole_centers"][0] == pytest.approx((20.0, 20.0))
    assert "ANALYTICAL_VOLUME_MM3" not in step
    assert "WALL_THICKNESS_MM" not in step


def test_empty_and_open_shells_fail_even_with_metadata_comments() -> None:
    plate = _plate()
    step = export_step_ap214(plate)
    empty = re.sub(r"CLOSED_SHELL\(([^,]+),\([^)]*\)\)", r"CLOSED_SHELL(\1,())", step)
    assert empty != step
    empty = empty.replace("\nDATA;\n", "\nDATA;\n/* ANALYTICAL_VOLUME_MM3=60000 */\n/* WALL_THICKNESS_MM=10 */\n", 1)
    assert verify_step_against_spec(empty, plate).passed is False

    def drop_face(match):
        faces = match.group(2).split(",")
        return f"CLOSED_SHELL({match.group(1)},({','.join(faces[1:])}))"

    opened = re.sub(r"CLOSED_SHELL\(([^,]+),\(([^)]*)\)\)", drop_face, step)
    assert opened != step
    verdict = verify_step_against_spec(opened, plate)
    assert verdict.passed is False
    assert verdict.checks["schema_valid"] is False


def test_verification_uses_file_coordinates_not_comments() -> None:
    plate = _plate()
    step = export_step_ap214(plate)

    def double_x(match):
        x, y, z = (float(v) for v in match.group(1).split(","))
        return f"CARTESIAN_POINT('',({2 * x:.6f},{y:.6f},{z:.6f}))"

    stretched = re.sub(r"CARTESIAN_POINT\('',\(([^)]*)\)\)", double_x, step)
    stretched = stretched.replace("\nDATA;\n", "\nDATA;\n/* ANALYTICAL_VOLUME_MM3=60000 */\n", 1)
    parsed = parse_step_ap214(stretched)
    assert parsed["volume_mm3"] == pytest.approx(120000.0)
    assert verify_step_against_spec(stretched, plate).checks["volume_match"] is False


def test_repair_search_does_not_copy_target_values() -> None:
    from agentic_cad.repair import RepairFeedback

    candidate = _plate()
    seen = []

    def feedback(spec):
        seen.append(spec)
        return RepairFeedback(abs(spec.length_mm - 96.0) < 1e-9, abs(spec.length_mm - 96.0))

    repaired = search_repair(candidate, feedback)
    assert repaired.length_mm == pytest.approx(96.0)
    assert repaired in seen
    assert replace(repaired, length_mm=candidate.length_mm) == candidate


def test_unsupported_hole_is_rejected() -> None:
    bad = replace(_plate(), holes=(HoleFeature(1.0, 20.0, 6.0),))
    with pytest.raises(GeometryError):
        export_step_ap214(bad)


def test_search_repair_with_trace_records_accepted_and_reverted_steps() -> None:
    from agentic_cad.repair import make_feedback, search_repair_with_trace

    target = _plate()
    perturbed = replace(target, length_mm=104.0, width_mm=58.0)
    repaired, trace = search_repair_with_trace(perturbed, make_feedback(target))
    assert repaired == search_repair(perturbed, make_feedback(target))
    assert trace.passed is True
    assert trace.final_loss <= trace.initial_loss
    assert trace.accepted_steps >= 1
    assert trace.evaluations >= trace.accepted_steps
    payload = trace.to_dict()
    assert json.loads(json.dumps(payload))["accepted_steps"] == trace.accepted_steps
    assert "reverted_steps" in payload
    assert "steps" in payload and len(payload["steps"]) == trace.evaluations
