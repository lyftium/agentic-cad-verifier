"""End-to-end tests for STEP AP214 generation, verifier rewards, eval suite, and MCP server."""

from __future__ import annotations

import ast
import json

from agentic_cad.cad_kernel import (
    PART_FAMILIES,
    HoleFeature,
    PartSpec,
    analytical_properties,
    generate_build123d_script,
)
from agentic_cad.eval_suite import run_evaluation
from agentic_cad.mcp_server import handle_jsonrpc_request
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
            holes=(HoleFeature(x_mm=20.0, y_mm=20.0, diameter_mm=6.0),),
        )
        assert spec.validate() == []
        step = export_step_ap214(spec)
        parsed = parse_step_ap214(step)
        assert parsed["schema_valid"] is True
        assert parsed["solid_count"] == 1
        assert parsed["plane_count"] == 6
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
        height_mm=10.0,
        wall_thickness_mm=1.0,
        holes=(
            HoleFeature(x_mm=3.0, y_mm=15.0, diameter_mm=6.0),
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


def test_24_task_evaluation_improves_monotonically_with_verifier_repair() -> None:
    receipt = run_evaluation(max_repairs=3)
    assert receipt["n_tasks"] == 24
    b0 = receipt["summary"]["budget_0"]
    b1 = receipt["summary"]["budget_1"]
    b3 = receipt["summary"]["budget_3"]
    assert b0["passed"] == 6
    assert b1["passed"] > b0["passed"]
    assert b3["passed"] == 24
    assert b3["mean_reward"] == 1.0


def test_mcp_server_initialize_list_and_tool_calls() -> None:
    init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "agentic-cad-verifier"

    listed = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert names == {"list_part_families", "generate_part_step", "verify_step_candidate"}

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
