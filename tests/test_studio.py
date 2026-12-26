"""Tests for the CAD Repair Studio API handlers (called without opening a socket)."""

from __future__ import annotations

import json
from dataclasses import replace

from agentic_cad.eval_suite import build_benchmark_tasks, repair_step_once
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.studio import MAX_BODY_BYTES, dispatch, repair_trace, spec_from_dict
from agentic_cad.verifier import verify_step_against_spec

PLATE = {
    "part_id": "PART-T",
    "family": "flanged_plate",
    "length_mm": 100.0,
    "width_mm": 60.0,
    "height_mm": 10.0,
    "wall_thickness_mm": 4.0,
    "holes": [{"x_mm": 15.0, "y_mm": 15.0, "diameter_mm": 6.0}],
}


def _post(path: str, payload) -> tuple[int, dict]:
    body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
    resp = dispatch("POST", path, body)
    return resp.status, json.loads(resp.body)


def test_index_and_health() -> None:
    page = dispatch("GET", "/")
    assert page.status == 200
    assert page.content_type.startswith("text/html")
    assert b"CAD Repair Studio" in page.body
    assert b"https://" not in page.body  # no CDN assets
    status, health = 200, json.loads(dispatch("GET", "/api/health").body)
    assert status == 200 and health["status"] == "ok"


def test_families_and_tasks() -> None:
    fams = json.loads(dispatch("GET", "/api/families").body)
    assert [f["name"] for f in fams["families"]] == [
        "flanged_plate",
        "l_bracket",
        "stepped_shaft",
        "clevis_lug",
        "ribbed_housing",
    ]
    tasks = json.loads(dispatch("GET", "/api/tasks").body)["tasks"]
    assert len(tasks) == 24
    assert tasks[0]["part_id"] == "PART-001"
    assert tasks[-1]["part_id"] == "PART-024"


def test_render_svg_for_every_family() -> None:
    for family in ("flanged_plate", "l_bracket", "stepped_shaft", "clevis_lug", "ribbed_housing"):
        status, data = _post("/api/render", {"spec": dict(PLATE, family=family)})
        assert status == 200
        assert data["svg"].startswith("<svg")
        assert "Front view" in data["svg"] and "Top view" in data["svg"]
        assert "L = 100 mm" in data["svg"]


def test_generate_and_verify_candidate_spec() -> None:
    status, gen = _post("/api/generate", {"spec": PLATE})
    assert status == 200
    assert gen["step_ap214"].startswith("ISO-10303-21;")
    assert "build123d" in gen["build123d_script"]

    status, ver = _post("/api/verify", {"step_text": gen["step_ap214"], "target": PLATE})
    assert status == 200
    assert ver["passed"] is True
    assert ver["reward"] == 1.0
    assert set(ver["checks"]) == {
        "schema_valid",
        "bbox_match",
        "volume_match",
        "hole_match",
        "dfm_clearance_ok",
    }


def test_verify_benchmark_task_uses_initial_draft() -> None:
    status, ver = _post("/api/verify", {"task_id": "PART-002"})
    assert status == 200
    task = build_benchmark_tasks()[1]
    expected = verify_step_against_spec(export_step_ap214(task["initial_draft"]), task["target"])
    assert ver["reward"] == expected.reward
    assert ver["checks"] == expected.checks


def test_repair_trace_matches_eval_suite_logic() -> None:
    for task in build_benchmark_tasks():
        status, data = _post("/api/repair", {"task_id": task["target"].part_id})
        assert status == 200
        cand = task["initial_draft"]
        expected_rewards = []
        for step in range(4):
            res = verify_step_against_spec(export_step_ap214(cand), task["target"])
            expected_rewards.append(res.reward)
            if res.passed:
                break
            cand = repair_step_once(cand, task["target"], res)
        assert data["rewards"] == expected_rewards
        assert data["final_passed"] is res.passed


def test_repair_trace_helper_records_actions() -> None:
    task = build_benchmark_tasks()[3]
    steps = repair_trace(task["initial_draft"], task["target"])
    assert steps[0]["iteration"] == 0
    assert steps[-1]["passed"] is True
    assert all(s["svg"].startswith("<svg") for s in steps)
    assert steps[0]["action"] is not None


def test_custom_repair_candidate() -> None:
    target = spec_from_dict(PLATE)
    cand = replace(target, length_mm=104.0)
    status, data = _post(
        "/api/repair",
        {"target": PLATE, "candidate": dict(PLATE, length_mm=104.0)},
    )
    assert status == 200
    assert data["steps"][0]["checks"]["bbox_match"] is False
    assert data["final_passed"] is True
    assert cand.length_mm == 104.0


def test_malformed_inputs_return_clear_errors() -> None:
    status, err = _post("/api/verify", b"{not json")
    assert status == 400 and "not valid JSON" in err["error"]

    status, err = _post("/api/render", {"spec": {"family": "flanged_plate"}})
    assert status == 400 and "missing required field" in err["error"]

    status, err = _post("/api/render", {"spec": dict(PLATE, family="teapot")})
    assert status == 400 and "family" in err["error"]

    status, err = _post("/api/render", {"spec": dict(PLATE, length_mm=-5)})
    assert status == 400 and "length_mm" in err["error"]

    status, err = _post("/api/render", {"spec": dict(PLATE, width_mm="wide")})
    assert status == 400 and "must be a number" in err["error"]

    status, err = _post("/api/verify", {"task_id": "PART-999"})
    assert status == 404

    status, err = _post("/api/verify", {"step_text": "", "target": PLATE})
    assert status == 400 and "empty" in err["error"]


def test_non_step_text_is_verified_not_executed() -> None:
    status, ver = _post("/api/verify", {"step_text": "print('hello')\nimport os", "target": PLATE})
    assert status == 200
    assert ver["passed"] is False
    assert ver["checks"]["schema_valid"] is False
    assert ver["warnings"]


def test_body_size_limit() -> None:
    status, err = _post("/api/verify", b"{" + b" " * (MAX_BODY_BYTES + 1) + b"}")
    assert status == 413
    assert "limit" in err["error"]


def test_downloads() -> None:
    for kind, marker in (("step", b"ISO-10303-21;"), ("script", b"build123d"), ("report", b"studio_review_report")):
        resp = dispatch("POST", "/api/download", json.dumps({"kind": kind, "spec": PLATE}).encode())
        assert resp.status == 200
        assert marker in resp.body
        assert any(k == "Content-Disposition" for k, _ in resp.headers)
    resp = dispatch("POST", "/api/download", json.dumps({"kind": "exe", "spec": PLATE}).encode())
    assert resp.status == 404


def test_unknown_routes_and_methods() -> None:
    assert dispatch("GET", "/api/nope").status == 404
    assert dispatch("POST", "/api/tasks", b"{}").status == 405
    assert dispatch("DELETE", "/api/tasks").status == 405


def test_svg_escapes_part_id() -> None:
    status, data = _post("/api/render", {"spec": dict(PLATE, part_id="<script>x</script>")})
    assert status == 200
    assert "<script>" not in data["svg"]


def test_unsupported_geometry_returns_bad_request() -> None:
    spec = dict(PLATE, holes=[{"x_mm": 1.0, "y_mm": 15.0, "diameter_mm": 6.0}])
    status, data = _post("/api/generate", {"spec": spec})
    assert status == 400
    assert data["error"]
