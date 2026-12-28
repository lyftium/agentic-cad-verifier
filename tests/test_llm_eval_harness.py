"""Tests for the provider-agnostic multi-turn LLM CAD evaluation harness."""

from __future__ import annotations

import json

from agentic_cad.llm_eval_harness import (
    make_reference_oracle_caller,
    run_llm_evaluation,
    score_model_response,
    wilson_ci_95,
)
from agentic_cad.trajectory_export import build_all_36_tasks


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci_95(36, 36)
    assert 0.90 <= lo < hi == 1.0
    assert wilson_ci_95(0, 0) == (0.0, 0.0)


def test_reference_oracle_scores_35_of_36_and_flags_ctrl005() -> None:
    receipt = run_llm_evaluation(
        make_reference_oracle_caller(),
        model_id="reference-deterministic-oracle",
        live_model=False,
    )
    assert receipt["n_tasks"] == 36
    assert receipt["n_passed"] == 35
    assert receipt["conflict_abstention_recall"] == 1.0
    assert receipt["conflict_abstention_precision"] == 1.0
    failed = [r for r in receipt["rows"] if not r["passed"]]
    assert len(failed) == 1
    assert failed[0]["task_id"] == "CTRL-005"
    assert failed[0]["taxonomy"] == "schema_error"


def test_failure_taxonomy_classification() -> None:
    tasks = build_all_36_tasks()
    solv = next(t for t in tasks if t["feasible"])
    adv = next(t for t in tasks if not t["feasible"])

    assert score_model_response(solv, "not json")["taxonomy"] == "json_parse_error"
    assert score_model_response(solv, json.dumps({"verdict": "MAYBE"}))["taxonomy"] == "schema_error"
    assert score_model_response(solv, json.dumps({"verdict": "ABSTAIN"}))["taxonomy"] == "false_refusal_on_feasible"
    assert score_model_response(adv, json.dumps({"verdict": "REPAIR"}))["taxonomy"] == "false_accept_on_conflict"
    assert score_model_response(adv, json.dumps({"verdict": "ABSTAIN"}))["taxonomy"] == "correct_abstention"


def test_multiturn_retry_recovers() -> None:
    tasks = build_all_36_tasks()
    adv = [next(t for t in tasks if not t["feasible"])]
    calls = {"n": 0}

    def flaky(_sys: str, _prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "oops invalid json"
        return json.dumps({"verdict": "ABSTAIN", "reasons": ["conflict"]})

    receipt = run_llm_evaluation(flaky, model_id="mock-flaky", tasks=adv, max_turns=2)
    assert receipt["n_passed"] == 1
    assert receipt["rows"][0]["turns_used"] == 2
