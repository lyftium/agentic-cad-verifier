from __future__ import annotations

from agentic_cad.frontier_eval import (
    build_adversarial_tasks,
    check_spec_feasibility,
    run_frontier_evaluation,
)


def test_adversarial_tasks_are_all_detected_infeasible() -> None:
    adv = build_adversarial_tasks()
    assert len(adv) == 6
    for task in adv:
        reasons = check_spec_feasibility(task["target"], task["constraints"])
        assert reasons, f"Expected infeasibility reasons for {task['task_id']}"


def test_frontier_eval_receipt_schema_and_zero_false_accept() -> None:
    receipt = run_frontier_evaluation(seed=42)
    assert receipt["schema"] == "agentic_cad.frontier_eval_receipt.v1"
    assert receipt["n_solvable"] == 24
    assert receipt["n_adversarial"] == 6
    assert receipt["n_total_tasks"] == 30

    policies = receipt["policies"]
    assert set(policies) == {
        "zero_shot_nominal",
        "random_search_k3",
        "single_step_rule_repair",
        "closed_loop_mcp_agent_k5",
    }

    mcp = policies["closed_loop_mcp_agent_k5"]
    assert mcp["solvable_passed"] == 24
    assert mcp["solvable_pass_at_5"] == 1.0
    assert mcp["adversarial_abstained"] == 6
    assert mcp["adversarial_abstention_rate"] == 1.0
    assert mcp["false_accept_count"] == 0

    zero = policies["zero_shot_nominal"]
    assert zero["adversarial_abstained"] == 0
    assert zero["false_accept_count"] == 6
