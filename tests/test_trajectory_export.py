"""Tests for the SFT / RLVR / GRPO multi-turn trajectory compiler."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from agentic_cad.trajectory_export import (
    POLICIES,
    build_all_36_tasks,
    compile_trajectories,
    compute_grpo_advantages,
    main as export_main,
)


@pytest.fixture(scope="module")
def compiled_bundle():
    return compile_trajectories(seed=42)


def test_task_count_and_tiers() -> None:
    tasks = build_all_36_tasks()
    assert len(tasks) == 36
    assert sum(1 for t in tasks if t["tier"] == "adversarial_infeasible") == 6
    assert sum(1 for t in tasks if t["tier"] == "paired_control_feasible") == 6


def test_grpo_advantages_zero_mean() -> None:
    advs = compute_grpo_advantages([0.0, 0.2, 0.8, 1.0])
    assert abs(math.fsum(advs)) < 1e-4
    # Constant reward group collapses cleanly to all zeros (no divide-by-zero)
    assert compute_grpo_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]


def test_compile_trajectories_invariants(compiled_bundle) -> None:
    records, receipt = compiled_bundle
    assert len(records) == 36 * len(POLICIES)
    assert receipt["n_trajectories"] == 144
    assert receipt["zero_leakage"] is True
    assert receipt["split_group_overlap_count"] == 0
    assert receipt["max_abs_grpo_group_sum"] < 1e-3
    # 35/36 reach reward 1.0; CTRL-005 (clevis_lug) fails solid-material validation upstream
    assert receipt["n_sft_preferred"] == 35

    for r in records:
        assert r["messages"][0]["role"] == "system"
        assert r["messages"][1]["role"] == "user"
        assert r["messages"][-1]["role"] == "assistant"
        assert -0.5 <= r["rlvr_reward"] <= 1.0


def test_cli_writes_expected_artifacts(tmp_path: Path) -> None:
    rc = export_main(["--out-dir", str(tmp_path), "--sample-limit", "4"])
    assert rc == 0
    receipt = json.loads((tmp_path / "cad_rlvr_trajectories_receipt.json").read_text())
    assert receipt["zero_leakage"] is True
    sample_lines = (tmp_path / "cad_rlvr_trajectories_sample.jsonl").read_text().splitlines()
    assert len(sample_lines) == 4
