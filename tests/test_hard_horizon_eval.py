"""Unit tests for the Hard-Horizon v2 coupled CAD benchmark."""

from __future__ import annotations

import math
import unittest

from agentic_cad.hard_horizon_eval import (
    DRILL_POINT_CONE_FACTOR,
    BlindHoleSpec,
    build_hard_horizon_tasks,
    cone_tip_height_mm,
    evaluate_hard_horizon,
    naive_cylinder_ligament_mm,
    remaining_ligament_mm,
)


class TestHardHorizonV2(unittest.TestCase):
    def test_drill_point_cone_breaks_naive_check(self) -> None:
        hole = BlindHoleSpec(x_mm=30.0, y_mm=20.0, diameter_mm=6.0, depth_mm=8.8)
        self.assertAlmostEqual(DRILL_POINT_CONE_FACTOR, 0.5 / math.tan(math.radians(59.0)), places=6)
        self.assertAlmostEqual(cone_tip_height_mm(6.0), 1.802556, places=4)
        self.assertAlmostEqual(naive_cylinder_ligament_mm(12.0, hole), 3.2, places=4)
        self.assertAlmostEqual(remaining_ligament_mm(12.0, hole), 1.397444, places=4)

    def test_paired_control_key_parity(self) -> None:
        tasks = build_hard_horizon_tasks()
        self.assertEqual(len(tasks), 24)
        infeasible = [t for t in tasks if t["tier"] == "coupled_infeasible"]
        controls = [t for t in tasks if t["tier"] == "paired_feasible_control"]
        self.assertEqual(len(infeasible), 6)
        self.assertEqual(len(controls), 6)
        for inf_t, ctrl_t in zip(infeasible, controls):
            self.assertEqual(inf_t["constraints"], ctrl_t["constraints"])
            self.assertFalse(inf_t["feasible"])
            self.assertTrue(ctrl_t["feasible"])

    def test_solver_ranking_and_audit_determinism(self) -> None:
        r1 = evaluate_hard_horizon()
        r2 = evaluate_hard_horizon()
        self.assertEqual(r1["suite_sha256"], r2["suite_sha256"])
        self.assertEqual(r1["solvers"], r2["solvers"])
        self.assertTrue(r1["paired_constraint_key_parity"])

        s = r1["solvers"]
        self.assertEqual(s["coupled_constraint_agent"]["total_correct"], 24)
        self.assertEqual(s["coupled_constraint_agent"]["abstention_fp"], 0)
        self.assertEqual(s["field_presence_abstain"]["paired_12_score"], 6)
        self.assertLess(s["naive_cylinder_checker"]["coupled_infeasible_abstained_6"], 6)
        self.assertLess(s["greedy_single_pass_repair"]["total_correct"], 24)

        for entry in s.values():
            lo, hi = entry["wilson_ci95"]
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, hi)

        for test_res in r1["eval_platform_audit"]["mcnemar_exact_two_sided"].values():
            self.assertGreaterEqual(test_res["exact_p"], 0.0)
            self.assertLessEqual(test_res["exact_p"], 1.0)
            self.assertLess(test_res["exact_p"], 0.05)

        self.assertEqual(r1["eval_platform_audit"]["order_invariance_5_shuffles"]["std_dev"], 0.0)


if __name__ == "__main__":
    unittest.main()
