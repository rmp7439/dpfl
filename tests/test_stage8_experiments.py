import unittest
from src.stage8_experiments import experiment_plan, aggregate_pairs, validate_configuration
from scripts.run_stage8 import command
from pathlib import Path


class TestStage8Experiments(unittest.TestCase):
    def test_pilot_matrix(self):
        plan = experiment_plan("pilot")
        self.assertEqual(len(plan), 12)
        self.assertEqual(sum(r["control_id"] is not None for r in plan), 6)

    def test_full_matrix(self):
        plan = experiment_plan("full")
        self.assertEqual(len(plan), 120)
        self.assertEqual(len({r["id"] for r in plan}), 120)
        lookup = {r["id"]: r for r in plan}
        for row in plan:
            if row["control_id"]:
                control = lookup[row["control_id"]]
                for key in ("seed", "partition_mode", "alpha", "quantity_ratio", "rounds", "full"):
                    self.assertEqual(control[key], row[key])
                self.assertIsNone(control["target_epsilon"])

    def test_quantity_command(self):
        row = next(r for r in experiment_plan("pilot") if r["partition_mode"] == "quantity_skew" and r["control_id"])
        cmd = command(row, Path("example"))
        self.assertNotIn("--alpha", cmd)
        self.assertIn("--target-epsilon", cmd)
        self.assertNotIn("--full", cmd)

    def test_config_rejects_wrong_run(self):
        with self.assertRaises(ValueError):
            validate_configuration({}, experiment_plan("pilot")[0])

    def observations(self):
        return [dict(partition_mode="dirichlet", alpha=0.1, quantity_ratio=1.,
                     target_epsilon=4., seed=seed, control_accuracy=30.,
                     private_accuracy=30.-gap, accuracy_gap_pp=gap,
                     epsilon=3.99, sigma=1.2) for seed, gap in [(42, 2.), (43, 4.), (44, 6.)]]

    def test_paired_sample_sd(self):
        result = aggregate_pairs(self.observations(), [42, 43, 44])[0]
        self.assertEqual(result["accuracy_gap_pp_mean"], 4.)
        self.assertEqual(result["accuracy_gap_pp_sample_sd"], 2.)

    def test_incomplete_and_duplicate_seeds(self):
        rows = self.observations()
        for invalid in (rows[:2], [rows[0], rows[0], rows[2]]):
            with self.assertRaises(ValueError):
                aggregate_pairs(invalid, [42, 43, 44])
