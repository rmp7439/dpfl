import unittest
from torch.utils.data import Subset
from src.experiment_identity import experiment_identity, partition_diagnostics, source_indices
from src.matched import compare_matched_runs, MATCH_FIELDS
from copy import deepcopy


class TestExperimentIdentity(unittest.TestCase):
    def test_nested_subset(self):
        self.assertEqual(source_indices(Subset(Subset(range(10), [4, 8, 2]), [2, 0])), [2, 4])

    def test_partition_order(self):
        a = experiment_identity(range(4), range(2), {0: [0, 1], 1: [2, 3]})
        b = experiment_identity(range(4), range(2), {1: [2, 3], 0: [0, 1]})
        c = experiment_identity(range(4), range(2), {0: [1, 0], 1: [2, 3]})
        self.assertEqual(a, b)
        self.assertNotEqual(a["partition_hash"], c["partition_hash"])

    def test_selection_identity(self):
        a = experiment_identity(Subset(range(5), [0, 1]), range(2), {0: [0, 1]})
        b = experiment_identity(Subset(range(5), [0, 2]), range(2), {0: [0, 1]})
        self.assertNotEqual(a["train_selection_hash"], b["train_selection_hash"])
        self.assertNotEqual(a["partition_hash"], b["partition_hash"])

    def test_pure_label_skew(self):
        d = partition_diagnostics({0: [0, 1], 1: [2, 3]}, [0, 0, 1, 1])
        self.assertEqual(d["client_size_cv"], 0)
        self.assertAlmostEqual(d["mean_label_tv"], 0.5)

    def test_pure_quantity_skew(self):
        d = partition_diagnostics({0: [0, 1], 1: [2, 3, 4, 5]}, [0, 1, 0, 1, 0, 1])
        self.assertGreater(d["client_size_cv"], 0)
        self.assertAlmostEqual(d["weighted_label_tv"], 0)

    def test_empty_client(self):
        with self.assertRaises(ValueError):
            partition_diagnostics({0: [0], 1: []}, [0])


class TestMatchedRuns(unittest.TestCase):
    def setUp(self):
        base = dict.fromkeys(MATCH_FIELDS, "same")
        base.update(seed=42, alpha=0.1, num_clients=2, number_of_communication_rounds=2,
                    secure_rng=False, per_round_test_accuracy=[20., 30.],
                    final_test_accuracy=30., per_round_participation=[
                        dict(round=i, num_success=2, num_failures=0, actual_clients=["0", "1"])
                        for i in (1, 2)])
        self.control = dict(base, dp_enabled=False, execution_status="Success")
        self.private = deepcopy(base)
        self.private.update(dp_enabled=True, run_status="Success",
                            privacy_bound_status="accountant_estimate_only",
                            training_metrics_released=False, per_round_train_loss=[],
                            epsilon=3.99, planned_epsilon=3.99, target_epsilon=4.,
                            sigma=1.2, per_round_test_accuracy=[18., 25.],
                            final_test_accuracy=25.)

    def test_valid_pair(self):
        result = compare_matched_runs(self.control, self.private)
        self.assertEqual(result["accuracy_gap_pp"], 5)
        self.assertEqual(result["per_round_gap_pp"], [2, 5])

    def test_every_matching_field_required(self):
        for field in MATCH_FIELDS:
            with self.subTest(field=field):
                altered = deepcopy(self.private)
                altered[field] = None
                with self.assertRaises((ValueError, TypeError)):
                    compare_matched_runs(self.control, altered)

    def test_target_exceeded(self):
        self.private["target_epsilon"] = 3.0
        with self.assertRaises(ValueError):
            compare_matched_runs(self.control, self.private)

    def test_failed_client(self):
        self.private["per_round_participation"][0]["num_failures"] = 1
        with self.assertRaises(ValueError):
            compare_matched_runs(self.control, self.private)

    def test_private_loss_rejected(self):
        self.private["per_round_train_loss"] = [1., 2.]
        with self.assertRaises(ValueError):
            compare_matched_runs(self.control, self.private)
