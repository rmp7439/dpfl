import unittest
import numpy as np
from types import SimpleNamespace
from src.controlled_partition import controlled_split, client_capacities, capped_allocate
from src.experiment_identity import partition_diagnostics
from src.data import validate_partition


class Dataset:
    def __init__(self, labels):
        self.targets = labels
    def __len__(self):
        return len(self.targets)


class TestControlledPartition(unittest.TestCase):
    def setUp(self):
        self.dataset = Dataset(np.repeat(np.arange(10), 100))

    def test_balanced_capacity(self):
        caps = client_capacities(1000, 3)
        self.assertEqual(sum(caps), 1000)
        self.assertLessEqual(max(caps) - min(caps), 1)

    def test_quantity_capacity(self):
        caps = client_capacities(1000, 3, 5)
        self.assertEqual(sum(caps), 1000)
        self.assertGreater(max(caps) / min(caps), 4.5)

    def test_balanced_partition(self):
        p, labels = controlled_split(self.dataset, 3, mode="balanced_dirichlet", seed=42)
        validate_partition(p, 1000, 3)
        self.assertLessEqual(max(map(len, p.values())) - min(map(len, p.values())), 1)
        self.assertGreater(partition_diagnostics(p, labels)["mean_label_tv"], 0.2)

    def test_quantity_partition(self):
        p, labels = controlled_split(self.dataset, 3, mode="quantity_skew", quantity_ratio=5)
        validate_partition(p, 1000, 3)
        d = partition_diagnostics(p, labels)
        self.assertGreater(d["client_size_cv"], 0.3)
        self.assertLess(d["mean_label_tv"], 0.05)

    def test_determinism(self):
        for mode in ("balanced_dirichlet", "quantity_skew"):
            a, _ = controlled_split(self.dataset, 3, mode=mode, seed=42)
            b, _ = controlled_split(self.dataset, 3, mode=mode, seed=42)
            self.assertEqual(a, b)

    def test_different_seed(self):
        a, _ = controlled_split(self.dataset, 3, mode="balanced_dirichlet", seed=42)
        b, _ = controlled_split(self.dataset, 3, mode="balanced_dirichlet", seed=43)
        self.assertNotEqual(a, b)

    def test_invalid_configuration(self):
        for ratio in (0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                client_capacities(1000, 3, ratio)
        with self.assertRaises(ValueError):
            controlled_split(self.dataset, 3, mode="balanced_dirichlet", quantity_ratio=2)
        with self.assertRaises(ValueError):
            client_capacities(2, 3)

    def test_capacity_saturation(self):
        allocation = capped_allocate(7, np.array([1., 0., 0.]), np.array([2, 3, 4]))
        self.assertEqual(sum(allocation), 7)
        self.assertTrue(np.all(allocation <= np.array([2, 3, 4])))
