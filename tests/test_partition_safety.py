"""Regression tests for partition correctness and invalid inputs."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from src.data import dirichlet_split, validate_partition


class TestPartitionSafety(unittest.TestCase):
    def test_noncontiguous_classes(self):
        dataset = SimpleNamespace(targets=[0, 2, 5] * 100)
        np.random.seed(42)
        clients, labels = dirichlet_split(dataset, 3, 10.0)
        self.assertEqual(set(labels), {0, 2, 5})
        assigned = [i for indices in clients.values() for i in indices]
        self.assertEqual(sorted(assigned), list(range(300)))

    def test_empty_client_rejected(self):
        dataset = SimpleNamespace(targets=[0] * 10)
        with patch("src.data.np.random.dirichlet", return_value=np.array([1.0, 0.0])):
            with self.assertRaisesRegex(ValueError, "Empty client"):
                dirichlet_split(dataset, 2, 0.1)

    def test_invalid_parameters(self):
        dataset = SimpleNamespace(targets=[0, 1, 2])
        for clients, alpha in ((0, 0.1), (4, 0.1), (1.5, 0.1),
                               (True, 0.1), (2, 0), (2, float("nan")),
                               (2, float("inf"))):
            with self.subTest(clients=clients, alpha=alpha), self.assertRaises(ValueError):
                dirichlet_split(dataset, clients, alpha)

    def test_invalid_partitions_rejected(self):
        for partition in ({0: [0, 1], 1: [1]},
                          {0: [0], 1: [1, 3]},
                          {0: [0], 2: [1, 2]},
                          {0: [0, 1, 2], 1: []}):
            with self.subTest(partition=partition), self.assertRaises(ValueError):
                validate_partition(partition, 3, 2)

    def test_valid_partition(self):
        validate_partition({0: [2, 0], 1: [1]}, 3, 2)


if __name__ == "__main__":
    unittest.main()
