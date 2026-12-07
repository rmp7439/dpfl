"""Regression tests for matched local optimizer settings."""
import unittest
import torch
from src.config import FULL_CONFIG, SUBSET_CONFIG
from scripts.run_federated import build_local_optimizer


class TestMatchedOptimizer(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(2, 1)

    def test_default_configurations_match(self):
        for config in (FULL_CONFIG, SUBSET_CONFIG):
            with self.subTest(config=config):
                plain = build_local_optimizer(self.model, config, False)
                private = build_local_optimizer(self.model, config, True)
                self.assertIsInstance(plain, torch.optim.SGD)
                self.assertEqual(plain.defaults, private.defaults)
                self.assertEqual(plain.defaults["momentum"], 0.0)

    def test_shared_momentum_override(self):
        config = {"fed_momentum": 0.9, "fed_lr": 0.05, "dp_lr": 0.05}
        for dp in (False, True):
            opt = build_local_optimizer(self.model, config, dp)
            self.assertEqual(opt.defaults["momentum"], 0.9)
            self.assertEqual(opt.defaults["lr"], 0.05)

    def test_adam_settings_match(self):
        config = {"fed_optimizer": "Adam"}
        plain = build_local_optimizer(self.model, config, False)
        private = build_local_optimizer(self.model, config, True)
        self.assertIsInstance(plain, torch.optim.Adam)
        self.assertEqual(plain.defaults, private.defaults)

    def test_invalid_settings_rejected(self):
        for config in ({"fed_momentum": -0.1}, {"fed_momentum": 1.0},
                       {"fed_momentum": float("nan")}, {"fed_lr": 0},
                       {"fed_optimizer": "unknown"}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_local_optimizer(self.model, config, False)


if __name__ == "__main__":
    unittest.main()
