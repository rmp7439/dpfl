"""Regression tests for fail-closed privacy history validation."""
import json
import unittest

from scripts.run_federated import validate_privacy_history


class TestPrivacyHistory(unittest.TestCase):
    def setUp(self):
        self.stats = [
            {"client_id": "0", "sample_rate": 0.1, "sigma": 1.0, "dp_steps": 10},
            {"client_id": "1", "sample_rate": 0.2, "sigma": 1.0, "dp_steps": 5},
        ]
        self.history = [(1, json.dumps(self.stats)), (2, json.dumps(self.stats))]

    def test_complete_history(self):
        self.assertEqual(validate_privacy_history([20, 30], self.history, 2, 2),
                         {1: self.stats, 2: self.stats})

    def test_incomplete_history(self):
        with self.assertRaises(RuntimeError):
            validate_privacy_history([20, 30], self.history[:1], 2, 2)
        with self.assertRaises(RuntimeError):
            validate_privacy_history([20], self.history, 2, 2)

    def test_duplicate_or_unexpected_round(self):
        for bad_round in (1, 3):
            with self.subTest(round=bad_round), self.assertRaises(RuntimeError):
                validate_privacy_history([20, 30], [self.history[0], (bad_round, self.history[1][1])], 2, 2)

    def test_invalid_client_roster(self):
        for stats in (self.stats[:1], [self.stats[0], self.stats[0]],
                      [self.stats[0], dict(self.stats[1], client_id="2")]):
            with self.subTest(stats=stats), self.assertRaises(RuntimeError):
                validate_privacy_history([20], [(1, json.dumps(stats))], 1, 2)

    def test_invalid_accounting_parameters(self):
        for field, value in (("sample_rate", 0), ("sample_rate", 1.1),
                             ("sample_rate", float("nan")), ("sigma", 0),
                             ("sigma", float("inf")), ("dp_steps", 0),
                             ("dp_steps", 1.5)):
            with self.subTest(field=field, value=value), self.assertRaises(RuntimeError):
                stats = [dict(self.stats[0], **{field: value}), self.stats[1]]
                validate_privacy_history([20], [(1, json.dumps(stats))], 1, 2)

    def test_missing_or_malformed_payload(self):
        for payload in ("", "{", "null", "{}", "[{}]"):
            with self.subTest(payload=payload), self.assertRaises(RuntimeError):
                validate_privacy_history([20], [(1, payload)], 1, 2)


if __name__ == "__main__":
    unittest.main()
