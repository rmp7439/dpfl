"""Regression tests for accountant-derived DP optimizer step counts."""
import unittest
from types import SimpleNamespace
from opacus.accountants import RDPAccountant
from scripts.run_federated import read_rdp_steps


class TestAccountantSteps(unittest.TestCase):
    def test_actual_steps_from_opacus(self):
        accountant = RDPAccountant()
        for _ in range(7):
            accountant.step(noise_multiplier=1.0, sample_rate=0.1)
        self.assertEqual(read_rdp_steps(accountant, 0.1, 1.0), 7)

    def test_multiple_matching_history_entries(self):
        accountant = SimpleNamespace(history=[(1.0, 0.1, 3), (1.0, 0.1, 4)])
        self.assertEqual(read_rdp_steps(accountant, 0.1, 1.0), 7)

    def test_empty_history_rejected(self):
        with self.assertRaises(RuntimeError):
            read_rdp_steps(RDPAccountant(), 0.1, 1.0)

    def test_variable_schedule_rejected(self):
        for history in ([(1.0, 0.1, 3), (2.0, 0.1, 4)],
                        [(1.0, 0.1, 3), (1.0, 0.2, 4)]):
            with self.subTest(history=history), self.assertRaises(RuntimeError):
                read_rdp_steps(SimpleNamespace(history=history), 0.1, 1.0)

    def test_invalid_history_rejected(self):
        for entry in ((0.0, 0.1, 3), (1.0, 1.1, 3),
                      (1.0, 0.1, 0), (1.0, 0.1, 1.5),
                      (float("nan"), 0.1, 3)):
            with self.subTest(entry=entry), self.assertRaises(RuntimeError):
                read_rdp_steps(SimpleNamespace(history=[entry]), 0.1, 1.0)


if __name__ == "__main__":
    unittest.main()
