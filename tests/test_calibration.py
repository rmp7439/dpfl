import unittest
from src.calibration import planned_client_schedules, estimate_max_epsilon, calibrate_noise


class TestCalibration(unittest.TestCase):
    def test_loader_schedule(self):
        self.assertEqual(planned_client_schedules({0: 33, 1: 64, 2: 10}, 32, 3, 2),
                         {"0": (0.5, 12), "1": (0.5, 12), "2": (1.0, 6)})

    def test_invalid_schedule(self):
        for sizes in ({}, {0: 0}, {0: -1}):
            with self.assertRaises(ValueError):
                planned_client_schedules(sizes, 32, 2, 1)

    def test_noise_monotonicity(self):
        schedules = planned_client_schedules({0: 100, 1: 200}, 32, 2, 1)
        self.assertGreater(estimate_max_epsilon(schedules, 1), estimate_max_epsilon(schedules, 2))

    def test_calibrated_budget(self):
        schedules = planned_client_schedules({0: 100, 1: 200}, 32, 2, 1)
        sigma, epsilon = calibrate_noise(schedules, 4.0)
        self.assertLessEqual(epsilon, 4.0)
        self.assertGreater(epsilon, 3.95)
        self.assertAlmostEqual(epsilon, estimate_max_epsilon(schedules, sigma))

    def test_invalid_target(self):
        for target in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                calibrate_noise({"0": (0.1, 20)}, target)
