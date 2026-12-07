"""Regression tests for explicit secure randomness selection."""
import unittest
from unittest.mock import patch
from scripts.run_federated import create_privacy_engine


class TestSecureRandomness(unittest.TestCase):
    @patch("opacus.PrivacyEngine")
    def test_research_mode(self, engine):
        self.assertIs(create_privacy_engine(), engine.return_value)
        engine.assert_called_once_with(accountant="rdp", secure_mode=False)

    @patch("opacus.PrivacyEngine")
    def test_secure_mode(self, engine):
        self.assertIs(create_privacy_engine(True), engine.return_value)
        engine.assert_called_once_with(accountant="rdp", secure_mode=True)

    @patch("opacus.PrivacyEngine", side_effect=ImportError("torchcsprng unavailable"))
    def test_secure_mode_never_falls_back(self, engine):
        with self.assertRaises(ImportError):
            create_privacy_engine(True)
        engine.assert_called_once_with(accountant="rdp", secure_mode=True)


if __name__ == "__main__":
    unittest.main()
