"""Regression tests for run-local artifacts."""
import json
import tempfile
import unittest
from pathlib import Path
from src.artifacts import reserve_run_directory, append_profile


class TestArtifactIsolation(unittest.TestCase):
    def test_new_directory_reserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run"
            self.assertEqual(Path(reserve_run_directory(path)), path)
            self.assertTrue((path / ".run_reserved").is_file())
            with self.assertRaises(FileExistsError):
                reserve_run_directory(path)

    def test_existing_artifact_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            summary = path / "summary.json"
            summary.write_text("original")
            with self.assertRaises(FileExistsError):
                reserve_run_directory(path)
            self.assertEqual(summary.read_text(), "original")

    def test_empty_directory_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(Path(reserve_run_directory(tmp)), Path(tmp))

    def test_profiling_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            append_profile(a, {"type": "a"})
            append_profile(b, {"type": "b"})
            append_profile(a, {"type": "a2"})
            read = lambda p: [json.loads(line) for line in (p / "profiling/timings.jsonl").read_text().splitlines()]
            self.assertEqual(read(a), [{"type": "a"}, {"type": "a2"}])
            self.assertEqual(read(b), [{"type": "b"}])

    def test_profiling_disabled(self):
        from unittest.mock import patch
        with patch("src.artifacts.Path") as path:
            append_profile(None, {"type": "ignored"})
            path.assert_not_called()


if __name__ == "__main__":
    unittest.main()
