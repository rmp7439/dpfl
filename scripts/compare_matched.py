"""Compare two completed Stage 8 research runs."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.matched import compare_matched_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    def load(path):
        return json.loads((path / "summary.json" if path.is_dir() else path).read_text(encoding="utf-8"))
    result = compare_matched_runs(load(args.control), load(args.private))
    print("PASS: matched baseline configuration, partition, initialization and run evidence.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
