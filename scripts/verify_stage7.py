"""Verify fresh deterministic DP runs using summaries and checkpoint arrays."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np


def load_run(path):
    path = Path(path)
    summary = json.loads((path / "summary.json").read_text())
    if summary.get("run_status") != "Success" or summary.get("secure_rng") is not False:
        raise ValueError(f"Expected a successful deterministic DP run: {path}")
    rounds = summary["number_of_communication_rounds"]
    steps = [c["cumulative_steps"] for c in summary["client_details"].values()]
    if summary["max_client_dp_steps"] != max(steps) or summary["sum_client_dp_steps"] != sum(steps):
        raise ValueError(f"Incorrect step metadata: {path}")
    if summary["training_metrics_released"] or summary["per_round_train_loss"]:
        raise ValueError(f"Unexpected private training metrics: {path}")
    arrays = []
    for r in range(1, rounds + 1):
        with np.load(path / "checkpoints" / f"round_{r}.npz", allow_pickle=False) as data:
            arrays.append([data[key] for key in data.files])
    h = hashlib.sha256()
    for arr in arrays[-1]:
        h.update(np.ascontiguousarray(arr).tobytes())
    if h.hexdigest() != summary["final_model_hash"]:
        raise ValueError(f"Final checkpoint hash mismatch: {path}")
    return summary, arrays


def equal_arrays(a, b):
    return len(a) == len(b) and all(
        len(x) == len(y) and all(p.dtype == q.dtype and p.shape == q.shape and
        p.tobytes() == q.tobytes() for p, q in zip(x, y))
        for x, y in zip(a, b)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("run_c")
    args = parser.parse_args()
    a, aw = load_run(args.run_a)
    b, bw = load_run(args.run_b)
    c, cw = load_run(args.run_c)
    if a["seed"] != b["seed"] or a["seed"] == c["seed"]:
        raise ValueError("A and B must share a seed; C must use a different seed.")
    config = ("dataset_mode", "num_train_samples", "number_of_test_samples",
              "num_clients", "alpha", "sigma", "C", "delta", "batch_size",
              "local_epochs", "optimizer", "momentum", "learning_rate",
              "number_of_communication_rounds", "model", "device")
    for key in config:
        if not a[key] == b[key] == c[key]:
            raise ValueError(f"Configuration mismatch: {key}")
    for key in ("initial_model_hash", "final_model_hash", "epsilon", "best_alpha",
                "client_details", "per_round_test_accuracy", "per_round_participation",
                "max_client_dp_steps", "sum_client_dp_steps"):
        if a[key] != b[key]:
            raise ValueError(f"Same-seed summary mismatch: {key}")
    if not equal_arrays(aw, bw):
        raise ValueError("Same-seed checkpoint bytes differ.")
    if a["initial_model_hash"] == c["initial_model_hash"] or a["final_model_hash"] == c["final_model_hash"]:
        raise ValueError("Different-seed model hash did not diverge.")
    print("PASS: same-seed summaries and every round's checkpoint arrays match.")
    print("PASS: different-seed initial and final model hashes diverge.")
    print("PASS: final checkpoint hashes and DP step metadata validated for all runs.")


if __name__ == "__main__":
    main()
