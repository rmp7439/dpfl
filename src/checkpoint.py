"""Round checkpoint persistence and non-private weight initialization."""
import os
import json
import numpy as np
import flwr as fl


def save_round_checkpoint(out_dir, server_round, parameters, results):
    """Save model weights and accounting metadata in the run directory."""
    ndarrays = fl.common.parameters_to_ndarrays(parameters)
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    np.savez(os.path.join(ckpt_dir, f"round_{server_round}.npz"), *ndarrays)
    
    client_stats = []
    for _, fit_res in results:
        client_stats.append({
            "client_id": fit_res.metrics.get("client_id", ""),
            "sample_rate": fit_res.metrics.get("sample_rate", 0),
            "dp_steps": fit_res.metrics.get("dp_steps", 0),
            "sigma": fit_res.metrics.get("sigma", 0),
            "C": fit_res.metrics.get("C", 0)
        })
    with open(os.path.join(ckpt_dir, f"round_{server_round}_stats.json"), "w") as f:
        json.dump(client_stats, f)
    # Accounting records belong exclusively to this run's checkpoint directory.

def load_checkpoint_weights(path):
    """Load a specific checkpoint or the latest numbered checkpoint in a directory.

    This restores weights only, not privacy accounting or round state.
    """
    if os.path.isdir(path):
        files = [f for f in os.listdir(path) if f.startswith("round_") and f.endswith(".npz")]
        if not files:
            raise FileNotFoundError(f"No round_*.npz checkpoints found in {path}")
        files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
        path = os.path.join(path, files[-1])
    print(f"Resuming from checkpoint: {path}")
    with np.load(path, allow_pickle=False) as data:
        return [data[f] for f in data.files]
