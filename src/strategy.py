"""Federated aggregation, participation validation and round checkpointing."""
import os
import json
from typing import Dict, List, Tuple
import numpy as np
import flwr as fl


def get_on_fit_config_fn(run_config: Dict):
    def fit_config(server_round: int) -> Dict[str, fl.common.Scalar]:
        cfg: Dict[str, fl.common.Scalar] = {
            "server_round": int(server_round),
            "seed": int(run_config.get("seed", 42)),
            "local_epochs": int(run_config.get("local_epochs", 1)),
            "batch_size": int(run_config.get("batch_size", 32)),
        }
        return cfg
    return fit_config

def fit_metrics_aggregation_fn(results: List[Tuple[int, Dict[str, fl.common.Scalar]]]) -> Dict[str, fl.common.Scalar]:
    if not results or not results[0][1].get("client_id"):
        return {}
    results = sorted(results, key=lambda r: int(r[1].get("client_id", 0)))
    client_stats = []
    round_timings = []
    for _, m in results:
        client_stats.append({
            "client_id": m["client_id"],
            "sample_rate": m.get("sample_rate", 0),
            "dp_steps": m.get("dp_steps", 0),
            "sigma": m.get("sigma", 0),
            "C": m.get("C", 0)
        })
        round_timings.append({
            "client_id": m["client_id"],
            "setup_time": m.get("setup_time", 0),
            "dp_setup_time": m.get("dp_setup_time", 0),
            "train_time": m.get("train_time", 0),
            "fit_total_time": m.get("fit_total_time", 0)
        })
    os.makedirs("results/profiling", exist_ok=True)
    with open("results/profiling/timings.jsonl", "a") as f:
        f.write(json.dumps({"type": "fit_metrics", "timings": round_timings}) + "\n")
        
    if any(m.get("dp_steps", 0) > 0 for _, m in results):
        return {"client_stats": json.dumps(client_stats)}

    total_examples = sum([num_examples for num_examples, _ in results])
    weighted_loss = sum([num_examples * m.get("train_loss", 0.0) for num_examples, m in results])
    avg_train_loss = weighted_loss / total_examples if total_examples > 0 else 0.0
    
    return {"client_stats": json.dumps(client_stats), "train_loss": avg_train_loss}

class CheckpointingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, run_config=None, *args, **kwargs):
        if "on_fit_config_fn" not in kwargs or kwargs["on_fit_config_fn"] is None:
            kwargs["on_fit_config_fn"] = get_on_fit_config_fn(run_config or {})
        super().__init__(*args, **kwargs)
        self.run_config = run_config or {}
        self.participation_history = []
        self.last_aggregated_parameters = None
        
    def aggregate_fit(self, server_round: int, results, failures):
        expected_clients = self.run_config.get("num_clients", 5)
        
        if failures:
            raise RuntimeError(f"Round {server_round} failed: {len(failures)} client(s) failed. Exiting to maintain exact client participation.")
            
        if len(results) != expected_clients:
            raise RuntimeError(f"Round {server_round} failed: expected {expected_clients} clients, but got {len(results)}.")
            
        # Stabilize aggregation order: sort results deterministically by numeric client ID
        def get_numeric_cid(res_tuple):
            _, fit_res = res_tuple
            if "client_id" not in fit_res.metrics:
                raise ValueError("fit_res.metrics missing required 'client_id' field")
            cid_val = fit_res.metrics["client_id"]
            try:
                return int(cid_val)
            except (ValueError, TypeError):
                raise ValueError(f"Invalid numeric client_id in metrics: {cid_val}")

        results = sorted(results, key=get_numeric_cid)

        expected_cids = [str(i) for i in range(expected_clients)]
        received_cids = [str(fit_res.metrics["client_id"]) for _, fit_res in results if "client_id" in fit_res.metrics]
                
        self.participation_history.append({
            "round": server_round,
            "expected_clients": expected_cids,
            "actual_clients": received_cids,
            "num_success": len(results),
            "num_failures": len(failures) if failures else 0
        })
                
        if set(received_cids) != set(expected_cids):
            raise RuntimeError(f"Round {server_round} failed: expected client IDs {set(expected_cids)}, got {set(received_cids)}")

        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            self.last_aggregated_parameters = aggregated_parameters
            ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
            out_dir = self.run_config.get("out_dir", "results/checkpoints")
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
                
        return aggregated_parameters, aggregated_metrics


