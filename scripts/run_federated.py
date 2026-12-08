
import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path: sys.path.insert(0, project_root)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import flwr as fl
from flwr.common import Context
from typing import Dict, List, Tuple, Optional, Union
import argparse
import numpy as np
import json
import os
import csv
import matplotlib.pyplot as plt
import datetime
import time
import math
from typing import Dict, List, Tuple

from src.config import SUBSET_CONFIG, FULL_CONFIG, get_client_resources
from src.model import SimpleCNN
from scripts.train_baseline import get_data, train, test
from src.data import dirichlet_split
from src.controlled_partition import controlled_split
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
import logging
import warnings

from src.privacy import validate_privacy_history, create_privacy_engine, read_rdp_steps
from src.optimizers import build_local_optimizer
from src.client import FlowerClient
from src.artifacts import reserve_run_directory
from src.experiment_identity import experiment_identity, partition_diagnostics
from src.calibration import RDP_ORDERS, planned_client_schedules, calibrate_noise, estimate_max_epsilon
from functools import partial
from src.evaluation import get_evaluate_fn
from src.checkpoint import load_checkpoint_weights
from src.strategy import CheckpointingFedAvg, fit_metrics_aggregation_fn, get_on_fit_config_fn
from src.reproducibility import derive_seed, get_model_hash


class KnownFlowerWarningFilter(logging.Filter):
    def filter(self, record):
        return not (
            record.levelno == logging.WARNING
            and "DEPRECATED FEATURE" in record.getMessage()
            and "start_simulation()" in record.getMessage()
        )


def configure_console_logging(verbose=False):
    """Reduce known noise, retaining unexpected warnings and errors."""
    logger = logging.getLogger("flwr")
    logger.propagate = False
    if not verbose:
        logger.addFilter(KnownFlowerWarningFilter())
    else:
        for item in list(logger.filters):
            if isinstance(item, KnownFlowerWarningFilter):
                logger.removeFilter(item)


# Global data placeholders for simulation
GLOBAL_TRAINSET = None
GLOBAL_TESTSET = None
CLIENT_INDICES = None
USE_DP = False

def client_fn_factory(run_config):
    def client_fn(context: Context) -> fl.client.Client:
        """Create a Flower client representing a single organization."""
        import time
        start_setup = time.time()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Get the client's subset of data
        try:
            client_id = int(context.node_config["partition-id"])
        except (KeyError, AttributeError, TypeError):
            client_id = int(context.node_id)
            
        cid = str(client_id)
        base_seed = int(run_config.get("seed", 42))
        init_seed = derive_seed(base_seed, client_id, 0)
        torch.manual_seed(init_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(init_seed)
        net = SimpleCNN().to(device)
        
        indices = CLIENT_INDICES[client_id]
        client_dataset = torch.utils.data.Subset(GLOBAL_TRAINSET, indices)
        
        test_loader = DataLoader(GLOBAL_TESTSET, batch_size=run_config.get("batch_size", 32), shuffle=False)
        
        setup_time = time.time() - start_setup
        client = FlowerClient(cid, net, client_dataset, test_loader, device, use_dp=USE_DP, run_config=run_config)
        client.setup_time = setup_time
        return client.to_client()
    return client_fn


def load_baseline_result(mode, seed):
    baseline_path = os.path.join("results", "stage2", f"baseline_{mode}_seed{seed}.json")
    if os.path.exists(baseline_path):
        with open(baseline_path, "r") as f:
            return json.load(f)
    return None

def main():
    global GLOBAL_TRAINSET, GLOBAL_TESTSET, CLIENT_INDICES, USE_DP
    
    parser = argparse.ArgumentParser(description="Run Flower Federation")
    parser.add_argument("--full", action="store_true", help="Run on full CIFAR-10 instead of subset")
    parser.add_argument("--enable-dp", action="store_true", help="Enable Opacus DP-SGD (Stage 4/5)")
    privacy_group = parser.add_mutually_exclusive_group()
    privacy_group.add_argument("--sigma", type=float, help="Fixed noise multiplier for DP-SGD")
    privacy_group.add_argument("--target-epsilon", type=float, help="Calibrate shared noise to a conditional final RDP accountant estimate")
    parser.add_argument("--C", type=float, help="Max grad norm (C) for DP-SGD")
    parser.add_argument("--alpha", type=float, help="Dirichlet alpha for non-IID split (default: 0.1)")
    parser.add_argument("--partition-mode", choices=("dirichlet", "balanced_dirichlet", "quantity_skew"), default="dirichlet")
    parser.add_argument("--quantity-ratio", type=float, default=1.0, help="Nominal largest/smallest capacity weight for quantity_skew")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--rounds", type=int, help="Number of communication rounds (overrides config)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for results")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .npz or directory to resume from")
    parser.add_argument("--secure-rng", action="store_true", help="Require Opacus secure randomness (requires torchcsprng)")
    parser.add_argument("--momentum", type=float, default=None, help="Shared SGD momentum for both private and non-private runs")
    parser.add_argument("--verbose", action="store_true", help="Show known dependency warnings")
    args = parser.parse_args()
    configure_console_logging(args.verbose)
    if not math.isfinite(args.quantity_ratio) or args.quantity_ratio < 1 or (args.partition_mode != 'quantity_skew' and args.quantity_ratio != 1):
        parser.error('--quantity-ratio must be finite, >= 1, and only varied for quantity_skew')
    if args.partition_mode == 'quantity_skew' and args.alpha is not None:
        parser.error('--alpha is not applicable to quantity_skew')
    if args.secure_rng and args.partition_mode != 'dirichlet':
        parser.error('Controlled partitioning is research-only')
    if args.target_epsilon is not None and (not args.enable_dp or not math.isfinite(args.target_epsilon) or args.target_epsilon <= 0):
        parser.error("--target-epsilon requires --enable-dp and a finite positive value")
    if args.target_epsilon is not None and args.secure_rng:
        parser.error("Target calibration is research-only: client sizes are not established public metadata.")
    if args.sigma is not None and (not args.enable_dp or not math.isfinite(args.sigma) or args.sigma <= 0):
        parser.error("--sigma requires --enable-dp and a finite positive value")
    if args.C is not None and (not args.enable_dp or not math.isfinite(args.C) or args.C <= 0):
        parser.error("--C requires --enable-dp and a finite positive value")
    if args.momentum is not None and (not math.isfinite(args.momentum) or not 0 <= args.momentum < 1):
        parser.error("--momentum must be in [0, 1)")
    if args.secure_rng and not args.enable_dp:
        parser.error("--secure-rng requires --enable-dp")

    if args.enable_dp and args.resume is not None:
        parser.error("Private checkpoint resume is disabled until cumulative privacy accounting and round state can be restored safely.")

    if args.secure_rng:
        try:
            create_privacy_engine(True)
        except (ImportError, RuntimeError, OSError) as exc:
            parser.error(f"Secure RNG unavailable; refusing to fall back: {exc}")

    USE_DP = args.enable_dp
    
    from copy import deepcopy
    run_config = deepcopy(FULL_CONFIG if args.full else SUBSET_CONFIG)
    try:
        run_config["out_dir"] = reserve_run_directory(args.output_dir, use_dp=args.enable_dp, seed=args.seed)
    except FileExistsError as exc:
        parser.error(str(exc))
    run_config["profile_dir"] = None if args.secure_rng else run_config["out_dir"]
    print(f"Experiment directory: {run_config['out_dir']}")
    run_config["seed"] = args.seed
    run_config["secure_rng"] = args.secure_rng
    run_config["verbose"] = args.verbose
    if args.enable_dp and not args.secure_rng:
        print("NOTICE: deterministic research mode; epsilon is an accountant estimate only.")
    if args.momentum is not None:
        run_config["fed_momentum"] = args.momentum
        
    if args.sigma is not None:
        run_config["noise_multiplier"] = args.sigma
    if args.C is not None:
        run_config["max_grad_norm"] = args.C
    if args.rounds is not None:
        if args.rounds <= 0:
            raise ValueError("--rounds must be a positive integer")
        run_config["num_rounds"] = args.rounds
        
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
        
    num_samples = run_config.get("num_samples", 1000)
    num_clients = run_config.get("num_clients", 3)
    
    if args.alpha is not None:
        if args.alpha <= 0:
            raise ValueError("alpha must be > 0")
        run_config["alpha"] = args.alpha
        
    alpha = run_config.get("alpha", 0.1)
    
    mode = "full" if args.full else "subset"
    
    if args.full:
        print(f"Running Federation on FULL CIFAR-10, clients: {num_clients}, alpha: {alpha}")
        GLOBAL_TRAINSET, GLOBAL_TESTSET = get_data(subset_size=None)
    else:
        print(f"Running Federation on subset ({num_samples} samples), clients: {num_clients}, alpha: {alpha}")
        GLOBAL_TRAINSET, GLOBAL_TESTSET = get_data(subset_size=num_samples)
        
    num_rounds = run_config.get("num_rounds", 2)
        
    if args.partition_mode == 'dirichlet':
        CLIENT_INDICES, partition_labels = dirichlet_split(GLOBAL_TRAINSET, num_clients, alpha)
    else:
        CLIENT_INDICES, partition_labels = controlled_split(
            GLOBAL_TRAINSET, num_clients, mode=args.partition_mode, alpha=alpha,
            quantity_ratio=args.quantity_ratio, seed=args.seed,
        )
    research_metadata = {} if args.secure_rng else {
        **experiment_identity(GLOBAL_TRAINSET, GLOBAL_TESTSET, CLIENT_INDICES),
        "partition_diagnostics": partition_diagnostics(CLIENT_INDICES, partition_labels),
    }
    planned_schedules = None
    planned_epsilon = None
    if USE_DP:
        planned_schedules = planned_client_schedules(
            {k: len(v) for k, v in CLIENT_INDICES.items()},
            run_config["batch_size"], num_rounds, run_config["local_epochs"],
        )
        if args.target_epsilon is not None:
            sigma, planned_epsilon = calibrate_noise(planned_schedules, args.target_epsilon)
            run_config["noise_multiplier"] = sigma
            print(f"Calibrated shared sigma={sigma:.6f}; planned accountant estimate={planned_epsilon:.6f}")
        else:
            planned_epsilon = estimate_max_epsilon(planned_schedules, run_config["noise_multiplier"])
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected Device: {device}")
    
    # Construct initial parameters: seeded initial global model for fresh runs,
    # or restored parameters from checkpoint when resuming.
    initial_parameters = None
    initial_model_hash = None
    if getattr(args, "resume", None):
        initial_ndarrays = load_checkpoint_weights(args.resume)
        initial_parameters = fl.common.ndarrays_to_parameters(initial_ndarrays)
        initial_model_hash = get_model_hash(initial_ndarrays)
    else:
        # Fresh run: construct initial SimpleCNN seeded by args.seed
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        init_net = SimpleCNN()
        initial_ndarrays = [val.cpu().numpy() for _, val in init_net.state_dict().items()]
        initial_parameters = fl.common.ndarrays_to_parameters(initial_ndarrays)
        initial_model_hash = get_model_hash(initial_ndarrays)

    strategy = CheckpointingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        accept_failures=False,
        fit_metrics_aggregation_fn=partial(fit_metrics_aggregation_fn, out_dir=run_config["profile_dir"]),
        evaluate_fn=get_evaluate_fn(GLOBAL_TESTSET, device, run_config),
        on_fit_config_fn=get_on_fit_config_fn(run_config),
        initial_parameters=initial_parameters,
        run_config=run_config,
    )
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    import opacus
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Opacus Version: {opacus.__version__}")
    print(f"Flower Version: {fl.__version__}")
    
    start_time = time.time()
    
    try:
        import ray._private.utils
        ray._private.utils.set_kill_child_on_death_win32 = lambda *args, **kwargs: None
    except Exception:
        pass
        
    gpu_available = torch.cuda.is_available()
    client_resources = get_client_resources(num_clients, USE_DP, gpu_available)
    print(f"\n--- Resource Configuration ---")
    print(f"Execution Device: {device}")
    print(f"Number of Virtual Clients: {num_clients}")
    print(f"Detected Physical GPUs: {torch.cuda.device_count() if gpu_available else 0}")
    print(f"Client Resource Allocation: {client_resources}\n")
        
    history = fl.simulation.start_simulation(
        client_fn=client_fn_factory(run_config),
        num_clients=num_clients,
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources=client_resources,
    )
    
    end_time = time.time()
    runtime = end_time - start_time
    
    final_acc = 0.0
    acc_history = []
    
    if history.metrics_centralized and "accuracy" in history.metrics_centralized:
        acc_history = [acc for r, acc in history.metrics_centralized["accuracy"] if r > 0]
        final_acc = acc_history[-1] if acc_history else 0.0
    elif history.metrics_distributed and "accuracy" in history.metrics_distributed:
        acc_history = [acc for r, acc in history.metrics_distributed["accuracy"] if r > 0]
        final_acc = acc_history[-1] if acc_history else 0.0
        
    train_loss_history = []
    if not USE_DP and history.metrics_distributed_fit and "train_loss" in history.metrics_distributed_fit:
        train_loss_history = [loss for r, loss in history.metrics_distributed_fit["train_loss"] if r > 0]
        
    final_model_hash = None
    if hasattr(strategy, "last_aggregated_parameters") and strategy.last_aggregated_parameters is not None:
        final_ndarrays = fl.common.parameters_to_ndarrays(strategy.last_aggregated_parameters)
        final_model_hash = get_model_hash(final_ndarrays)

    if not USE_DP:
        # Persistence for Stage 3
        out_dir = run_config["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        prefix = f"federation_{mode}"
        
        result_data = {
            **research_metadata,
            "dp_enabled": False,
            "model": "SimpleCNN",
            "seed": args.seed,
            "dataset_mode": mode,
            "num_train_samples": len(GLOBAL_TRAINSET),
            "number_of_test_samples": len(GLOBAL_TESTSET),
            "num_clients": num_clients,
            "alpha": alpha if args.partition_mode != "quantity_skew" else None,
            "partition_mode": args.partition_mode,
            "quantity_ratio": args.quantity_ratio,
            "batch_size": run_config.get("batch_size", 32),
            "local_epochs": run_config.get("local_epochs", 1),
            "optimizer": run_config.get("fed_optimizer", "SGD"),
            "momentum": run_config.get("fed_momentum", 0.0) if run_config.get("fed_optimizer", "SGD") == "SGD" else None,
            "learning_rate": run_config.get("fed_lr", 0.01),
            "number_of_communication_rounds": num_rounds,
            "samples_per_client": {k: len(v) for k, v in CLIENT_INDICES.items()},
            "per_round_test_accuracy": acc_history,
            "per_round_train_loss": train_loss_history,
            "final_test_accuracy": final_acc,
            "best_test_accuracy": max(acc_history) if acc_history else 0.0,
            "initial_model_hash": initial_model_hash,
            "final_model_hash": final_model_hash,
            "secure_rng": False,
            "execution_status": "Success",
            "runtime_seconds": runtime,
            "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
            "per_round_participation": strategy.participation_history,
            "timestamp": datetime.datetime.now().isoformat()
        }
        
        with open(os.path.join(out_dir, f"{prefix}_seed{args.seed}.json"), "w") as f:
            json.dump(result_data, f, indent=4)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(result_data, f, indent=4)
            
        with open(os.path.join(out_dir, f"{prefix}_seed{args.seed}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["round", "train_loss", "test_acc"])
            for i, acc in enumerate(acc_history):
                t_loss = train_loss_history[i] if i < len(train_loss_history) else 0.0
                writer.writerow([i+1, t_loss, acc])
                
        with open(os.path.join(out_dir, "rounds.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["round", "train_loss", "test_acc"])
            for i, acc in enumerate(acc_history):
                t_loss = train_loss_history[i] if i < len(train_loss_history) else 0.0
                writer.writerow([i+1, t_loss, acc])
                

        
        print("\n--- STAGE 3 FINAL RESULTS ---")
        print(f"Final Aggregated Accuracy: {final_acc:.2f}%")
        print(f"Results saved to {out_dir}")
        
    else:
        # Calculate RDP for Stage 4/5 based on actual client accounting
        alphas = RDP_ORDERS
        
        client_rdp_state = {str(i): np.zeros(len(alphas)) for i in range(num_clients)}
        client_cumulative_steps = {str(i): 0 for i in range(num_clients)}
        
        round_stats = []
        fit_metrics = history.metrics_distributed_fit.get("client_stats", [])
        
        validated_records = validate_privacy_history(acc_history, fit_metrics, num_rounds, num_clients)

        for r_idx, acc in enumerate(acc_history):
            round_num = r_idx + 1
            client_stats = validated_records[round_num]
            round_epsilons = {}
            
            for c_stat in client_stats:
                cid = str(c_stat["client_id"])
                q = float(c_stat["sample_rate"])
                steps = int(c_stat["dp_steps"])
                sigma = float(c_stat["sigma"])
                expected_q, expected_steps = planned_schedules[cid]
                if not math.isclose(q, expected_q, rel_tol=1e-9) or steps != expected_steps // num_rounds or not math.isclose(sigma, run_config["noise_multiplier"], rel_tol=1e-9):
                    raise RuntimeError(f"Client {cid}: actual DP schedule differs from planned schedule.")
                
                rdp_increment = compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=alphas)
                client_rdp_state[cid] += rdp_increment
                client_cumulative_steps[cid] += steps
                
            round_epsilons = {}
            for cid in range(num_clients):
                cid_str = str(cid)
                eps, best_alpha = get_privacy_spent(orders=alphas, rdp=client_rdp_state[cid_str], delta=1e-5)
                # find the sample rate and round steps for this client if it reported this round
                q = 0.0
                round_steps = 0
                for c_stat in client_stats:
                    if str(c_stat["client_id"]) == cid_str:
                        q = float(c_stat["sample_rate"])
                        round_steps = int(c_stat["dp_steps"])
                        break
                        
                round_epsilons[cid_str] = {
                    "epsilon": eps, 
                    "best_alpha": best_alpha, 
                    "cumulative_steps": client_cumulative_steps[cid_str], 
                    "sample_rate": q, 
                    "round_steps": round_steps
                }
                
            worst_client = max(round_epsilons.keys(), key=lambda k: round_epsilons[k]["epsilon"])
            worst_eps = round_epsilons[worst_client]["epsilon"]
            worst_alpha = round_epsilons[worst_client]["best_alpha"]
            
            if len(round_stats) > 0 and worst_eps < round_stats[-1]["global_epsilon"]:
                raise RuntimeError(f"Epsilon decreased from {round_stats[-1]['global_epsilon']} to {worst_eps}, accounting error.")
            
            round_stats.append({
                "round": round_num,
                "global_epsilon": worst_eps,
                "best_alpha": worst_alpha,
                "test_acc": acc,
                "train_loss": None,
                "worst_client": worst_client,
                "client_details": round_epsilons
            })
            
        final_epsilon = round_stats[-1]["global_epsilon"] if round_stats else 0
        final_best_alpha = round_stats[-1]["best_alpha"] if round_stats else 0
        if not math.isclose(final_epsilon, planned_epsilon, rel_tol=1e-8, abs_tol=1e-10):
            raise RuntimeError("Final accountant estimate does not match planned schedule.")
        if args.target_epsilon is not None and final_epsilon > args.target_epsilon + 1e-10:
            raise RuntimeError("Final accountant estimate exceeds target epsilon.")
        total_steps = max(client_cumulative_steps.values()) if client_cumulative_steps else 0
        max_sample_rate = max([round_stats[-1]["client_details"][cid]["sample_rate"] for cid in client_cumulative_steps if cid in round_stats[-1]["client_details"]]) if round_stats else 0
        out_dir = run_config["out_dir"]
        os.makedirs(out_dir, exist_ok=True)
        prefix = f"dp_{mode}"
        
        result_data = {
            **research_metadata,
            "dataset_mode": mode,
            "num_train_samples": len(GLOBAL_TRAINSET),
            "number_of_test_samples": len(GLOBAL_TESTSET),
            "num_clients": num_clients,
            "alpha": alpha if args.partition_mode != "quantity_skew" else None,
            "partition_mode": args.partition_mode,
            "quantity_ratio": args.quantity_ratio,
            "sigma": run_config.get("noise_multiplier", 1.0),
            "C": run_config.get("max_grad_norm", 1.0),
            "delta": 1e-5,
            "sample_rate": max_sample_rate,
            "total_dp_steps": total_steps,  # Legacy compatibility: maximum per client
            "max_client_dp_steps": total_steps,
            "sum_client_dp_steps": sum(client_cumulative_steps.values()),
            "batch_size": run_config.get("batch_size", 32),
            "local_epochs": run_config.get("local_epochs", 1),
            "optimizer": run_config.get("fed_optimizer", "SGD"),
            "momentum": run_config.get("fed_momentum", 0.0) if run_config.get("fed_optimizer", "SGD") == "SGD" else None,
            "learning_rate": run_config.get("dp_lr", 0.01),
            "model": "SimpleCNN",
            "device": str(device),
            "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "number_of_communication_rounds": num_rounds,
            "seed": args.seed,
            "per_round_test_accuracy": acc_history,
            "per_round_train_loss": train_loss_history,
            "final_test_accuracy": final_acc,
            "best_test_accuracy": max(acc_history) if acc_history else 0.0,
            "training_metrics_released": False,
            "epsilon": final_epsilon,
            "dp_enabled": True,
            "target_epsilon": args.target_epsilon,
            "planned_epsilon": planned_epsilon,
            "calibration_mode": "target_epsilon" if args.target_epsilon is not None else "fixed_sigma",
            "best_alpha": final_best_alpha,
            "initial_model_hash": initial_model_hash,
            "final_model_hash": final_model_hash,
            "secure_rng": args.secure_rng,
            "privacy_bound_status": "accountant_estimate_only",
            "client_details": round_stats[-1]["client_details"] if round_stats else {},
            "per_round_participation": strategy.participation_history,
            "runtime_seconds": runtime,
            "run_status": "Success",
            "timestamp": datetime.datetime.now().isoformat()
        }
        
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(result_data, f, indent=4)
            
        with open(os.path.join(out_dir, "rounds.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["round", "max_dp_steps", "global_epsilon", "best_alpha", "train_loss", "test_acc"])
            for stat in round_stats:
                max_steps = max([d["round_steps"] for d in stat["client_details"].values()]) if "client_details" in stat else 0
                writer.writerow([stat["round"], max_steps, stat["global_epsilon"], stat["best_alpha"], stat["train_loss"], stat["test_acc"]])
                

                
        print("\n--- DP-SGD FINAL RESULTS ---")
        print(f"sigma={run_config.get('noise_multiplier', 1.0)}, C={run_config.get('max_grad_norm', 1.0)}")
        print(f"Accountant estimate: epsilon={final_epsilon:.4f} (delta=1e-5, alpha={final_best_alpha})")
        print(f"Final Aggregated Accuracy: {final_acc:.2f}%")
        print(f"Runtime: {runtime:.2f} seconds")
        print(f"Results saved to {out_dir}")

if __name__ == "__main__":
    main()