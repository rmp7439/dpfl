
import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path: sys.path.insert(0, project_root)
import torch
import torch.nn as nn
import torch.optim as optim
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
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
import hashlib
import logging
import warnings

def validate_privacy_history(acc_history, fit_metrics, num_rounds, num_clients):
    """Validate complete accounting records before calculating any privacy bound."""
    if len(acc_history) != num_rounds or len(fit_metrics) != num_rounds:
        raise RuntimeError("Incomplete round history; refusing to report a privacy bound.")
    expected_rounds = set(range(1, num_rounds + 1))
    if {r for r, _ in fit_metrics} != expected_rounds:
        raise RuntimeError("Missing or duplicate privacy accounting rounds.")
    expected_ids = {str(i) for i in range(num_clients)}
    records = {}
    for round_num, payload in fit_metrics:
        if not payload:
            raise RuntimeError(f"Missing privacy accounting statistics for round {round_num}.")
        try:
            stats = json.loads(payload)
            if not isinstance(stats, list):
                raise ValueError("Expected list of client records")
            ids = [str(stat["client_id"]) for stat in stats]
            if len(ids) != num_clients or set(ids) != expected_ids:
                raise ValueError("Missing, duplicate or unexpected client")
            for stat in stats:
                q = float(stat["sample_rate"])
                sigma = float(stat["sigma"])
                steps = stat["dp_steps"]
                if not math.isfinite(q) or not 0 < q <= 1:
                    raise ValueError("Invalid sampling rate")
                if not math.isfinite(sigma) or sigma <= 0:
                    raise ValueError("Invalid noise multiplier")
                if type(steps) is not int or steps <= 0:
                    raise ValueError("Invalid DP step count")
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise RuntimeError(f"Invalid privacy accounting records in round {round_num}.") from exc
        records[round_num] = stats
    return records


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


def create_privacy_engine(secure_mode=False, *, verbose=False):
    """Never silently downgrade a requested secure execution."""
    from opacus import PrivacyEngine
    if secure_mode or verbose:
        return PrivacyEngine(accountant="rdp", secure_mode=secure_mode)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Secure RNG turned off\..*", category=UserWarning, module=r"opacus\.privacy_engine")
        return PrivacyEngine(accountant="rdp", secure_mode=False)


def read_rdp_steps(accountant, expected_sample_rate, expected_sigma):
    """Read actual optimizer steps from RDP history; reject unsupported schedules."""
    history = accountant.history
    if not history:
        raise RuntimeError("No DP optimizer steps recorded by the accountant.")
    total_steps = 0
    for sigma, q, steps in history:
        if not math.isfinite(sigma) or not math.isfinite(q) or sigma <= 0 or not 0 < q <= 1:
            raise RuntimeError("Invalid RDP accountant history.")
        if not math.isclose(q, expected_sample_rate, rel_tol=1e-9, abs_tol=0.0) or not math.isclose(sigma, expected_sigma, rel_tol=1e-9, abs_tol=0.0):
            raise RuntimeError("Variable sampling or noise schedule is not supported by the current round accounting format.")
        if type(steps) is not int or steps <= 0:
            raise RuntimeError("Invalid recorded DP step count.")
        total_steps += steps
    return total_steps


def build_local_optimizer(model, run_config, use_dp):
    """Use the same optimizer settings in private and non-private training."""
    lr = float(run_config.get("dp_lr" if use_dp else "fed_lr", 0.01))
    name = run_config.get("fed_optimizer", "SGD")
    momentum = float(run_config.get("fed_momentum", 0.0))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not math.isfinite(momentum) or not 0 <= momentum < 1:
        raise ValueError("SGD momentum must be in [0, 1).")
    if name == "SGD":
        return optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    if name == "Adam":
        return optim.Adam(model.parameters(), lr=lr)
    raise ValueError(f"Unsupported local optimizer: {name}")


def derive_seed(base_seed: int, client_id: Union[int, str], server_round: int) -> int:
    """
    Derives a stable, process-independent integer seed in [0, 2**31 - 1]
    from (base_seed, client_id, server_round) using SHA-256.
    """
    key = f"{base_seed}:{client_id}:{server_round}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], byteorder="big") & 0x7FFFFFFF

def get_model_hash(parameters_or_net: Union[nn.Module, List[np.ndarray], fl.common.Parameters]) -> str:
    """Computes a deterministic SHA-256 hash over model parameters."""
    hasher = hashlib.sha256()
    if isinstance(parameters_or_net, nn.Module):
        for name, param in sorted(parameters_or_net.state_dict().items()):
            hasher.update(name.encode("utf-8"))
            hasher.update(param.detach().cpu().numpy().tobytes())
    elif isinstance(parameters_or_net, list):
        for arr in parameters_or_net:
            hasher.update(np.ascontiguousarray(arr).tobytes())
    elif isinstance(parameters_or_net, fl.common.Parameters):
        for arr in fl.common.parameters_to_ndarrays(parameters_or_net):
            hasher.update(np.ascontiguousarray(arr).tobytes())
    return hasher.hexdigest()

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

# Global data placeholders for simulation
GLOBAL_TRAINSET = None
GLOBAL_TESTSET = None
CLIENT_INDICES = None
USE_DP = False

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, net, train_data, test_loader, device, use_dp=False, run_config=None):
        self.run_config = run_config or {}
        self.cid = cid
        self.net = net
        if isinstance(train_data, DataLoader):
            self.train_loader = train_data
            self.client_dataset = getattr(train_data, "dataset", None)
        else:
            self.client_dataset = train_data
            self.train_loader = None
        self.test_loader = test_loader
        self.device = device
        self.use_dp = use_dp
        self.setup_time = 0.0
        
    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.net.state_dict().items()]
        
    def set_parameters(self, parameters):
        params_dict = zip(self.net.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.net.load_state_dict(state_dict, strict=True)
        
    def fit(self, parameters, config):
        import time
        import random
        start_fit = time.time()
        
        # 1. Deterministic per-client, per-round seed derivation
        base_seed = int(config.get("seed", self.run_config.get("seed", 42)))
        server_round = int(config.get("server_round", 1))
        client_seed = derive_seed(base_seed, self.cid, server_round)
        
        random.seed(client_seed)
        np.random.seed(client_seed)
        torch.manual_seed(client_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(client_seed)
        gen = torch.Generator()
        gen.manual_seed(client_seed)
        
        self.set_parameters(parameters)
        local_epochs = self.run_config.get("local_epochs", 1)
        batch_size = self.run_config.get("batch_size", 32)
        
        if self.client_dataset is not None:
            train_loader = DataLoader(
                self.client_dataset,
                batch_size=batch_size,
                shuffle=True,
                generator=gen
            )
        else:
            train_loader = self.train_loader
        
        if self.use_dp:
            dp_setup_start = time.time()
            optimizer = build_local_optimizer(self.net, self.run_config, True)
            
            from opacus import PrivacyEngine
            import warnings
            
            warnings.filterwarnings("ignore", message="Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.*")
            
            secure_mode = self.run_config.get("secure_rng", False)
            privacy_engine = create_privacy_engine(secure_mode, verbose=self.run_config.get("verbose", False))
            noise_kwargs = {} if secure_mode else {"noise_generator": gen}
            self.net, optimizer, train_loader = privacy_engine.make_private(
                module=self.net,
                optimizer=optimizer,
                data_loader=train_loader,
                noise_multiplier=self.run_config.get("noise_multiplier", 1.0),
                max_grad_norm=self.run_config.get("max_grad_norm", 1.0),
                **noise_kwargs,
            )
            dp_setup_time = time.time() - dp_setup_start
            
            actual_sample_rate = getattr(train_loader, "sample_rate", -1.0)
            expected_steps = len(train_loader) * local_epochs
            
            grad_sample_valid = False
            grad_shapes = {}
            actual_batch_size = None
            opt_class = type(optimizer).__name__
            
            out_dir = self.run_config.get("out_dir", "results/stage4")
            if not secure_mode and not os.path.exists(os.path.join(out_dir, "validation.json")):
                batch_x, batch_y = next(iter(train_loader))
                actual_batch_size = len(batch_x)
                optimizer.zero_grad()
                loss = torch.nn.CrossEntropyLoss()(self.net(batch_x.to(self.device)), batch_y.to(self.device))
                loss.backward()
                for name, param in self.net.named_parameters():
                    if param.requires_grad and hasattr(param, "grad_sample"):
                        grad_sample_valid = True
                        grad_shapes[name] = list(param.grad_sample.shape)
                optimizer.zero_grad()
            
            # Re-align generator to start cleanly for training epochs
            gen.manual_seed(client_seed)
            train_start = time.time()
            for epoch in range(1, local_epochs + 1):
                train(self.net, self.device, train_loader, optimizer, epoch, report_metrics=False)
            train_time = time.time() - train_start

            actual_steps = read_rdp_steps(
                privacy_engine.accountant, actual_sample_rate,
                self.run_config.get("noise_multiplier", 1.0),
            )
            if actual_steps != expected_steps:
                raise RuntimeError(
                    f"DP step mismatch: expected {expected_steps}, accountant recorded {actual_steps}."
                )
            epsilon = privacy_engine.accountant.get_epsilon(delta=1e-5)
            print(f"[Client {self.cid}] Opacus Accountant Epsilon: {epsilon:.4f}")
            
            if not secure_mode and not os.path.exists(os.path.join(out_dir, "validation.json")):
                os.makedirs(out_dir, exist_ok=True)
                val_data = {
                    "grad_sample_present": grad_sample_valid,
                    "grad_sample_shapes": grad_shapes,
                    "clipping_C": self.run_config.get("max_grad_norm", 1.0),
                    "noise_sigma": self.run_config.get("noise_multiplier", 1.0),
                    "actual_batch_size_probed": actual_batch_size,
                    "optimizer_class": opt_class
                }
                with open(os.path.join(out_dir, "validation.json"), "w") as f:
                    json.dump(val_data, f, indent=4)
                    
            metrics = {
                "client_id": str(self.cid),
                "sample_rate": float(actual_sample_rate),
                "dp_steps": actual_steps,
                "sigma": float(self.run_config.get("noise_multiplier", 1.0)),
                "C": float(self.run_config.get("max_grad_norm", 1.0)),
                "setup_time": self.setup_time,
                "dp_setup_time": dp_setup_time,
                "train_time": train_time,
                "fit_total_time": time.time() - start_fit
            }
            self.net = self.net._module
        else:
            optimizer = build_local_optimizer(self.net, self.run_config, False)
                
            train_start = time.time()
            total_loss = 0.0
            for epoch in range(1, local_epochs + 1):
                epoch_loss, _ = train(self.net, self.device, train_loader, optimizer, epoch)
                total_loss += epoch_loss
            train_time = time.time() - train_start
            
            avg_train_loss = total_loss / local_epochs if local_epochs > 0 else 0.0
            metrics = {
                "client_id": str(self.cid),
                "setup_time": self.setup_time,
                "train_time": train_time,
                "fit_total_time": time.time() - start_fit,
                "train_loss": avg_train_loss
            }
                
        dataset_len = len(self.client_dataset) if self.client_dataset is not None else len(self.train_loader.dataset)
        return self.get_parameters(config={}), dataset_len, metrics


        
    def evaluate(self, parameters, config):
        import time
        start_eval = time.time()
        self.set_parameters(parameters)
        te_loss, acc = test(self.net, self.device, self.test_loader)
        eval_time = time.time() - start_eval
        return float(te_loss), len(self.test_loader.dataset), {"accuracy": acc, "eval_time": eval_time}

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

def get_evaluate_fn(testset, device, run_config):
    """Return an evaluation function for server-side evaluation."""
    def evaluate(
        server_round: int,
        parameters: fl.common.NDArrays,
        config: Dict[str, fl.common.Scalar],
    ):
        import time
        start_eval = time.time()
        net = SimpleCNN().to(device)
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        net.load_state_dict(state_dict, strict=True)
        
        test_loader = DataLoader(testset, batch_size=run_config.get("batch_size", 32), shuffle=False)
        loss, acc = test(net, device, test_loader)
        
        eval_time = time.time() - start_eval
        os.makedirs("results/profiling", exist_ok=True)
        with open("results/profiling/timings.jsonl", "a") as f:
            f.write(json.dumps({"type": "evaluate_metrics", "timings": [eval_time]}) + "\n")
            
        return float(loss), {"accuracy": acc}
    return evaluate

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
    parser.add_argument("--sigma", type=float, help="Noise multiplier (sigma) for DP-SGD")
    parser.add_argument("--C", type=float, help="Max grad norm (C) for DP-SGD")
    parser.add_argument("--alpha", type=float, help="Dirichlet alpha for non-IID split (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--rounds", type=int, help="Number of communication rounds (overrides config)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for results")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .npz or directory to resume from")
    parser.add_argument("--secure-rng", action="store_true", help="Require Opacus secure randomness (requires torchcsprng)")
    parser.add_argument("--momentum", type=float, default=None, help="Shared SGD momentum for both private and non-private runs")
    parser.add_argument("--verbose", action="store_true", help="Show known dependency warnings")
    args = parser.parse_args()
    configure_console_logging(args.verbose)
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
    run_config["out_dir"] = args.output_dir or ("results/stage4" if args.enable_dp else "results/stage3")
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
        
    CLIENT_INDICES, _ = dirichlet_split(GLOBAL_TRAINSET, num_clients, alpha)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected Device: {device}")
    
    # Construct initial parameters: seeded initial global model for fresh runs,
    # or restored parameters from checkpoint when resuming.
    initial_parameters = None
    initial_model_hash = None
    if getattr(args, "resume", None):
        ckpt_path = args.resume
        if os.path.isdir(ckpt_path):
            npz_files = [f for f in os.listdir(ckpt_path) if f.startswith("round_") and f.endswith(".npz")]
            if not npz_files:
                raise FileNotFoundError(f"No round_*.npz checkpoints found in {ckpt_path}")
            npz_files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
            ckpt_path = os.path.join(ckpt_path, npz_files[-1])
        print(f"Resuming from checkpoint: {ckpt_path}")
        ckpt_data = np.load(ckpt_path)
        initial_ndarrays = [ckpt_data[f] for f in ckpt_data.files]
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
        fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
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
        out_dir = args.output_dir or os.path.join("results", "stage3")
        os.makedirs(out_dir, exist_ok=True)
        prefix = f"federation_{mode}"
        
        result_data = {
            "dp_enabled": False,
            "model": "SimpleCNN",
            "seed": args.seed,
            "dataset_mode": mode,
            "num_train_samples": len(GLOBAL_TRAINSET),
            "number_of_test_samples": len(GLOBAL_TESTSET),
            "num_clients": num_clients,
            "alpha": alpha,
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
        alphas = [1.0 + x / 10.0 for x in range(1, 100)] + list(range(12, 64))
        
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
        total_steps = max(client_cumulative_steps.values()) if client_cumulative_steps else 0
        max_sample_rate = max([round_stats[-1]["client_details"][cid]["sample_rate"] for cid in client_cumulative_steps if cid in round_stats[-1]["client_details"]]) if round_stats else 0
        out_dir = args.output_dir or "results/stage4"
        os.makedirs(out_dir, exist_ok=True)
        prefix = f"dp_{mode}"
        
        result_data = {
            "dataset_mode": mode,
            "num_train_samples": len(GLOBAL_TRAINSET),
            "number_of_test_samples": len(GLOBAL_TESTSET),
            "num_clients": num_clients,
            "alpha": alpha,
            "sigma": run_config.get("noise_multiplier", 1.0),
            "C": run_config.get("max_grad_norm", 1.0),
            "delta": 1e-5,
            "sample_rate": max_sample_rate,
            "total_dp_steps": total_steps,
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