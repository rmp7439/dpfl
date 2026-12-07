"""Server-side evaluation of federated model parameters."""
from src.artifacts import append_profile
from typing import Dict
import torch
import flwr as fl
from torch.utils.data import DataLoader
from src.model import SimpleCNN
from scripts.train_baseline import test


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
        append_profile(run_config.get("profile_dir"), {"type": "evaluate_metrics", "timings": [eval_time]})

        return float(loss), {"accuracy": acc}
    return evaluate

