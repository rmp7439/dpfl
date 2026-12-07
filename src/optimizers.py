"""Shared local optimizer construction."""
import math
import torch.optim as optim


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


