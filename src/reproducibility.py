"""Deterministic experiment seed derivation and model hashing."""
import hashlib
from typing import List, Union
import numpy as np
import torch.nn as nn
import flwr as fl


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

