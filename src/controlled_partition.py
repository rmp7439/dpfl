"""Controlled public-data partitions with explicit client capacity constraints."""
import math
import numpy as np
from torch.utils.data import Subset
from src.data import validate_partition


def dataset_labels(dataset):
    if isinstance(dataset, Subset):
        return dataset_labels(dataset.dataset)[np.asarray(dataset.indices, dtype=int)]
    return np.asarray(dataset.targets)


def client_capacities(n, clients, ratio=1.0):
    """Positive integer capacities summing to n; ratio is nominal max/min weight."""
    if type(clients) is not int or clients <= 0 or n < clients:
        raise ValueError("Need at least one sample per client.")
    if not math.isfinite(ratio) or ratio < 1:
        raise ValueError("Quantity ratio must be finite and at least one.")
    weights = np.exp(np.linspace(0, math.log(ratio), clients))
    weights /= weights.sum()
    ideal = (n - clients) * weights
    caps = np.floor(ideal).astype(int) + 1
    order = np.argsort(-(ideal - np.floor(ideal)), kind="stable")
    caps[order[:n - int(caps.sum())]] += 1
    return caps


def capped_allocate(count, weights, remaining):
    """Allocate integer class counts without exceeding remaining capacities."""
    allocation = np.zeros_like(remaining)
    while count:
        available = remaining - allocation
        eligible = available > 0
        if not eligible.any():
            raise RuntimeError("Insufficient remaining capacity.")
        w = np.where(eligible, weights, 0.0)
        if not np.isfinite(w.sum()) or w.sum() <= 0:
            w = available.astype(float)
        ideal = count * (w / w.sum())
        add = np.minimum(np.floor(ideal).astype(int), available)
        if not add.any():
            # Stable largest-remainder tie breaking among eligible clients.
            idx = int(np.argmax(np.where(eligible, ideal, -1.0)))
            add[idx] = 1
        allocation += add
        count -= int(add.sum())
    return allocation


def controlled_split(dataset, num_clients, *, mode, alpha=0.1, quantity_ratio=1.0, seed=42):
    """Balanced Dirichlet label skew or approximately stratified quantity skew.

    Balanced Dirichlet is capacity-constrained, not the original unconstrained
    Dirichlet distribution. Quantity-only allocation is approximate because
    labels and client capacities are discrete.
    """
    if mode not in ("balanced_dirichlet", "quantity_skew"):
        raise ValueError("Unknown controlled partition mode.")
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Alpha must be finite and positive.")
    if mode == "balanced_dirichlet" and quantity_ratio != 1.0:
        raise ValueError("Balanced Dirichlet requires equal capacity weights.")
    labels = dataset_labels(dataset)
    if labels.ndim != 1 or len(labels) != len(dataset):
        raise ValueError("Invalid dataset labels.")
    rng = np.random.default_rng(seed)
    remaining = client_capacities(len(labels), num_clients, quantity_ratio)
    # Randomize which client receives each capacity, independently of label order.
    rng.shuffle(remaining)
    classes = rng.permutation(np.unique(labels))
    partition = {i: [] for i in range(num_clients)}
    for label in classes:
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        weights = (rng.dirichlet(np.full(num_clients, alpha))
                   if mode == "balanced_dirichlet" else remaining.astype(float))
        allocation = capped_allocate(len(ids), weights, remaining)
        offset = 0
        for i, count in enumerate(allocation):
            partition[i].extend(ids[offset:offset + count].tolist())
            offset += count
        remaining -= allocation
    for ids in partition.values():
        rng.shuffle(ids)
    validate_partition(partition, len(labels), num_clients)
    if remaining.any():
        raise RuntimeError("Unfilled client capacities.")
    return partition, labels
