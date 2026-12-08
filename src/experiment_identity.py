"""Research-only experiment identity and partition diagnostics.

Fingerprints identify selected indices and ordered assignments, not dataset
contents. Do not publish these data-derived diagnostics for confidential data.
"""
import hashlib
import json
import numpy as np
from torch.utils.data import Subset


def source_indices(dataset):
    if isinstance(dataset, Subset):
        parent = source_indices(dataset.dataset)
        return [parent[int(i)] for i in dataset.indices]
    return list(range(len(dataset)))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def experiment_identity(trainset, testset, partition):
    train_ids = source_indices(trainset)
    return {
        "train_selection_hash": fingerprint(train_ids),
        "test_selection_hash": fingerprint(source_indices(testset)),
        "partition_hash": fingerprint({str(k): [train_ids[int(i)] for i in v]
                                       for k, v in partition.items()}),
    }


def partition_diagnostics(partition, labels):
    """Separate normalized label skew from variation in client sample counts."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    counts = np.array([[np.count_nonzero(labels[np.asarray(ids, dtype=int)] == c)
                        for c in classes] for _, ids in sorted(partition.items())])
    sizes = counts.sum(axis=1)
    if len(sizes) == 0 or np.any(sizes == 0):
        raise ValueError("Diagnostics require nonempty clients.")
    global_dist = counts.sum(axis=0) / sizes.sum()
    local_dist = counts / sizes[:, None]
    tv = 0.5 * np.abs(local_dist - global_dist).sum(axis=1)
    return {
        "classes": [int(c) for c in classes],
        "client_sizes": sizes.tolist(),
        "client_size_cv": float(sizes.std() / sizes.mean()),
        "mean_label_tv": float(tv.mean()),
        "weighted_label_tv": float(np.average(tv, weights=sizes)),
        "class_counts": counts.tolist(),
    }
