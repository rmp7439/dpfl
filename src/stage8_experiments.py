"""Predeclared Stage 8 experiment matrix and paired descriptive statistics."""
import itertools
import math
import statistics
from collections import defaultdict

SEEDS = (42, 43, 44)


def experiment_plan(profile):
    if profile == "pilot":
        settings = [("dirichlet", 0.1, 1.0), ("balanced_dirichlet", 0.1, 1.0),
                    ("quantity_skew", None, 5.0)]
        seeds, targets, rounds, full = (42, 43), (4.0,), 2, False
    elif profile == "full":
        settings = [(mode, alpha, 1.0) for mode in ("dirichlet", "balanced_dirichlet")
                    for alpha in (0.1, 0.5, 1.0, 10.0)]
        settings += [("quantity_skew", None, ratio) for ratio in (1.0, 5.0)]
        seeds, targets, rounds, full = SEEDS, (2.0, 4.0, 8.0), 15, True
    else:
        raise ValueError("Unknown experiment profile.")
    runs = []
    for index, ((mode, alpha, ratio), seed) in enumerate(itertools.product(settings, seeds)):
        config = dict(partition_mode=mode, alpha=alpha, quantity_ratio=ratio,
                      seed=seed, rounds=rounds, full=full)
        control = f"pair_{index:03d}_control"
        runs.append(dict(id=control, control_id=None, target_epsilon=None, **config))
        for target in targets:
            runs.append(dict(id=f"pair_{index:03d}_eps_{target:g}", control_id=control,
                             target_epsilon=target, **config))
    return runs


def validate_configuration(summary, run):
    expected = dict(partition_mode=run["partition_mode"], alpha=run["alpha"],
                    quantity_ratio=run["quantity_ratio"], seed=run["seed"],
                    number_of_communication_rounds=run["rounds"],
                    dataset_mode="full" if run["full"] else "subset",
                    num_clients=5 if run["full"] else 3,
                    num_train_samples=50000 if run["full"] else 1000,
                    number_of_test_samples=10000 if run["full"] else 200,
                    dp_enabled=run["control_id"] is not None)
    if run["control_id"] is not None:
        expected.update(target_epsilon=run["target_epsilon"], C=1.0, delta=1e-5,
                        calibration_mode="target_epsilon")
    for key, value in expected.items():
        if key not in summary or summary[key] != value:
            raise ValueError(f"{run['id']}: unexpected {key}")


def aggregate_pairs(pairs, expected_seeds):
    """One paired observation per seed per setting; sample SD, not a CI."""
    expected_seeds = set(expected_seeds)
    if not pairs or not expected_seeds:
        raise ValueError("No paired observations or seeds.")
    groups = defaultdict(list)
    for pair in pairs:
        key = tuple(pair[k] for k in ("partition_mode", "alpha", "quantity_ratio", "target_epsilon"))
        groups[key].append(pair)
    output = []
    for key, rows in groups.items():
        seeds = [r["seed"] for r in rows]
        if len(seeds) != len(expected_seeds) or set(seeds) != expected_seeds:
            raise ValueError(f"Incomplete or duplicate seeds: {key}")
        result = dict(zip(("partition_mode", "alpha", "quantity_ratio", "target_epsilon"), key))
        result.update(seeds=sorted(seeds), n=len(seeds))
        for field in ("control_accuracy", "private_accuracy", "accuracy_gap_pp", "epsilon", "sigma"):
            values = [r[field] for r in rows]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Non-finite {field}")
            result[field + "_mean"] = statistics.mean(values)
            result[field + "_sample_sd"] = statistics.stdev(values) if len(values) > 1 else None
        output.append(result)
    return output
