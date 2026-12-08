"""Validate matched public-data FedAvg and DP-FedAvg research comparisons."""
import math

MATCH_FIELDS = (
    "dataset_mode", "num_train_samples", "number_of_test_samples",
    "num_clients", "alpha", "partition_mode", "quantity_ratio", "seed", "batch_size", "local_epochs",
    "optimizer", "momentum", "learning_rate", "model", "device",
    "number_of_communication_rounds", "train_selection_hash",
    "test_selection_hash", "partition_hash", "initial_model_hash",
    "partition_diagnostics",
)


def validate_run(summary, *, private):
    status = summary.get("run_status", summary.get("execution_status"))
    if status != "Success" or summary.get("dp_enabled") is not private:
        raise ValueError("Expected a successful run of the specified privacy mode.")
    if summary.get("secure_rng") is not False:
        raise ValueError("Matched deterministic research runs required.")
    rounds = summary["number_of_communication_rounds"]
    clients = summary["num_clients"]
    if type(rounds) is not int or rounds <= 0 or type(clients) is not int or clients <= 0:
        raise ValueError("Invalid round or client count.")
    acc = summary["per_round_test_accuracy"]
    if len(acc) != rounds or any(not math.isfinite(a) or not 0 <= a <= 100 for a in acc):
        raise ValueError("Invalid accuracy history.")
    if not math.isclose(summary["final_test_accuracy"], acc[-1], abs_tol=1e-9):
        raise ValueError("Final accuracy differs from history.")
    participation = summary["per_round_participation"]
    expected = {str(i) for i in range(clients)}
    if len(participation) != rounds:
        raise ValueError("Incomplete participation history.")
    for i, record in enumerate(participation, 1):
        if (record["round"] != i or record["num_success"] != clients
                or record["num_failures"] != 0 or len(record["actual_clients"]) != clients
                or set(record["actual_clients"]) != expected):
            raise ValueError("Invalid round participation.")
    if private:
        if summary.get("privacy_bound_status") != "accountant_estimate_only":
            raise ValueError("Unsupported privacy claim.")
        if summary.get("training_metrics_released") is not False or summary["per_round_train_loss"]:
            raise ValueError("Unexpected private training metrics.")
        epsilon = summary["epsilon"]
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("Invalid accountant estimate.")
        if not math.isclose(epsilon, summary["planned_epsilon"], rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("Accountant estimate differs from plan.")
        target = summary.get("target_epsilon")
        if target is not None and (not math.isfinite(target) or target <= 0 or epsilon > target + 1e-10):
            raise ValueError("Accountant estimate exceeds target.")
    return summary


def compare_matched_runs(control, private):
    validate_run(control, private=False)
    validate_run(private, private=True)
    for key in MATCH_FIELDS:
        if key not in control or key not in private or control[key] != private[key]:
            raise ValueError(f"Matched baseline mismatch: {key}")
    a, b = control["final_test_accuracy"], private["final_test_accuracy"]
    return {
        "seed": control["seed"], "alpha": control["alpha"],
        "partition_mode": control["partition_mode"], "quantity_ratio": control["quantity_ratio"],
        "target_epsilon": private.get("target_epsilon"),
        "epsilon": private["epsilon"], "sigma": private["sigma"],
        "control_accuracy": a, "private_accuracy": b,
        "accuracy_gap_pp": a - b,
        "per_round_gap_pp": [x - y for x, y in zip(control["per_round_test_accuracy"],
                                                  private["per_round_test_accuracy"])],
        "partition_hash": control["partition_hash"],
        "initial_model_hash": control["initial_model_hash"],
        "privacy_bound_status": "accountant_estimate_only",
    }
