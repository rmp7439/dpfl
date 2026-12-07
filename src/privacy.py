"""Privacy engine construction and validation of RDP accounting records."""
import json
import math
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


