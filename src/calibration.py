"""Conditional RDP accountant calibration for fixed full-participation schedules."""
import math
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

RDP_ORDERS = tuple([1.0 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)))


def planned_client_schedules(client_sizes, batch_size, rounds, local_epochs):
    """Opacus Poisson loader uses q=1/len(original_loader), not batch_size/n."""
    for value in (batch_size, rounds, local_epochs):
        if type(value) is not int or value <= 0:
            raise ValueError("Batch size, rounds and local epochs must be positive integers.")
    if not client_sizes:
        raise ValueError("At least one client is required.")
    schedules = {}
    for cid, n in client_sizes.items():
        if type(n) is not int or n <= 0:
            raise ValueError("Client sizes must be positive integers.")
        batches = (n + batch_size - 1) // batch_size
        schedules[str(cid)] = (1.0 / batches, batches * rounds * local_epochs)
    return schedules


def estimate_max_epsilon(schedules, sigma, delta=1e-5):
    if not math.isfinite(sigma) or sigma <= 0 or not 0 < delta < 1:
        raise ValueError("Invalid sigma or delta.")
    if not schedules:
        raise ValueError("Empty schedules.")
    estimates = []
    for q, steps in schedules.values():
        if not 0 < q <= 1 or type(steps) is not int or steps <= 0:
            raise ValueError("Invalid client schedule.")
        rdp = compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=RDP_ORDERS)
        epsilon, _ = get_privacy_spent(orders=RDP_ORDERS, rdp=rdp, delta=delta)
        if not math.isfinite(epsilon):
            raise ValueError("Non-finite RDP estimate.")
        estimates.append(float(epsilon))
    return max(estimates)


def calibrate_noise(schedules, target, delta=1e-5, tolerance=0.001):
    """Find a shared sigma with estimated max epsilon <= target.

    Finite order grid can make small targets unattainable. Fail closed rather
    than silently use a larger privacy estimate. Not a transcript guarantee.
    """
    if not math.isfinite(target) or target <= 0 or not 0 < tolerance < 1:
        raise ValueError("Invalid target epsilon or tolerance.")
    lo, hi = 0.0, 1.0
    while estimate_max_epsilon(schedules, hi, delta) > target:
        lo, hi = hi, hi * 2
        if hi > 1024:
            raise ValueError("Target not attainable within calibration search bounds.")
    for _ in range(60):
        mid = (lo + hi) / 2
        estimate = estimate_max_epsilon(schedules, mid, delta)
        if estimate <= target:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tolerance * hi:
            break
    return hi, estimate_max_epsilon(schedules, hi, delta)
