"""Public-CIFAR research candidates; no production privacy claims."""
import math
import numpy as np
import torch
from src.calibration import calibrate_noise, estimate_max_epsilon


def noise_plan(schedules, target, method):
    shared, _ = calibrate_noise(schedules, target)
    if method == "shared":
        return {cid: shared for cid in schedules}
    if method == "client_calibrated":
        return {cid: calibrate_noise({cid: schedule}, target)[0]
                for cid, schedule in schedules.items()}
    raise ValueError("Unknown noise method")


def client_estimates(schedules, noises):
    if set(schedules) != set(noises):
        raise ValueError("Noise schedule client mismatch")
    return {cid: estimate_max_epsilon({cid: schedule}, noises[cid])
            for cid, schedule in schedules.items()}


def update_diagnostics(initial, updates, sizes):
    """Diagnostics of observed model deltas, not raw gradients."""
    if not updates or len(updates) != len(sizes) or any(n <= 0 for n in sizes):
        raise ValueError("Invalid client updates")
    base = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in initial])
    deltas = []
    for update in updates:
        if len(update) != len(initial) or any(a.shape != b.shape for a,b in zip(update,initial)):
            raise ValueError("Update shape mismatch")
        deltas.append(np.concatenate([np.asarray(x,dtype=np.float64).ravel() for x in update])-base)
    d = np.stack(deltas)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite model update")
    w = np.asarray(sizes,dtype=float); w /= w.sum()
    mean = w @ d
    norms = np.linalg.norm(d,axis=1)
    denom = norms * np.linalg.norm(mean)
    cosine = np.divide(d @ mean, denom, out=np.zeros_like(norms), where=denom>0)
    return dict(update_norms=norms.tolist(), aggregate_norm=float(np.linalg.norm(mean)),
                weighted_drift_rms=float(np.sqrt(w @ np.sum((d-mean)**2,axis=1))),
                cosine_to_aggregate=[float(v) if n>0 else None for v,n in zip(cosine,denom)])


def clipping_statistics(model, bound):
    """Inspect per-example gradients after backward, before DP optimizer step.
    Call only on explicitly authorized public benchmark data.
    """
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("Invalid clipping bound")
    squared = None
    for p in model.parameters():
        if not p.requires_grad:
            continue
        g = getattr(p, "grad_sample", None)
        if not isinstance(g, torch.Tensor):
            raise RuntimeError("Expected one per-example gradient tensor per parameter")
        part = g.detach().reshape(g.shape[0], p.numel()).double().square().sum(dim=1)
        squared = part if squared is None else squared + part
    if squared is None:
        raise RuntimeError("No per-example gradients")
    norms = squared.sqrt()
    if not torch.isfinite(norms).all():
        raise RuntimeError("Nonfinite gradient norms")
    return dict(examples=norms.numel(), clipped=int((norms>bound).sum().item()),
                norm_sum=float(norms.sum().item()),
                excess_norm_sum=float((norms-bound).clamp_min(0).sum().item()))
