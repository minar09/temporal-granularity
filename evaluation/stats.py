"""Paired statistics used in the paper: two-sided sign-flip test (10,000 flips), percentile bootstrap
interval (5,000 resamples), and Holm's correction. Same seed and constants as the paper."""
import numpy as np

RNG_SEED = 20261120
N_PERM, N_BOOT = 10000, 5000


def paired(diff, seed=RNG_SEED):
    """Mean, sign-flip p (two-sided), and bootstrap 95% interval of per-scene differences."""
    d = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    obs = d.mean()
    flips = rng.choice([-1.0, 1.0], size=(N_PERM, d.size))
    perm = np.abs((flips * d).mean(1))
    p = (1 + (perm >= abs(obs) - 1e-12).sum()) / (N_PERM + 1)
    boot = d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {'mean': float(obs), 'p_perm': float(p), 'ci95': [float(lo), float(hi)], 'n': int(d.size)}


def holm(ps):
    """Holm-adjusted p values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj
