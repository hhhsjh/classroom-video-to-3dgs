"""Broaden controller search on complete rollouts, retaining the original pass criteria."""

import numpy as np


def boundaries(plan):
    g, a, b, r = plan["events"]
    return [g - 6, a - 4, a + (b - a) // 3, a + 2 * (b - a) // 3, b - 4, r - 6]


def population(plan, count, seed, previous=None):
    rng = np.random.default_rng(seed)
    nominal = [plan[key] for key in ("swing_pd", "hold_pd", "arm_pd", "finger_pd")] + [0.2]
    low = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    high = np.array([0.7, 0.32, 0.65, 0.86, 0.44])
    phases = len(boundaries(plan)) + 1
    base = np.tile(nominal, (count, phases, 1))
    gains = rng.uniform(low, high, size=base.shape)
    gains[::3] = gains[::3, :1]
    n = count // 3
    gains[1 : 1 + n] = base[1 : 1 + n] + rng.normal(0, [0.14, 0.09, 0.16, 0.2, 0.12], (n, phases, 5))
    gains[0] = base[0]
    if count > 1:
        gains[1] = 0.0
    if previous is not None:
        m = np.load(previous / "metrics.npz")
        old = np.load(previous / "params.npy")
        root = m["root"]
        obj = m["obj"]
        angle = m["angle"]
        if old.ndim == 2:
            old = np.tile(np.column_stack([old, np.full(len(old), 0.20)])[:, None, :], (1, phases, 1))
        # Rank survival first, then tracking and balance. Candidate policies are always rerun from time zero.
        failed = (root > 0.29) | (obj > 0.27)
        time = np.where(failed.any(0), failed.argmax(0), len(root))
        steps = np.minimum(time + 8, len(root))
        penalty = root + obj + 0.08 * angle
        cost = np.cumsum(penalty, 0)[steps - 1, np.arange(len(steps))] / steps
        score = time - 55 * cost
        # Once a complete trajectory exists, prioritize the true end pose and avoid tip-over.
        peak = root.max(0)
        alive = peak < 0.40
        refine = previous.name != "broad"
        if refine and alive.any():
            score[alive] = (
                len(root)
                + 150
                - 230
                * (
                    obj[-1, alive]
                    + 2 * np.maximum(peak[alive] - 0.28, 0)
                    + 0.05 * angle[-1, alive]
                    + 0.23 * cost[alive]
                    + 0.04 * m["drift"][alive]
                )
            )
        order = np.argsort(score)[::-1][: min(16, len(old))]
        if m["valid"].any():
            order = np.lexsort((m["score"], ~m["valid"]))[:16]
        mcount = count * 4 // 5
        ix = rng.choice(
            order,
            size=mcount,
            p=1 / (np.arange(len(order)) + 2) / np.sum(1 / (np.arange(len(order)) + 2)),
        )
        for j, idx in enumerate(ix):
            k = np.searchsorted(boundaries(plan), max(0, time[idx] - 14))
            if j % 3 == 0:
                k = max(0, k - 1)
            if j % 5 == 0:
                k = 0
            if refine and peak[idx] < 0.40:
                k = int(rng.choice([1, 2, 3, 4, 5], p=[0.05, 0.12, 0.27, 0.41, 0.15]))
            gains[j] = old[idx]
            gains[j, k:] += rng.normal(0, [0.12, 0.07, 0.13, 0.15, 0.1], (phases - k, 5)) * rng.uniform(
                0.15, 1.25
            )
        gains[: min(count, len(order))] = old[order[:count]]
        for idx in order if refine else []:
            if idx < count:
                gains[idx] = old[idx]
    return np.clip(gains, low, high)
