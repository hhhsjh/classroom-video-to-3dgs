import numpy as np


def parameters(mode, population, seed, base):
    if mode not in ("trainB", "final002", "refine", "releaseD") or population < 2:
        raise ValueError("Expected a B/C/D controller with at least two environments")
    v = np.random.RandomState(seed).uniform(0.0, 1.0, (population, 6)).astype(np.float32)
    v = v * np.array([0.68, 0.45, 0.68, 0.35, 0.55, 0.85]) + np.array([0, 0, 0, -0.12, 0, 0])
    v[2::2, 3] = 0.125 + v[2::2, 3] * 0.49
    v[2::2, 4] *= 0.60
    v[0] = [0.42, 0.20, 0.21, 0, 0, 0]
    if mode == "trainB":
        v[:] = [0.39, 0.15, 0.37, 0.105, 0.13, 0.41]
        v[1] = 0
        return v
    rng = np.random.RandomState(seed + 44)
    v = np.column_stack([v, rng.uniform(0, 0.55, population), rng.uniform(-0.10, 0.24, population)])
    # Reuse exactly the reference search centres selected for this sequence.
    if mode in ("refine", "releaseD"):
        filename, idx = ("rank.npz", [66, 334]) if mode == "refine" else ("rank_refined.npz", [91, 623])
        center = np.load(base / filename)["params"][idx]
        n = 2 * (population // 3)
        v[:n] = np.clip(
            center[np.arange(n) % 2]
            + rng.normal(size=(n, 8))
            * np.array([0.075, 0.065, 0.095, 0.045, 0.075, 0.125, 0.23, 0.11]),
            [0, 0, 0, -0.14, 0, 0, 0, -0.16],
            [0.75, 0.52, 0.74, 0.26, 0.6, 0.93, 0.68, 0.32],
        )
    v[0] = [0.39, 0.15, 0.37, 0.105, 0.13, 0.41, 0, 0.105]

    v[1] = 0
    return v
