"""Rank continuous, unedited physics rollouts against the actual carry interval."""

import json
import numpy as np
from scipy.spatial.transform import Rotation


def measures(states, y, plan):
    x = states["x"]
    q = states["q"]
    ob = states["obj"]
    n, pop = x.shape[:2]
    g, a, b, r = map(int, plan["events"])
    if n != len(y) or n != len(plan["mode"]):
        raise ValueError("Incomplete rollout")
    ids = [3, 4, 7, 8]
    geo = plan["corners"].astype("f4")
    load = states["force"][:, :, ids, 2].reshape(n, pop, 2, 2).sum(3)
    pressed = np.minimum(load[:-1], load[1:]) > 50
    lowstep = np.zeros((n - 1, pop, 2))
    for j in range(0, pop, 64):
        qs = q[:, j : j + 64, ids]
        rot = Rotation.from_quat(qs.reshape(-1, 4)).as_matrix().astype("f4").reshape(n, -1, 4, 3, 3)
        f = (x[:, j : j + 64, ids, None, :] + geo[None, None] @ rot.swapaxes(-1, -2)).reshape(
            n, -1, 2, 8, 3
        )
        h = np.maximum(f[:-1, ..., 2], f[1:, ..., 2])
        low = h.min(3)
        mv = np.linalg.norm(np.diff(f[..., :2], axis=0), axis=-1)
        near = np.where(h <= low[..., None] + 0.008, mv, 1.0).min(3)
        lowstep[:, j : j + 64] = np.where(low < 0.015, near, 0.0)
    slips = lowstep * pressed
    actual = Rotation.from_quat(ob[:, :, 3:7].reshape(-1, 4))
    cl = ob[:, :, 2] - np.abs(actual.as_matrix()[:, 2, :].reshape(n, pop, 3)) @ (plan["dims"] / 2)
    wanted = Rotation.from_quat(np.repeat(y[:, 321:325], pop, axis=0))
    angle = (actual.inv() * wanted).magnitude().reshape(n, pop)
    target = y[:, 320] - np.abs(Rotation.from_quat(y[:, 321:325]).as_matrix()[:, 2, :]) @ (
        plan["dims"] / 2
    )
    airborne = cl > 0.03
    count = np.sum(airborne[1:] & ~airborne[:-1], axis=0) + airborne[0]
    mismatch = (airborne != (target[:, None] > 0.03)).mean(0)
    root = np.linalg.norm(x[:, :, 0] - y[:, None, :3], axis=-1)
    body = y[:, 162:318].reshape(n, 1, 52, 3)
    foot = np.linalg.norm(x[:, :, [3, 7]] - body[:, :, [3, 7]], axis=-1)
    obj = np.linalg.norm(ob[:, :, :3] - y[:, None, 318:321], axis=-1)
    # Drift is measured from each individual stance start, never across planned steps.
    drift = np.zeros(pop)
    for k in (0, 1):
        planted = np.isin(plan["mode"][:, k], [0, 3])
        starts, ends = np.flatnonzero(np.diff(np.r_[0, planted, 0])).reshape(-1, 2).T
        for start, end in zip(starts, ends):
            xy = x[start:end, :, 3 + 4 * k, :2]
            drift = np.maximum(drift, np.linalg.norm(xy - xy[:1], axis=-1).max(0))
    peak = cl.max(0)
    valid = (
        (peak >= 0.8 * target.max())
        & (obj[-1] < 0.10)
        & (root.max(0) < 0.3)
        & (count == 1)
        & (mismatch < 0.12)
        & (np.abs(cl[-1]) < 0.03)
    )
    score = (
        root.mean(0)
        + foot.mean((0, 2))
        + 1.45 * obj.mean(0)
        + obj[-1]
        + abs(peak - target.max())
        + angle[a:b].mean(0) * 0.3
        + abs(count - 1) * 0.2
        + mismatch
        + drift
        + 0.8 * slips.max((0, 2))
        + 0.3 * np.maximum(slips - 0.012, 0).sum((0, 2))
        + 0.5 * lowstep.max((0, 2))
        + 3 * np.maximum(cl[r:].max(0) - 0.01, 0)
    )
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite physics metrics")
    return dict(
        score=score,
        valid=valid,
        slips=slips,
        lowstep=lowstep,
        clearance=cl,
        root=root,
        foot=foot,
        obj=obj,
        angle=angle,
        drift=drift,
        lifts=count,
        mismatch=mismatch,
        carry_slip=slips[g:r].max((0, 2)),
    )


def write_results(base, out, states):
    y = np.load(base / "target.npy")[18:]
    with np.load(base / "states.npz") as plan:
        m = measures(states, y, plan)
    np.savez_compressed(out / "metrics.npz", **m)
    i = int(np.lexsort((m["score"], ~m["valid"]))[0])
    passed = bool(m["valid"][i])
    np.savez_compressed(
        out / ("roll.npz" if passed else "failed_roll.npz"),
        index=i,
        **{key: value[:, i] for key, value in states.items()},
    )
    result = dict(
        passed=passed,
        passing=int(m["valid"].sum()),
        trials=len(m["valid"]),
        index=i,
        peak_m=float(m["clearance"][:, i].max()),
        final_error_m=float(m["obj"][-1, i]),
        max_loaded_slip_m=float(m["slips"][:, i].max()),
        max_stance_drift_m=float(m["drift"][i]),
        gains=np.load(out / "params.npy")[i].tolist(),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print("ROLLOUT", result, flush=True)
    return passed
