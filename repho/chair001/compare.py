"""Paired three-seed evaluation. Recompute from the actual simulated rigid bodies at each frame."""

import numpy as np, hashlib
from scipy.spatial.transform import Rotation as R
from score import phone, project, norm, geo
from metrics import path, run


def sim(a, s, n):
    d = path(a, s, n)
    r, f = run(a, s, n)
    a0 = np.load(d / "trajectory.npz")
    j = a0["human_joint_positions"].astype(float)
    feet = j[:, [3, 7]]
    pix = project(feet)
    pphone = phone[:, [14, 11], :2]
    uv = np.diff(pix, axis=0)
    delta = np.diff(pphone, axis=0)
    vv = norm(uv)
    dd = norm(delta)
    inst = 100 * norm(np.diff(feet[..., :2], axis=0))
    ids = [3, 4, 7, 8]
    q = R.from_quat(a0["human_joint_rotations"][:, ids].reshape(-1, 4)).as_matrix().reshape(-1, 4, 3, 3)
    corners = (j[:, ids, None] + geo["corners"] @ q.swapaxes(-1, -2)).reshape(-1, 2, 16, 3)
    low = corners[:, :, :, 2].min(2)
    for i, x in enumerate(f):
        for k, side in enumerate("LR"):
            x[side + "_min_height_cm"] = 100 * low[i, k]
            x[side + "_ankle_z_cm"] = 100 * feet[i, k, 2]
            x[side + "_err_px"] = norm(pix[i, k] - pphone[i, k])
            x[side + "_step_error_px"] = norm(uv[i, k] - delta[i, k]) if i < 303 else ""
    for k, side in enumerate("LR"):
        air = np.array([z[side + "_air"] for z in f])
        ii = np.nonzero(air[30:70])[0] + 30
        r.update(
            {
                side + "_first_air": int(ii[0]) if len(ii) else -1,
                side + "_last_air": int(ii[-1]) if len(ii) else -1,
                side + "_air_n": len(ii),
                side + "_interruptions": int((np.diff(ii) > 1).sum()),
                side + "_edge_air_n": int(air[70:91].sum()),
            }
        )
    for key, lo, hi in [
        ("stand", 0, 29),
        ("takeoff", 29, 36),
        ("walk", 30, 69),
        ("edge", 70, 90),
        ("touch", 75, 85),
        ("contact", 77, 83),
    ]:
        z = slice(lo, hi)
        keep = np.minimum(phone[lo:hi, [14, 11], 2], phone[lo + 1 : hi + 1, [14, 11], 2]) > 0.45
        r.update(
            {
                key + "_step_error_px": np.mean(norm((uv - delta)[z])[keep]),
                key + "_step_mae_px": np.mean(abs((vv - dd)[z])[keep]),
                key + "_ankle_peak_cm": inst[z].max(),
                key + "_net_L_cm": 100 * norm(feet[hi, 0, :2] - feet[lo, 0, :2]),
                key + "_net_R_cm": 100 * norm(feet[hi, 1, :2] - feet[lo, 1, :2]),
                key + "_L_travel_cm": inst[z, 0].sum(),
                key + "_R_travel_cm": inst[z, 1].sum(),
                key + "_peak_L_px": vv[z, 0].max(),
                key + "_peak_R_px": vv[z, 1].max(),
                key + "_peak_L_cm": inst[z, 0].max(),
                key + "_peak_R_cm": inst[z, 1].max(),
                key + "_zmin_cm": low[lo : hi + 1].min() * 100,
            }
        )
        if key not in ["walk", "edge"]:
            vals = [f[i][k + "_sole_cm"] for i in range(lo, hi) for k in "LR" if f[i][k + "_loaded"]]
            r[key + "_loaded_n"] = len(vals)
            r[key + "_slip_peak_cm"] = max(vals, default=np.nan)
            r[key + "_slip_sum_cm"] = sum(vals)
    r["stand_n"] = sum(x["both"] for x in f[:30])
    r["ankle48_cm"] = feet[48, 0, 2] * 100
    r["pelvis_min_cm"] = j[:, 0, 2].min() * 100
    r["fall"] = int(r["pelvis_min_cm"] < 45)
    r["completed_lift_return"] = int(
        not r["fall"] and r["lift_n"] == 46 and r["end_chair_cm"] < 30 and r["final_clearance_cm"] < 3
    )
    for i in range(len(f)):
        f[i]["pelvis_z_cm"] = j[i, 0, 2] * 100
    r["event31_L_cm"] = inst[31, 0]
    r["event65_Rtoe_cm"] = 100 * norm(j[66, 8, :2] - j[65, 8, :2])
    r["event79_L_cm"] = inst[79, 0]
    r["event81_L_cm"] = inst[81, 0]
    return r, f


def get_summary(arm, series, **kwargs):
    keys = [
        k
        for k, v in series[0].items()
        if k not in ["arm", "seed", "replay", "n"] and not isinstance(v, str)
    ]
    return dict(
        arm=arm, **kwargs, n=len(series), **{k: np.nanmean([float(q[k]) for q in series]) for k in keys}
    )


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
