from compare import sim
from metrics import path
import numpy as np, sys
from scipy.spatial.transform import Rotation as R
from score import norm, project, geo, here


def bench(a, s, n):
    r, fr = sim(a, s, n)
    r = {
        k: r[k]
        for k in "arm seed replay checkpoint start_body_cm start_px10 pre_body_cm pre_px10 walk_ankle_px early_timing_errors interact_hip_cm post_hip_cm stand_n lift_n lift_height_cm end_chair_cm final_clearance_cm pelvis_min_cm fall completed_lift_return L_first_air L_last_air R_first_air R_last_air".split()
    }
    d = path(a, s, n)
    traj = np.load(d / "trajectory.npz")
    j = traj["human_joint_positions"].astype(float)
    ids = [3, 4, 7, 8]
    q = (
        R.from_quat(traj["human_joint_rotations"][:, ids].reshape(-1, 4))
        .as_matrix()
        .reshape(-1, 4, 3, 3)
    )
    c = (j[:, ids, None] + geo["corners"] @ q.swapaxes(-1, -2)).reshape(-1, 2, 16, 3)
    df = np.maximum(c[1:, ..., 2], c[:-1, ..., 2])
    z = df.min(-1)
    low = z < 0.015
    load = np.load(d / "measurements.npz")["foot_load_z_N"]
    sup = low & (np.minimum(load[:-1], load[1:]) > 50)
    ds = 100 * norm(np.diff(c[..., :2], axis=0))
    step = np.where(df <= z[..., None] + 0.008, ds, np.inf).min(-1)
    for k, b in enumerate("LR"):
        for t in range(303):
            fr[t][b + "_near"] = int(low[t, k])
            fr[t][b + "_foot_disp_cm"] = step[t, k]
            assert bool(fr[t][b + "_loaded"]) == sup[t, k]
    for name, i, h in [
        ("start", 29, 34),
        ("walk", 30, 69),
        ("grip", 77, 90),
        ("raise", 90, 160),
        ("high", 160, 195),
        ("lower", 195, 265),
        ("back", 265, 303),
        ("whole", 0, 303),
    ]:
        for label, mask in [("near", low), ("load", sup)]:
            v = np.where(mask[i:h], step[i:h], 0)
            pre = name + "_" + label
            r.update(
                {
                    pre + "_peak": v.max(),
                    pre + "_sum": v.sum(),
                    pre + "_frame": np.argmax(v) // 2 + i,
                    pre + "_count": int(mask[i:h].sum()),
                    pre + "_over2": int((v > 2).sum()),
                }
            )
    for i, h in [(30, 32), (45, 47), (86, 88), (155, 157)]:
        r["ankle" + str(i)] = 100 * norm(j[h, 3, :2] - j[i, 3, :2])
        r["toe" + str(i)] = 100 * norm(j[h, 4, :2] - j[i, 4, :2])
        r["px" + str(i)] = norm(project(j[:, [3]])[h, 0] - project(j[:, [3]])[i, 0])
    for k in range(2):
        p = j[70:266, 3 + 4 * k, :2]
        r["LR"[k] + "_drift_cm"] = 100 * norm(p - np.median(p[:4], 0)).max()
    return r, fr


cols = "completed_lift_return lift_n start_body_cm pre_body_cm walk_ankle_px early_timing_errors start_near_peak walk_near_peak walk_load_peak grip_load_peak raise_load_peak high_load_peak lower_load_peak back_load_peak whole_load_sum interact_hip_cm post_hip_cm".split()
if __name__ == "__main__":
    print(*cols)
    for a in sys.argv[1:]:
        for i in sorted(here.glob(a + "_??_r?")):
            if (i / "eval/guided/forward/metrics.json").exists():
                g, s, n = i.name.split("_")
                r, _ = bench(g, int(s), int(n[1:]))
                print(i.name, *(round(r[k], 2) for k in cols))
