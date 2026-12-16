import numpy as np, os, json
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from human import N, t, project, p, norm, box, dims
from check import clearance
import sys, csv


def allstats(name, show=False):
    d = np.load(name + "_roll.npz")
    raw = np.load("body002.npz")
    b = np.load("targetB.npy")[18:]
    mode = np.load("statesB.npz")["mode"]
    x = d["x"]
    o = d["obj"]
    q = d["q"]
    assert x.shape == (295, 52, 3) and np.isfinite(x).all() and np.isfinite(o).all()
    c = clearance(o)
    ref = clearance(b[:, 318:325])
    idx = [3, 4, 7, 8]
    ws = [17, 36]
    geo = np.load("geometry.npz")["corners"][:, ::2]

    def pads(x, q):
        rot = R.from_quat(q[:, idx].reshape(-1, 4)).as_matrix().reshape(N, 4, 3, 3)
        return (x[:, idx, None, :] + geo[None] @ rot.transpose(0, 1, 3, 2)).reshape(N, 2, 8, 3)

    pts = pads(x, q)
    floor = pts[..., 2].min(2)
    force = d["force"][:, idx, 2].reshape(N, 2, 2).sum(2)
    h = np.maximum(pts[:-1, ..., 2], pts[1:, ..., 2])
    low = h.min(2)
    mv = norm(np.diff(pts[..., :2], axis=0)) * 100
    near = np.where(h <= low[:, :, None] + 0.008, mv, np.inf).min(2)
    grounded = (low < 0.015) & (np.minimum(force[:-1], force[1:]) > 50)
    slip = np.where(grounded, near, np.nan)
    lowstep = np.where(low < 0.015, near, np.nan)
    speed = norm(np.diff(x[:, [3, 7], :2], axis=0)) * 100
    footerr = norm(x[:, [3, 7]] - b[:, 162:318].reshape(N, 52, 3)[:, [3, 7]]) * 100
    xy = norm(x[:, 0, :2] - raw["x"][:, 0, :2]) * 100
    pix = project(x[:, [3, 7]])
    kp = p["kp"][:, [15, 16]]
    err = np.where(kp[:, :, 2] > 0.5, norm(pix - kp[:, :, :2]), np.nan)
    bodyerr = np.where(kp[:, :, 2] > 0.5, norm(project(raw["x"][:, [3, 7]]) - kp[:, :, :2]), np.nan)
    eobj = norm(o[:, :3] - box[:, :3, 3]) * 100
    rot = R.from_quat(o[:, 3:7])
    local = (x[:, [17, 36]] - o[:, None, :3]) @ rot.as_matrix()
    gap = norm(np.maximum(np.abs(local) - dims / 2, 0)) * 100
    hands = np.stack([norm(d["force"][:, i : i + 16]).max(1) for i in ws], 1)
    both = (hands > 1).all(1)
    ad = norm((rot.inv() * R.from_matrix(box[:, :3, :3])).as_rotvec()) * 180 / np.pi

    def lift(q):
        a = np.where(q > 0.03)[0]
        return (
            [int(a[0]), int(q.argmax()), int(a[-1]), len(a), round(float(q.max() * 100), 2)]
            if len(a)
            else []
        )

    info = {
        "active_runs": [
            [int(v[0]), int(v[-1])]
            for v in np.split(
                np.where(c > 0.03)[0], np.where(np.diff(np.where(c > 0.03)[0]) > 1)[0] + 1
            )
            if len(v)
        ],
        "angle165_190": ad[165:191].max(),
        "ref_lift": lift(ref),
        "lift": lift(c),
        "obj_final_xy_cm": norm(o[-1, :2] - box[-1, :2, 3]) * 100,
        "obj_final_orientation_deg": ad[-1],
        "obj_peakangle_deg": ad[c.argmax()],
        "obj_medianAngle_deg": np.median(ad[109:191]),
        "obj_path_mae_cm": eobj.mean(),
        "bilateral_force_frames": int(both[c > 0.03].sum()),
        "air_frames": int((c > 0.03).sum()),
        "min_ground_cm": floor.min() * 100,
        "f0ankle_px": err[0].tolist(),
        "f0root_cm": xy[0],
        "wrist_air_gap_cm": np.percentile(gap[c > 0.03], [50, 95]).tolist() if (c > 0.03).any() else [],
    }
    for label, i, j in [("pre", 0, 88), ("interact", 88, 216), ("lifted", 109, 191), ("post", 216, N)]:
        v = slip[i : j - 1]
        ix = np.unravel_index(np.nanargmax(v), v.shape) if np.isfinite(v).any() else (0, 0)
        lo = lowstep[i : j - 1]
        imax = np.unravel_index(np.nanargmax(lo), lo.shape) if np.isfinite(lo).any() else (0, 0)
        info[label] = {
            "near_max": np.nanmax(lo),
            "near_p95": np.nanpercentile(lo, 95),
            "near_at": [i + int(imax[0]), "LR"[imax[1]]],
            "near_gt2": int((lo > 2).sum()),
            "root_xy_cm": xy[i:j].mean(),
            "ankle_target_cm": footerr[i:j].mean(),
            "detected_ankle_px": np.nanmedian(err[i:j]),
            "body_ankle_px": np.nanmedian(bodyerr[i:j]),
            "ankle_visible": int(np.isfinite(err[i:j]).sum()),
            "ground_pairs": int(np.isfinite(v).sum()),
            "slip_med_cm": np.nanmedian(v),
            "slip_p95_cm": np.nanpercentile(v, 95),
            "slip_max_cm": v[ix],
            "slip_worst_at": [i + int(ix[0]), "LR"[ix[1]]],
            "slip_gt2cm": int((v > 2).sum()),
            "ankle_stepmax_cm": speed[i : j - 1].max(),
            "obj_cm": eobj[i:j].mean(),
        }
    if show:
        for i in [
            0,
            21,
            30,
            38,
            44,
            50,
            58,
            63,
            72,
            80,
            95,
            110,
            130,
            146,
            174,
            193,
            215,
            226,
            235,
            242,
            250,
            260,
            270,
            280,
            294,
        ]:
            print(
                i,
                "floor",
                np.round(100 * floor[i], 1),
                "load",
                np.rint(force[i]).astype(int),
                "ankerr",
                np.rint(footerr[i]).astype(int),
                "hands",
                np.rint(hands[i]).astype(int),
                "cl",
                round(100 * c[i], 1),
            )
    times = np.load("timestamps.npy")
    with open(name + "_frames.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "frame,t_s,phase,left_label,right_label,left_height_cm,right_height_cm,left_Fz_N,right_Fz_N,L_slip_to_next_cm,R_slip_to_next_cm,L_low_to_next_cm,R_low_to_next_cm,L_ankle_px,R_ankle_px,root_error_xy_cm,ottoman_ref_clear_cm,ottoman_sim_clear_cm,center_error_cm,angle_error_deg,left_max_hand_force_N,right_max_hand_force_N".split(
                ","
            )
        )
        for i in t:
            w.writerow(
                [
                    i,
                    times[i],
                    np.digitize(i, [88, 216]),
                    *mode[i],
                    *(floor[i] * 100),
                    *force[i],
                    *(slip[i] if i < N - 1 else ["", ""]),
                    *(lowstep[i] if i < N - 1 else ["", ""]),
                    *err[i],
                    xy[i],
                    100 * ref[i],
                    100 * c[i],
                    eobj[i],
                    ad[i],
                    *hands[i],
                ]
            )
    Path(name + "_stats.json").write_text(json.dumps(info, indent=2, default=float))
    return info


if __name__ == "__main__":
    for n in sys.argv[1:]:
        info = allstats(n, "--detail" in os.environ)
        print(
            n,
            info["lift"],
            "final",
            round(info["obj_final_xy_cm"], 1),
            "bilateral",
            info["bilateral_force_frames"],
            "/",
            info["air_frames"],
        )
        for k in ["pre", "interact", "lifted", "post"]:
            m = info[k]
            print(
                k,
                np.round(
                    [
                        m[f]
                        for f in [
                            "root_xy_cm",
                            "ankle_target_cm",
                            "detected_ankle_px",
                            "slip_med_cm",
                            "slip_p95_cm",
                            "slip_max_cm",
                            "slip_gt2cm",
                            "ankle_stepmax_cm",
                        ]
                    ],
                    2,
                ),
                m["slip_worst_at"],
            )
