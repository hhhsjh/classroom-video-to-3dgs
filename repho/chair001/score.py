"""Recompute all scene and ground diagnostics from the exported forward rollouts."""

import numpy as np, json, csv
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import median_filter

here = Path(__file__).resolve().parent
obs = np.load(here / "room_observations.npz")
geo = np.load(here / "geometry.npz")
labels = json.loads((here / "chair_pixel_labels.json").read_text(encoding="utf-8-sig"))
land = np.load(here / "land.npy")
phone = obs["openpose25_xyc"]
cam = obs["camera_to_gym_cv"]
K = obs["K"]
mount = obs["actor_from_chair_mesh"]
chair_goal = (obs["chair_actor_to_gym"] @ mount)[:, :3, 3]
assert np.allclose(obs["room_from_gym"] @ obs["camera_to_gym_cv"], obs["camera_to_room_cv"])
assert np.allclose(obs["hip_mid_gym_m"], obs["smplh22_gym_m"][:, [1, 2]].mean(1))
assert np.allclose(obs["ankle_lr_gym_m"], obs["smplh22_gym_m"][:, [7, 8]])
arms = ["base", "feet", "sonic", "scene", "combined", "guided", "transfer", "refonly"]
windows = dict(
    all=(0, 303), walk=(30, 69), pre=(0, 77), edge=(70, 90), interact=(78, 265), post=(266, 303)
)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def project(x):
    v = (x - cam[:, None, :3, 3]) @ cam[:, :3, :3] @ K.T
    assert v[..., 2].min() > 0
    return v[..., :2] / v[..., 2:]


def measure(arm, seed, replay, d):
    a = np.load(d / "trajectory.npz", allow_pickle=False)
    m = np.load(d / "measurements.npz", allow_pickle=False)
    assert np.array_equal(a["frame"], np.arange(304)) and np.array_equal(
        a["simulation_step"], obs["simstep_forward"]
    )
    assert np.unique(a["rollout_id"]).size == 1
    assert all(np.isfinite(x).all() for x in [*a.values(), *m.values()])
    j = a["human_joint_positions"].astype(float)
    f = a["human_contact_forces"].astype(float)
    obj = a["object_state"]
    ids = [3, 4, 7, 8]
    load = f[:, ids, 2].reshape(-1, 2, 2).sum(-1)
    assert np.allclose(load, m["foot_load_z_N"], atol=0.001)
    rot = (
        R.from_quat(a["human_joint_rotations"][:, ids].reshape(-1, 4)).as_matrix().reshape(-1, 4, 3, 3)
    )
    feet = (j[:, ids, None] + geo["corners"] @ rot.swapaxes(-1, -2)).reshape(-1, 2, 16, 3)
    z = np.maximum(feet[1:, :, :, 2], feet[:-1, :, :, 2])
    near = z <= z.min(2, keepdims=True) + 0.008
    dist = 100 * norm(np.diff(feet[:, :, :, :2], axis=0))
    sole = np.where(near, dist, np.inf).min(2)
    loaded = (np.minimum(load[1:], load[:-1]) > 50) & (z.min(2) < 0.015)
    ankle = 100 * norm(np.diff(j[:, [3, 7], :2], axis=0))
    fly = median_filter(((load < 20) & (feet[:, :, :, 2].min(2) > 0.005)).astype(int), size=(3, 1)) > 0
    expected = np.zeros((304, 2), bool)
    expected[33:50, 0] = True
    expected[51:69, 1] = True
    r = R.from_quat(obj[:, 3:7])
    chair = obj[:, :3] + r.apply(mount[:3, 3])
    landmarks = land @ (r.as_matrix() @ mount[:3, :3]).transpose(0, 2, 1) + chair[:, None]
    chairuv = project(landmarks)
    errs = []
    for i in labels["validation_frames"]:
        target = np.array([v if v else [np.nan, np.nan] for v in labels["pixels"][str(i)]])
        errs.extend(norm(chairuv[i] - target))
    clearance = m["chair_clearance_m"]
    hands = m["hand_surface_m"].max(1) < 0.08
    force = np.stack([norm(f[:, i : i + 16]).sum(1) > 5 for i in [17, 36]], 1).all(1)
    lifted = hands & force & (clearance > 0.08)
    h = j[:, [1, 5]].mean(1) - obs["hip_mid_gym_m"]
    ca = chair - chair_goal
    an = j[:, [3, 7]] - obs["ankle_lr_gym_m"]
    uv = project(j)
    du = uv[:, [3, 7]] - phone[:, [14, 11], :2]
    hu = uv[:, [1, 5]].mean(1) - phone[:, [12, 9], :2].mean(1)
    data = dict(
        hip_cm=100 * norm(h[:, :2]),
        ankle_cm=100 * norm(an[:, :, :2]),
        chair_cm=100 * norm(ca[:, :2]),
        relative_cm=100 * norm((h - ca)[:, :2]),
        ankle_px=norm(du),
        hip_px=norm(hu),
        relankle_px=norm(du - hu[:, None]),
    )
    key = dict(arm=arm, seed=seed, replay=replay)
    out = dict(
        **key,
        checkpoint=(d / "checkpoint.sha256").read_text().split()[0],
        lift_n=int(lifted[150:196].sum()),
        lift_height_cm=100 * np.median(clearance[150:196]),
        final_clearance_cm=100 * np.median(clearance[-30:]),
        chair_val_px=np.nanmedian(errs),
        early_timing_errors=int((fly[30:70] != expected[30:70]).sum()),
        left79_cm=ankle[79, 0],
        right289_cm=ankle[289, 1],
        end_hip_cm=data["hip_cm"][-1],
        start_hip_cm=data["hip_cm"][0],
        hip80_cm=data["hip_cm"][80],
        hip290_cm=data["hip_cm"][290],
        end_chair_cm=data["chair_cm"][-1],
        first_chair_cm=data["chair_cm"][0],
    )
    for name, (lo, hi) in windows.items():
        for k, v in data.items():
            out[name + "_" + k] = np.median(v[lo : hi + 1])
        keep = loaded[lo:hi]
        sub = sole[lo:hi][keep]
        if not len(sub):
            out.update(
                {
                    name + "_" + k: v
                    for k, v in dict(
                        slip_peak_cm=np.nan,
                        peak_frame=-1,
                        peak_foot="none",
                        loaded_n=0,
                        slip_sum_cm=np.nan,
                        slip_avg_cm=np.nan,
                        over3=0,
                        ankle_peak_cm=ankle[lo:hi].max(),
                        acc95=np.percentile(
                            100 * norm(np.diff(j[lo : hi + 1, [3, 7], :2], n=2, axis=0)), 95
                        ),
                    ).items()
                }
            )
            continue
        p = np.where(keep, sole[lo:hi], -1)
        i, k = np.unravel_index(p.argmax(), p.shape)
        out.update(
            {
                name + "_" + k2: v
                for k2, v in dict(
                    slip_peak_cm=sub.max(),
                    peak_frame=i + lo,
                    peak_foot="LR"[k],
                    loaded_n=len(sub),
                    slip_sum_cm=sub.sum(),
                    slip_avg_cm=sub.mean(),
                    over3=int((sub > 3).sum()),
                    ankle_peak_cm=ankle[lo:hi].max(),
                    acc95=np.percentile(
                        100 * norm(np.diff(j[lo : hi + 1, [3, 7], :2], n=2, axis=0)), 95
                    ),
                ).items()
            }
        )
    frames = []
    for i in range(304):
        rec = dict(
            **key,
            frame=i,
            usd_tick=obs["usd_timecode"][i],
            **{k: np.mean(v[i]) for k, v in data.items()},
        )
        rec["lift_proxy"] = int(lifted[i])
        rec["clearance_cm"] = 100 * clearance[i]
        for k, side in enumerate("LR"):
            rec[side + "_load_N"] = load[i, k]
            rec[side + "_air"] = int(fly[i, k])
            if i < 303:
                rec[side + "_loaded"] = int(loaded[i, k])
                rec[side + "_sole_cm"] = sole[i, k]
                rec[side + "_ankle_cm"] = ankle[i, k]
        frames.append(rec)
    return out, frames


def write(name, rows):
    with (here / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (np.floating, float)) else v
                    for k, v in r.items()
                }
            )
