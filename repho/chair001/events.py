import csv, numpy as np
from scipy.spatial.transform import Rotation as R
from score import geo, here, norm, project, phone, write


def read(k):
    return list(csv.DictReader(open(here / (k + ".csv"), encoding="utf-8-sig")))


def diagnose(g, s, n):
    from metrics import path

    traj = np.load(path(g, s, n) / "trajectory.npz")
    xyz = traj["human_joint_positions"].astype(float)
    ids = [3, 4, 7, 8]
    q = (
        R.from_quat(traj["human_joint_rotations"][:, ids].reshape(-1, 4))
        .as_matrix()
        .reshape(-1, 4, 3, 3)
    )
    c = (xyz[:, ids, None] + geo["corners"] @ q.swapaxes(-1, -2)).reshape(-1, 2, 16, 3)
    load = traj["human_contact_forces"][:, ids, 2].reshape(-1, 2, 2).sum(2)
    pix = project(xyz[:, [3, 7]])
    phone_foot = phone[:, [14, 11], :2]
    h = np.maximum(c[:-1, ..., 2], c[1:, ..., 2])
    z = h.min(-1)
    d = 100 * norm(np.diff(c[..., :2], axis=0))
    foot = np.where(h <= z[..., None] + 0.008, d, np.inf).min(-1)
    count = np.minimum(load[:-1], load[1:])
    records = []
    for key, l, m, loaded in [
        ("departure", 29, 34, False),
        ("walk_low", 30, 69, False),
        ("walk_loaded", 30, 69, True),
        ("grip", 77, 90, True),
        ("raise", 90, 160, True),
        ("high", 160, 195, True),
        ("lower", 195, 265, True),
        ("back", 265, 303, True),
    ]:
        inside = (z < 0.015) & ((count > 50) if loaded else True)
        vals = np.where(inside, foot, 0.0)[l:m]
        t, k = np.unravel_index(vals.argmax(), vals.shape)
        t += l
        conf = phone[t : t + 2, [14, 11][k], 2]
        records.append(
            dict(
                arm=g,
                seed=s,
                replay=n,
                window=key,
                frame=int(t),
                foot="LR"[k],
                move_cm=vals.max(),
                sim_px=norm(pix[t + 1, k] - pix[t, k]),
                phone_px=norm(phone_foot[t + 1, k] - phone_foot[t, k]),
                confidence=conf.min(),
                min_z0_mm=1000 * c[t, k, :, 2].min(),
                min_z1_mm=1000 * c[t + 1, k, :, 2].min(),
                F0_N=load[t, k],
                F1_N=load[t + 1, k],
                eligible_count=int(inside[l:m].sum()),
            )
        )
    return records


if __name__ == "__main__":
    summary = read("four_rollouts") + [r for r in read("step_rollouts") if r["arm"] != "walkPnew"]
    assert len(summary) == 45
    peaks = [p for r in summary for p in diagnose(r["arm"], int(r["seed"]), int(r["replay"]))]
    write("peak_events.csv", peaks)
    for p in peaks:
        if p["arm"] == "stepnew" and p["seed"] == 43 and p["replay"] == 1:
            print(
                p["window"],
                p["frame"],
                p["foot"],
                *[
                    round(p[k], 2)
                    for k in ["move_cm", "sim_px", "phone_px", "confidence", "F0_N", "F1_N"]
                ],
            )
