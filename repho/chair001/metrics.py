import numpy as np, sys
from scipy.spatial.transform import Rotation as R
from score import obs, here, norm, phone, project, measure

J = [0, 1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12, 14, 33, 13, 15, 34, 16, 35, 17, 36]
idx = [4, 5, 7, 8, 16, 17, 18, 19, 20, 21]
op = [13, 10, 14, 11, 5, 2, 6, 3, 7, 4]
sm = obs["smplh22_gym_m"]


def span(x):
    return np.degrees(np.arctan2(-(x[:, 16, 0] - x[:, 17, 0]), x[:, 16, 1] - x[:, 17, 1]))


def path(a, s, n):
    if a == "transfer":
        return (
            here
            / "previous"
            / ("transfer_" + str(s) + ("" if n == 1 else "_r" + str(n)))
            / "eval/guided/forward"
        )
    return here / (a + "_" + str(s) + "_r" + str(n)) / "eval/guided/forward"


def run(a, s, n):
    d = path(a, s, n)
    raw = np.load(d / "trajectory.npz")
    result, frames = measure(a, s, n, d)
    x = raw["human_joint_positions"][:, J].astype(float)
    yaw = abs((span(x) - span(sm) + 180) % 360 - 180)
    mp = norm(x - sm) * 100
    rel = norm((x - x[:, 0:1]) - (sm - sm[:, 0:1]))[:, 1:] * 100
    xy = project(x)
    px = norm(xy[:, idx] - phone[:, op, :2])
    px[phone[:, op, 2] < 0.45] = np.nan
    dx = 100 * norm(np.diff(x[:, [7, 8], :2], axis=0))
    step = norm(np.diff(xy[:, [7, 8]], axis=0))
    df = norm(np.diff(phone[:, [14, 11], :2], axis=0))
    q = raw["human_joint_rotations"][:, 13]
    M = np.load(here / "smpl_q.npz")["rot"]
    head = np.rad2deg((R.from_quat(q) * R.from_matrix(M[:, 15]).inv()).magnitude())

    def til(x):
        delta = x[:, 12] - x[:, 0]
        return np.rad2deg(np.arctan2(norm(delta[:, :2]), delta[:, 2]))

    pitch = abs(til(x) - til(sm))
    both = np.array([(r["L_load_N"] > 50 and r["R_load_N"] > 50) for r in frames])
    for i, r in enumerate(frames):
        r.update(
            body_cm=mp[i].mean(),
            pose_cm=rel[i].mean(),
            shoulder_deg=yaw[i],
            hand_cm=mp[i, 20:22].mean(),
            head_deg=head[i],
            lean_deg=pitch[i],
            px10=np.nanmean(px[i]),
            both=int(both[i]),
        )
        if i < 303:
            r.update(left_px=step[i, 0], right_px=step[i, 1], phone_L_px=df[i, 0], phone_R_px=df[i, 1])
        else:
            r.update(left_px="", right_px="", phone_L_px="", phone_R_px="")
    for key, l, h in [
        ("start", 0, 1),
        ("stand", 0, 30),
        ("move", 30, 70),
        ("near", 70, 78),
        ("pre", 0, 78),
    ]:
        for metric in ["body_cm", "pose_cm", "shoulder_deg", "hand_cm", "head_deg", "lean_deg", "px10"]:
            result[key + "_" + metric] = np.mean([r[metric] for r in frames[l:h]])
    result.update(
        stand_n=int(both[:30].sum()),
        max_stand=dx[:29].max(),
        left79_px=step[79, 0],
        left81_px=step[81, 0],
        right65_cm=dx[65, 1].item(),
        Lank_max_z_cm=x[30:55, 7, 2].max() * 100,
        Rank_max_z_cm=x[45:70, 8, 2].max() * 100,
    )
    return result, frames


sel = "start_body_cm start_pose_cm start_shoulder_deg start_head_deg start_hand_cm start_px10 stand_body_cm stand_n max_stand move_body_cm near_body_cm walk_ankle_px walk_slip_peak_cm edge_slip_peak_cm pre_body_cm pre_px10 early_timing_errors left79_px left81_px interact_hip_cm post_hip_cm lift_n".split()
if __name__ == "__main__":
    print(" ".join(sel))
    for key in sys.argv[1:]:
        a, s, n = key.split("_")
        res, fr = run(a, int(s), int(n.lstrip("r")))
        print(key, np.round([res[k] for k in sel], 2))
        for foot in ["L", "R"]:
            ids = [i for i, r in enumerate(fr[:91]) if r[foot + "_air"]]
            print(
                foot,
                ",".join(
                    str(g[0]) + "-" + str(g[-1])
                    for g in np.split(ids, np.where(np.diff(ids) != 1)[0] + 1)
                    if len(g)
                ),
            )
