"""Retarget synchronized observations and a contact plan to the 52-link RePHO skeleton."""

from xml.etree import ElementTree
import numpy as np
from scipy.optimize import brentq
from scipy.ndimage import maximum_filter1d
from scipy.spatial.transform import Rotation as R
from repho.geometry import boxes
from .observations import norm, smooth, unit
from .plan import validate

PRE = 18


def ease(u):
    v = np.clip(u, 0, 1)
    return v * v * (3 - 2 * v)


def basis(direction, normal):
    x = unit(direction)
    z = unit(np.cross(x, normal))
    return np.stack([x, np.cross(z, x), z], axis=-1)


def foot_path(n, plan, yaw, offset, corners):
    mode = np.zeros((n, 2), np.int8)
    seg = np.zeros((n, 2), np.int32)
    feet = np.zeros((n, 2, 3))
    feet[:, :, :2] = plan["initial"]
    angles = np.full((n, 2), yaw[0])
    for step in plan["steps"]:
        k, l, h = step["foot"], step["off"], step["down"]
        u = np.clip((np.arange(l, n) - l) / (h - l), 0, 1)
        feet[l:, k, :2] += ease(u[:, None]) * (step["xy"] - feet[l, k, :2])
        feet[l:, k, 2] += step["lift"] * np.sin(np.pi * u) ** 2
        angles[l:, k] += ease(u) * (yaw[h] - angles[l, k])
        mode[max(0, l - 3) : l, k] = 1
        mode[l:h, k] = 2
        mode[h : h + 3, k] = 3
        seg[h:, k] += 1
    orientations = {}
    for k, i in enumerate([3, 7]):
        ankle, toe = corners[2 * k : 2 * k + 2]

        def delta(a):
            r = R.from_euler("y", a)
            return r.apply(offset[i + 1])[2] + toe[:, 2].min() - r.apply(ankle)[:, 2].min()

        pitch = brentq(delta, -0.35, 0.35)
        flat = R.from_euler("z", angles[:, k][:, None])
        orientations[i] = flat * R.from_euler("y", pitch)
        orientations[i + 1] = flat
        feet[:, k, 2] -= R.from_euler("y", pitch).apply(ankle)[:, 2].min()
    return mode, seg, feet, orientations


def make_reference(z, p, xml):
    validate(p, z)
    corners = boxes(xml)[:, ::2]
    nodes = list(ElementTree.parse(xml).find(".//worldbody/body").iter("body"))
    par = [next((i for i, v in enumerate(nodes) if node in list(v)), -1) for node in nodes]
    offset = np.stack([np.fromstring(node.get("pos", "0 0 0"), sep=" ") for node in nodes])
    n = z.n
    t = np.arange(n)
    g, a, b, r = p["events"]
    grip = ease((t - g + 12) / 12) * ease((r + 12 - t) / 12)
    contact = (t >= g) & (t < r)
    side = np.array([*p["axis"], 0.0])
    near = np.array([-side[1], side[0], 0.0])
    rb = R.from_matrix(z.obj[:, :3, :3])
    center = z.obj[:, :3, 3]
    left = rb.apply(side)
    outward = rb.apply(near)
    yaw = np.unwrap(np.arctan2(left[:, 1], left[:, 0])) - np.pi / 2
    across = z.rel[:, 23, :2] - z.rel[:, 24, :2] + z.rel[:, 11, :2] - z.rel[:, 12, :2]
    diff = np.arctan2(across[:, 1], across[:, 0]) - np.pi / 2 - yaw
    yaw += smooth(np.clip(np.arctan2(np.sin(diff), np.cos(diff)), -0.8, 0.8) * (1 - grip), 5)
    level = R.from_euler("z", yaw[:, None])
    mode, seg, feet, foot_rot = foot_path(n, p, yaw, offset, corners)
    torso = z.rel[:, [11, 12]].mean(1)
    lean = np.arctan2(norm(torso[:, :2]), np.maximum(torso[:, 2], 0.03))
    wrist_height = center[:, 2] + p["grip_z"] * z.dims[2] / 2
    # Help reach low objects even when the trunk detector is occluded.
    crouch = ease((0.82 - wrist_height) / 0.67)
    lean = smooth(np.clip(np.maximum(lean, (0.34 + 1.02 * crouch) * grip) * p["lean"], 0.015, 1.49), 2)
    glob = {
        j: level * R.from_euler("y", (lean * w)[:, None])
        for j, w in [
            (0, 0.36),
            (9, 0.72),
            (10, 0.91),
            (11, 1.0),
            (12, 0.72),
            (13, 0.52),
            (14, 1.0),
            (15, 1.0),
            (33, 1.0),
            (34, 1.0),
        ]
    }
    x = np.zeros((n, 52, 3))
    root = x[:, 0]
    foot_center = smooth(feet[:, :, :2].mean(1), 3)
    obs_shift = (z.root[:, :2] - foot_center).clip(-0.075, 0.075)
    root[:, :2] = foot_center + obs_shift * (1 - grip[:, None]) * 0.45
    desired = center[:, :2] + outward[:, :2] * (
        abs(near) @ z.dims / 2 + 0.235 + 0.085 * crouch[:, None]
    )
    root[:, :2] += smooth((desired - foot_center).clip(-0.165, 0.165) * grip[:, None], 2)
    high = max(0.5, np.median(np.r_[z.root[:10, 2], z.root[-10:, 2]]))
    root[:, 2] = 0.90 * (z.root[:, 2] / high).clip(0.46, 1.02)
    root[:, 2] += grip * (0.89 - 0.474 * crouch - root[:, 2]) * 0.84
    width = abs(side) @ z.dims
    depth = abs(near) @ z.dims
    targets = [
        center
        + rb.apply(
            s * side * (width / 2 + p["hand_gap"])
            + near * (depth * p["grip_y"] / 2)
            + [0, 0, z.dims[2] * p["grip_z"] / 2]
        )
        for s in (1, -1)
    ]
    # Translate the trunk by the minimum amount required to reach both wrists.
    # Include a small extension reserve for smoothing and contact transitions.
    for _ in range(2):
        for target, i in zip(targets, (15, 34)):
            shoulder = root.copy()
            j = i
            while j:
                shoulder += glob[par[j]].apply(offset[j])
                j = par[j]
            length = norm(offset[i + 1]) + norm(offset[i + 2]) - 0.012
            delta = target - shoulder
            root += unit(delta) * np.maximum(norm(delta) - length, 0)[:, None] * grip[:, None]
    root[:, 2] = root[:, 2].clip(0.335, 0.96)
    # Project the pelvis into the intersection of reachable leg lengths.
    caps = []
    for k, i in enumerate([1, 5]):
        base = glob[0].apply(offset[i])
        horiz = norm(root[:, :2] + base[:, :2] - feet[:, k, :2])
        length = norm(offset[i + 1]) + norm(offset[i + 2]) - 0.005
        caps.append(feet[:, k, 2] - base[:, 2] + np.sqrt((length**2 - horiz**2).clip(0.01)))
    cap = np.minimum(*caps)
    root[:, 2] = np.minimum(smooth(np.minimum(root[:, 2], cap), 2), cap)
    root[:, :2] = smooth(root[:, :2], 1.7)

    def place(j):
        x[:, j] = x[:, par[j]] + glob[par[j]].apply(offset[j])

    def limb(i, dest, pole, rest):
        place(i)
        v = dest - x[:, i]
        d = unit(v)
        l1, l2 = map(norm, offset[i + 1 : i + 3])
        length = np.clip(norm(v), abs(l1 - l2) + 0.01, l1 + l2 - 0.002)
        line = (length**2 + l1 * l1 - l2 * l2) / (2 * length)
        flex = unit(pole - d * (d * pole).sum(1, keepdims=True))
        radius = np.sqrt((l1 * l1 - line**2).clip(0))[:, None]
        if i in (1, 5):
            # Swivel a flexed knee around the hip-to-foot line, preserving both bone lengths.
            tangent = np.cross(d, flex) * (-1 if i == 1 else 1)
            pivot = x[:, i] + d * line[:, None]
            angles = np.linspace(0, 1.22, 32)
            trial = pivot[:, None] + radius[:, None] * (
                flex[:, None] * np.cos(angles[:, None]) + tangent[:, None] * np.sin(angles[:, None])
            )
            local = (trial - center[:, None]) @ z.obj[:, :3, :3]
            margin = (np.abs(local) - z.dims / 2).max(-1)
            choice = np.argmin(np.maximum(0.060 - margin, 0) * 45 + angles, axis=1)
            theta = smooth(maximum_filter1d(angles[choice], size=7), 2.3)[:, None]
            flex = flex * np.cos(theta) + tangent * np.sin(theta)
        v1 = d * line[:, None] + flex * radius
        for j, vec in [(i, v1), (i + 1, d * length[:, None] - v1)]:
            glob[j] = R.from_matrix(basis(vec, flex) @ basis(offset[j + 1], rest).T)
            place(j + 1)

    glob.update(foot_rot)
    for k, i in enumerate([1, 5]):
        limb(i, feet[:, k], level.apply([1.0, 0.19 * (1 - 2 * k), 0]), [1, 0, 0])
        place(i + 3)
    for j in (9, 10, 11, 12, 13, 14, 33):
        place(j)
    for k, i in enumerate([15, 34]):
        s = 1 - 2 * k
        goal = targets[k]
        free = root + smooth(z.rel[:, 15 + k], 2)
        # Keep the arm outside the torso during occlusions.
        relative = level.inv().apply(free - root)
        relative[:, 1] = s * np.clip(s * relative[:, 1], 0.23, 0.55)
        free = root + level.apply(relative)
        wrist = free + (goal - free) * grip[:, None]
        wrist += left * (s * 0.05 * 4 * grip * (1 - grip))[:, None]
        local = rb.inv().apply(wrist - center)
        separation = width / 2 + p["hand_gap"] + 0.068 * (1 - grip)
        close = ease((depth / 2 + 0.24 - local @ near) / 0.20) * ease(
            (z.dims[2] / 2 + 0.31 - local[:, 2]) / 0.22
        )
        wrist += left * (s * close * (separation - s * (local @ side)).clip(0, 0.35))[:, None]
        limb(i, wrist, level.apply([-1, 0.65 * s, -0.35]), [-1, 0, 0])
        palm = (
            rb
            * R.from_euler("z", np.arctan2(side[1], side[0]))
            * R.from_matrix([[0, 0, s], [-1, 0, 0], [0, -s, 0]])
            * R.from_euler("x", s * 0.36)
        )
        forearm = glob[i + 1]
        glob[i + 2] = forearm * R.from_rotvec((forearm.inv() * palm).as_rotvec() * grip[:, None])
        for j in range(i + 3, i + 18):
            f = j - i - 3
            curl = [0.055 + 0.26 * grip, 0.09 * grip, 0 * grip][f % 3] if f < 12 else 0 * grip
            glob[j] = glob[par[j]] * R.from_euler("x", (-s * curl)[:, None])
            place(j)
    loc = [(glob[par[j]].inv() * glob[j]).as_rotvec() for j in range(1, 52)]
    data = np.zeros((n, 591), np.float32)
    data[:, :3] = root
    data[:, 3:7] = glob[0].as_quat()
    data[:, 9:162] = np.concatenate(loc, 1)
    data[:, 162:318] = x.reshape(n, -1)
    data[:, 318:321] = center
    data[:, 321:325] = rb.as_quat()
    data[:, 330] = contact
    for k, w in enumerate([17, 36]):
        data[:, 334 + 4 * k : 336 + 4 * k] = np.select([mode[:, k] == 0, mode[:, k] == 2], [1, -1], 0)[
            :, None
        ]
        data[:, 331 + w : 347 + w] = contact[:, None]
    data[:, 383:] = np.concatenate([glob[i].as_quat() for i in range(52)], 1)
    # Fill unobserved spine and finger channels with FK. Measured links use hip-relative observations.
    raw = x.copy()
    for j, m in [
        (1, 23),
        (5, 24),
        (2, 25),
        (6, 26),
        (3, 27),
        (7, 28),
        (4, 31),
        (8, 32),
        (15, 11),
        (34, 12),
        (16, 13),
        (35, 14),
        (17, 15),
        (36, 16),
    ]:
        raw[:, j] += (root + z.rel[:, m] - x[:, j]) * z.visibility[:, m, None] ** 2
    states = dict(
        mode=mode,
        seg=seg,
        raw=raw,
        obj=z.obj,
        corners=corners,
        events=np.array(p["events"]),
        dims=z.dims,
        grip=grip,
        source_times=z.source_times,
        times=z.times,
        feet=feet,
        hands=np.stack(targets, 1),
    )
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite reference")
    return np.pad(data, ((PRE, 0), (0, 0)), mode="edge"), states


def audit(data, states):
    y = data[PRE:]
    x = y[:, 162:318].reshape(-1, 52, 3)
    mode = states["mode"]
    ids = [3, 4, 7, 8]
    q = y[:, 383:].reshape(-1, 52, 4)[:, ids]
    rot = R.from_quat(q.reshape(-1, 4)).as_matrix().reshape(-1, 4, 3, 3)
    points = x[:, ids, None, :] + states["corners"][None] @ rot.swapaxes(-1, -2)
    still = (mode[1:] != 2) & (mode[:-1] != 2)
    drift = norm(np.diff(points, axis=0)).reshape(len(y) - 1, 2, 8)[still]
    g, a, b, r = states["events"]
    err = norm(x[:, [17, 36]] - states["hands"])
    # Joint centres only. Mesh contact and support forces require the physical rollout.
    local = (x - states["obj"][:, None, :3, 3]) @ states["obj"][:, :3, :3]
    depth = (states["dims"] / 2 - np.abs(local)).min(axis=-1)
    score = dict(
        knee_wrist_penetration_m=float(depth[:, [2, 6, 17, 36]].max(initial=0)),
        finger_penetration_m=float(depth[:, [*range(18, 33), *range(37, 52)]].max(initial=0)),
        stance_drift_m=float(drift.max(initial=0)),
        min_floor_m=float(points[..., 2].min()),
        ankle_max_m=float(norm(x[:, [3, 7]] - states["feet"]).max()),
        wrist_p95_m=float(np.percentile(err[g:r], 95)),
        carry_wrist_max_m=float(err[a:b].max()),
        root_speed_m_s=float(norm(np.diff(x[:, 0], axis=0)).max() * 30),
        max_joint_step_rad=float(np.abs(np.diff(y[:, 9:162], axis=0)).max()),
        carry_steps=sum(int(a <= j < b) for j in np.where((mode[1:] == 2) & (mode[:-1] != 2))[0] + 1),
    )
    score["cost"] = float(
        3 * score["wrist_p95_m"]
        + score["carry_wrist_max_m"]
        + 10 * score["ankle_max_m"]
        + score["knee_wrist_penetration_m"]
        + 0.5 * score["finger_penetration_m"]
        + 0.01 * score["root_speed_m_s"]
        + 0.025 * score["max_joint_step_rad"]
    )
    return score
