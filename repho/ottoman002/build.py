import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d as gf
from human import off, N, t, par, fk, norm, unit, smooth, mix, box, dims
from scipy.optimize import brentq


def clip(x):
    return np.clip(x, 0, 1)


def cubic(x):
    u = clip(x)
    return u * u * (3 - 2 * u)


def ramp(i, j):
    return cubic((t - i) / (j - i))


def move(source, dest):
    a = unit(source)
    b = unit(dest)
    return R.from_quat(np.c_[np.cross(a, b), 1 + (a * b).sum(1)])


corn = np.load("geometry.npz")["corners"][:, ::2]


# 0 flat support, 1 unloading / forefoot pivot, 2 swing, 3 landing.
def target(k, c, variant):
    i = 3 + k * 4
    a, b = corn[2 * k : 2 * k + 2]

    def base(p):
        return R.from_euler("y", p).apply(a)[:, 2].min()

    def fun(p):
        return R.from_euler("y", p).apply(off[i + 1])[2] + b[0, 2] - base(p)

    pitch = brentq(fun, -0.25, 0.0)
    poses = np.array(
        [[0.62, 1.09, -98], [0.214, 0.615, -76], [0.49, 1.07, -112], [0.722, 1.414, -104]]
        if k == 0
        else [[0.38, 1.164, -128], [-0.134, 0.604, -109], [0.469, 1.377, -136]]
    )
    if variant == "A":
        poses[1] = [0.204, 0.57, -76] if k == 0 else [-0.109, 0.577, -109]
    coords = np.tile(poses[0], (N, 1))
    mode = np.zeros(N, dtype=np.int64)
    seg = mode.copy()
    pivot = np.zeros(N)
    clear = np.zeros(N)
    events = (
        [(27, 31, 43, 47), (225, 229, 241, 245), (265, 269, 281, 286)]
        if k == 0
        else [(42, 46, 60, 64), (242, 246, 261, 266)]
    )
    for n, (l, o, d, e) in enumerate(events):
        mode[l:o] = 1
        mode[o:d] = 2
        mode[d:e] = 3
        seg[d:] = n + 1
        f = clip((t - o + 1) / (d - o + 1))
        u = cubic(f)
        coords += u[:, None] * (poses[n + 1] - poses[n])
        h = c.get("lift", [0.099, 0.122, 0.088, 0.108, 0.078])[k + n * 2]
        clear += h * (4 * f * (1 - f)) ** 1.26
        sign = 1 if n == 0 else -1
        pivot += sign * (
            c.get("push", [0.25, 0.46, 0.15, 0.17, 0.12])[k + n * 2] * ramp(l, o) * (1 - ramp(o, o + 6))
            - 0.095 * ramp(d - 6, d) * (1 - ramp(d, e))
        )
    yaw = R.from_euler("z", coords[:, 2:3], degrees=True)
    # Rotate around planted toe tip or heel. Recover the exact lowest collision height.
    initial = R.from_euler("y", pitch)
    h0 = -base(pitch)
    tip = initial.apply(off[i + 1]) + b[[2, 3]].mean(0)
    heel = initial.apply(a[:2].mean(0))
    fix = np.where((pivot > 0)[:, None], tip, heel)
    rot = R.from_euler("y", pivot[:, None])
    corr = fix - rot.apply(fix)
    ankle = np.c_[coords[:, :2], np.full(N, h0)] + yaw.apply(corr)
    ankle[:, 2] += clear
    qa = yaw * rot * initial
    qt = yaw * rot
    pts = np.concatenate(
        (
            qa.apply(off[i + 1])[:, None] + b @ qt.as_matrix().transpose(0, 2, 1),
            a @ qa.as_matrix().transpose(0, 2, 1),
        ),
        axis=1,
    )
    ankle[:, 2] = clear - pts[:, :, 2].min(1)
    return ankle, qa, qt, mode, seg, clear


def solve(c, variant):
    b = np.load("body002.npz")
    loc = [smooth(R.from_rotvec(v), 1.35) for v in b["l"].transpose(1, 0, 2)]
    root = gf(b["x"][:, 0], 1.6, axis=0)
    root[:, 2] += np.clip(gf(0.093 - b["x"][:, [3, 7], 2].min(1), 3), -0.042, 0.085)
    # Keep shoulders within arm reach of the side panels
    leave = {"A": (207, 222), "B": (207, 222), "C": (199, 215), "D": (195, 211)}
    grip = ramp(73, 90) * (1 - ramp(*leave[variant]))
    if variant == "A":
        root[:, 1] -= grip * 0.032
    else:
        root[:, 1] -= grip * 0.026
        root[:, 1] -= 0.112 * ramp(38, 59) * (1 - ramp(69, 82))
        root[:, 0] -= 0.041 * ramp(32, 55) * (1 - ramp(66, 80))
        root[:, 1] += 0.017 * ramp(87, 98) * (1 - ramp(112, 121))
        root[:, 2] -= 0.041 * ramp(79, 92) * (1 - ramp(110, 125)) + 0.04 * ramp(174, 193) * (
            1 - ramp(211, 220)
        )
        root = gf(root, 2.1, axis=0)
    orig, r = fk(root, loc)
    goals = [target(k, c, variant) for k in (0, 1)]
    hipdelta = np.zeros((N, 3))
    # Permit moderate motion of the pelvis to keep the hip to ankle distance reachable.
    cap = np.ones(N) * 1.2
    for k, (ank, *_) in enumerate(goals):
        h = k * 4 + 1
        delta = orig[:, h] - ank
        radius = norm(off[h + 1]) + norm(off[h + 2]) - 0.003
        room = np.sqrt(np.maximum(0.01, radius**2 - norm(delta[:, :2]) ** 2))
        cap = np.minimum(cap, room - delta[:, 2])
    cap = np.minimum(0, cap)
    for _ in range(3):
        cap = np.minimum(cap, gf(cap, 1.25))
    hipdelta[:, 2] = cap
    x = orig.copy() + hipdelta[:, None]
    rot = r.copy()

    def limb(h, dest, weight, leg):
        start = x[:, h]
        v = dest - start
        l1, l2 = norm(off[h + 1]), norm(off[h + 2])
        axis = unit(v)
        length = np.clip(norm(v), abs(l1 - l2) + 0.001, l1 + l2 - 0.00045)
        line = (length**2 + l1**2 - l2**2) / (2 * length)
        depth = np.sqrt(np.maximum(l1 * l1 - line * line, 0))
        # Preserve the flexion plane of the original leg/arm, regularize near extension.
        long = unit(orig[:, h + 2] - orig[:, h])
        elbow = orig[:, h + 1] - orig[:, h]
        pole = elbow - long * (elbow * long).sum(1)[:, None]
        if leg:
            front = r[0].apply([1.0, 0.0, 0.0])
            pole = gf(pole, 1.5, axis=0) + front * 0.079
        else:
            pole = gf(pole, 1.0, axis=0) + np.array([0.0, 0.0, -0.012])
        pole = unit(pole - axis * (axis * pole).sum(1)[:, None])
        joint = start + line[:, None] * axis + depth[:, None] * pole
        end = start + length[:, None] * axis
        for i, vec in [(h, joint - start), (h + 1, end - joint)]:
            dif = move(orig[:, i + 1] - orig[:, i], vec)
            rot[i] = R.from_rotvec(dif.as_rotvec() * weight[:, None]) * r[i]
            x[:, i + 1] = x[:, i] + rot[i].apply(off[i + 1])

    mode = np.stack([g[3] for g in goals], 1)
    seg = np.stack([g[4] for g in goals], 1)
    for k, (ank, qa, qt, *_) in enumerate(goals):
        h = k * 4 + 1
        limb(h, ank, np.ones(N), True)
        assert norm(x[:, h + 2] - ank).max() < 1.0e-5
        rot[h + 2] = qa
        rot[h + 3] = qt
    rb = R.from_matrix(box[:, :3, :3])
    center = box[:, :3, 3]
    for h, s in [(15, 1), (34, -1)]:
        if variant in ("A", "B"):
            y, z = (0.174, -0.077) if variant == "A" else (0.188, -0.069)
            dest = center + rb.apply([s * (dims[0] / 2 + 0.029), y, z])
            limb(h, dest, grip, False)
        else:
            width = 0.029 + (0.064 * ramp(194, 206) if variant == "C" else 0.103 * ramp(188, 200))
            dest = center + rb.apply(
                np.stack(
                    (
                        s * (dims[0] / 2 + width),
                        0.178 - 0.065 * ramp(101, 124) * (1 - ramp(181, 199)) - 0.022 * ramp(78, 92),
                        np.full(N, -0.082),
                    ),
                    1,
                )
            )
            if variant == "C":
                limb(h, dest, grip, False)
            else:
                dest[:, 1] += 0.05 * ramp(192, 204)
                # Keep the fingers outside the side surfaces as the wrists rise
                release = ramp(197, 209) * (1 - ramp(214, 225))
                dest += (orig[:, h + 2] - dest) * release[:, None]
                dest[:, 0] += s * 0.076 * release
                limb(h, dest, np.maximum(grip, release), False)
        palm = R.from_matrix([[0, 0, s], [-1, 0, 0], [0, -s, 0]])
        rot[h + 2] = mix(rot[h + 2], rb * palm, grip if variant == "A" else grip * 0.84)
        for j in [h + 3, h + 6, h + 9, h + 12]:
            loc[j] = R.from_rotvec(np.c_[-s * (0.085 + 0.78 * grip), np.zeros((N, 2))])
            loc[j + 1] = R.from_rotvec(np.c_[-s * 0.19 * grip, np.zeros((N, 2))])
        print(
            "grasp distance cm",
            np.percentile(norm(x[87:213, h + 2] - dest[87:213]) * 100, [50, 95, 100]),
        )
    for i in (1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 34, 35, 36):
        loc[i] = rot[par[i]].inv() * rot[i]
    x, q = fk(x[:, 0], loc)
    data = np.zeros((N, 591), np.float32)
    data[:, :3] = x[:, 0]
    data[:, 3:7] = q[0].as_quat()
    data[:, 9:162] = np.concatenate([v.as_rotvec() for v in loc[1:]], axis=1)
    data[:, 162:318] = x.reshape(N, -1)
    data[:, 318:321] = center
    data[:, 321:325] = rb.as_quat()
    contact = (t >= 88) & (t < 216)
    data[:, 330] = contact
    for k, w in enumerate([17, 36]):
        data[:, 331 + 3 + 4 * k : 331 + 5 + 4 * k] = np.select(
            [mode[:, k] == 0, mode[:, k] == 2], [1, -1], 0.0
        )[:, None]
        data[:, 331 + w : 331 + w + 16] = contact[:, None]
    data[:, 383:] = np.concatenate([v.as_quat() for v in q], axis=1)
    print(
        "z correction",
        hipdelta[:, 2].min(),
        "max pose step",
        np.max(abs(np.diff(data[:, 9:162], axis=0))),
        "max root step",
        norm(np.diff(x[:, 0], axis=0)).max(),
    )
    assert np.isfinite(data).all()
    suffix = "" if variant == "A" else variant
    np.save(f"target{suffix}.npy", np.pad(data, ((18, 0), (0, 0)), mode="edge"))
    np.savez(f"states{suffix}.npz", mode=mode, seg=seg, raw=b["x"], obj=box, corners=corn)


if __name__ == "__main__":
    for variant in "ABCD":
        solve({}, variant)
