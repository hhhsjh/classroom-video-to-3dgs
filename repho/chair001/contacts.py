"""Offline support-constrained targets, never used to rewrite a physics rollout."""

from pathlib import Path
import numpy as np, json, sys, os
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d as gf
from scipy.optimize import brentq
from skeleton import par, off

root = Path(__file__).resolve().parent
os.chdir(root)
P = root / "walkP_input"
raw = np.load(P / "target.npy")
t = np.arange(304)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(1e-10, norm(x)[..., None])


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


def fk(z):
    x = np.empty((304, 52, 3))
    x[:, 0] = z[:, :3]
    m = [R.from_quat(z[:, 3:7])]
    for i, l in enumerate(z[:, 7:160].reshape(-1, 51, 3).transpose(1, 0, 2), 1):
        x[:, i] = x[:, par[i]] + m[par[i]].apply(off[i])
        m.append(m[par[i]] * R.from_rotvec(l))
    return x, m


corn = np.load("geometry.npz")["corners"][:, ::2]


# 0 flat support, 1 unloading / forefoot pivot, 2 swing, 3 landing.
def target(k, c):
    i = 3 + k * 4
    a, b = corn[2 * k : 2 * k + 2]

    def base(p):
        return R.from_euler("y", p).apply(a)[:, 2].min()

    def fun(p):
        return R.from_euler("y", p).apply(off[i + 1])[2] + b[0, 2] - base(p)

    pitch = brentq(fun, -0.25, 0.0)
    poses = np.array(
        [[-0.272, -0.195, 77], c["plant"][0], [-0.035, 0.125, 72]]
        if k == 0
        else [[-0.057, -0.257, 47], c["plant"][1], [0.151, 0.145, 40]]
    )
    coords = np.tile(poses[0], (304, 1))
    mode = np.zeros(304, dtype=np.int64)
    seg = np.zeros(304, dtype=np.int64)
    pivot = np.zeros(304)
    clear = np.zeros(304)
    events = (
        [(29, 33, 50, 54), (266, 271, 284, 288)] if k == 0 else [(45, 51, 69, 73), (282, 287, 300, 303)]
    )
    for n, (l, o, d, e) in enumerate(events):
        mode[l:o] = 1
        mode[o:d] = 2
        mode[d:e] = 3
        seg[d:] = n + 1
        f = clip((t - o + 1) / (d - o + 1))
        u = cubic(f)
        coords += u[:, None] * (poses[n + 1] - poses[n])
        h = c.get("lift", [0.122, 0.125, 0.07, 0.072])[k + n * 2]
        clear += h * (4 * f * (1 - f)) ** 1.26
        sign = 1 if n == 0 else -1
        pivot += sign * (
            c.get("push", [0.23, 0.51, 0.15, 0.17])[k + n * 2] * ramp(l, o) * (1 - ramp(o, o + 6))
            - 0.095 * ramp(d - 6, d) * (1 - ramp(d, e))
        )
    if "arc" in c and k == 1:
        mode[43:45] = 1
    yaw = R.from_euler("z", coords[:, 2:3], degrees=True)
    # Rotate around planted toe tip or heel. Recover the exact lowest collision height.
    initial = R.from_euler("y", pitch)
    h0 = -base(pitch)
    tip = initial.apply(off[i + 1]) + b[[2, 3]].mean(0)
    heel = initial.apply(a[:2].mean(0))
    fix = np.where((pivot > 0)[:, None], tip, heel)
    rot = R.from_euler("y", pivot[:, None])
    corr = fix - rot.apply(fix)
    ankle = np.c_[coords[:, :2], np.full(304, h0)] + yaw.apply(corr)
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
    if "swing" in c:
        # A planted toe lifts the trailing heel. Recover the knee flexion of the earlier swing prior.
        p = raw[18:, 313:469].reshape(304, 52, 3)[:, i]
        a0, a1, b0, b1 = (30, 37, 46, 51) if k == 0 else (45, 51, 63, 69)
        w = ramp(a0, a1) * (1 - ramp(b0, b1))
        xy = c["swing"][k]
        ankle[:, :2] += (p[:, :2] - ankle[:, :2]) * (w * xy)[:, None]
        ankle[:, 2] = np.maximum(ankle[:, 2], p[:, 2] * w + c["extra"][k] * w)
        if k == 1:
            ankle[:, 2] += c.get("trail", 0.04) * ramp(43, 49) * (1 - ramp(49, 56))
        else:
            ankle[:, 2] += c.get("land", 0.038) * ramp(41, 46) * (1 - ramp(46, 50))
    if "arc" in c:
        # Preserve the original orientation during the swing, and decelerate into a flat stance.
        a0, a1, b0, b1 = (30, 36, 46, 52) if k == 0 else (43, 49, 63, 71)
        w = ramp(a0, a1) * (1 - ramp(b0, b1))
        p = raw[18:, 313:469].reshape(304, 52, 3)[:, i]

        blend = w * c["arc"][k]
        ankle += blend[:, None] * (p - ankle)
        ankle[:, 2] += w * c["bonus"][k]
        prior = raw[18:, 469:677].reshape(304, 52, 4)

        def dev(rot, idx):
            return rot * R.from_rotvec(
                (rot.inv() * R.from_quat(prior[:, idx])).as_rotvec() * blend[:, None]
            )

        qa = dev(qa, i)
        qt = dev(qt, i + 1)
        pts = np.concatenate(
            (
                qa.apply(off[i + 1])[:, None] + b @ qt.as_matrix().transpose(0, 2, 1),
                a @ qa.as_matrix().transpose(0, 2, 1),
            ),
            axis=1,
        )
        ankle[:, 2] = np.maximum(ankle[:, 2], clear * 0.57 - pts[:, :, 2].min(1))
    return ankle, qa, qt, mode, seg, clear


def solve(c):
    d = raw[18:].copy()
    orig, r = fk(d)
    goals = [target(k, c) for k in (0, 1)]
    hipdelta = np.zeros((304, 3))
    # Permit moderate motion of the pelvis to keep the hip to ankle distance reachable.
    cap = np.ones(304) * 1.2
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
            if "arc" in c:
                w = ramp(30, 35) * (1 - ramp(46, 52)) if h == 1 else ramp(43, 49) * (1 - ramp(64, 71))
                u = elbow - long * (elbow * long).sum(1)[:, None]
                pole = pole * (1 - w[:, None]) + w[:, None] * (u + front * 0.003)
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
        limb(h, ank, np.ones(304), True)
        assert norm(x[:, h + 2] - ank).max() < 1.0e-5
        rot[h + 2] = qa
        rot[h + 3] = qt
    for h in [15, 34]:
        limb(h, orig[:, h + 2], c.get("reach", 0.85) * ramp(68, 82) * (1 - ramp(258, 272)), False)
    local = d[:, 7:160].reshape(-1, 51, 3)
    for i in (1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 34, 35, 36):
        local[:, i - 1] = (rot[par[i]].inv() * rot[i]).as_rotvec()
    d[:, :3] = x[:, 0]
    x, rot = fk(d)
    quat = np.stack([m.as_quat() for m in rot], 1)
    base_q = raw[18:, 469:677].reshape(-1, 52, 4)
    quat *= np.where((quat * base_q).sum(2, keepdims=True) < 0, -1, 1)
    # Keep the original detailed hand reference in the translating wrist frame.
    for wrist in [17, 36]:
        sub = slice(wrist + 1, wrist + 16)
        x[:, sub] = (
            raw[18:, 313:469].reshape(-1, 52, 3)[:, sub]
            + (x[:, wrist] - raw[18:, 313:469].reshape(-1, 52, 3)[:, wrist])[:, None]
        )
        quat[:, sub] = base_q[:, sub]
    d[:, 313:469] = x.reshape(304, -1)
    d[:, 469:677] = quat.reshape(304, -1)
    d[:, 160:313] = np.gradient(local, axis=0).reshape(304, -1) * 30
    d[:, 677:833] = np.gradient(x, axis=0).reshape(304, -1) * 30
    omega = (
        R.from_quat(quat[2:].reshape(-1, 4)) * R.from_quat(quat[:-2].reshape(-1, 4)).inv()
    ).as_rotvec().reshape(-1, 156) * 15
    d[:, 833:989] = np.concatenate([omega[:1], omega, omega[-1:]])
    for k in (0, 1):
        for idx in (3 + k * 4, 4 + k * 4):
            d[:, 1158 + idx] = np.select([mode[:, k] == 0, mode[:, k] == 2], [1, -1], 0.0)
    d[:, 1162][(mode[:, 0] == 1) & (t < 100)] = 1
    d[:, 1166][(mode[:, 1] == 1) & (t < 100)] = 1
    print(
        c["plant"],
        "pelvis offset min",
        hipdelta[:, 2].min(),
        "wrist err cm",
        np.percentile(norm(x[78:266, [17, 36]] - orig[78:266, [17, 36]]) * 100, [50, 95, 100]),
        "leg max angle step",
        np.degrees(abs(np.diff(local[:, :8], axis=0))).max(),
    )
    return d, mode, seg


def build(name, c):
    import torch, trimesh
    from scipy.spatial import cKDTree

    d, mode, seg = solve(c)
    x = d[:, 313:469].reshape(-1, 52, 3)
    mesh = trimesh.load(root / "chair_f2000.ply", process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, 15000, seed=42)
    tree = cKDTree(pts)
    for i in t:
        chair = R.from_quat(d[i, 992:996])
        rel = chair.inv().apply(x[i] - d[i, 989:992])
        ids = tree.query(rel)[1]
        axis = R.from_quat(d[i, 3:7]).apply([1, 0, 0])
        inv = R.from_euler("z", -np.arctan2(axis[1], axis[0]))
        d[i, 1002:1158] = inv.apply(chair.apply(rel - pts[ids])).ravel()
    data = raw.copy()
    data[18:] = d
    data[:18] = d[0]
    data[:18, 160:313] = 0
    data[:18, 677:989] = 0
    data[:, 989:1002] = raw[:, 989:1002]
    refs = np.load(P / "ref_hoi.npz")["hoi_refs"]
    for l, h, i, j in [(0, 7, 0, 7), (7, 10, 677, 680), (10, 13, 833, 836), (13, 319, 7, 313)]:
        refs[0, :, :, l:h] = data[None, :, i:j]
    assert np.isfinite(data).all() and np.isfinite(refs).all()
    out = root / (name + "_input")
    out.mkdir()
    for k in ["phone_001_chair_measured", "layout.json"]:
        (out / k).symlink_to(P / k)
    np.savez_compressed(out / "ref_hoi.npz", hoi_refs=refs)
    np.savez_compressed(out / "states.npz", mode=mode, seg=seg)
    torch.save(torch.from_numpy(data), out / "hoi_data.pt")
    np.save(out / "target.npy", data)
    cfg = json.loads((P / "fit.json").read_text())
    cfg["four"] = c
    cfg["teacher"] = "walkP"
    if "control" in c:
        cfg["settings"].update(c["control"])
        cfg["correction"]["controller"] = c["control"]
    (out / "fit.json").write_text(json.dumps(cfg))


if __name__ == "__main__":
    cases = json.loads((root / "cases.json").read_text(encoding="utf-8-sig"))
    for name in sys.argv[1:]:
        if name.startswith("test"):
            solve(cases[name[4:]])
        else:
            build(name, cases[name])
