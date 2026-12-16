from pathlib import Path
import numpy as np, os
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d as gf
import xml.etree.ElementTree as ET

base = Path(__file__).resolve().parent
os.chdir(base)
a = np.load("agent_track.npz")
p = np.load("pose.npz")
cam = np.load("render_camera.npz")["world_from_camera"]
box = a["ref"]
dims = a["dims"]
K = a["K"]
nodes = list(ET.parse("body.xml").find(".//worldbody/body").iter("body"))
names = [n.attrib["name"] for n in nodes]
par = [next((i for i, m in enumerate(nodes) if n in list(m)), -1) for n in nodes]
off = np.stack([np.fromstring(x.get("pos"), sep=" ") for x in nodes])
N = len(box)
t = np.arange(N)
assert N == 295


def unit(x):
    return x / np.maximum(1.0e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def norm(x):
    return np.linalg.norm(x, axis=-1)


def ramp(l, h):
    z = np.clip((t - l) / (h - l), 0, 1)
    return z * z * (3 - 2 * z)


def smooth(q, sigma):
    return R.from_matrix(gf(q.as_matrix(), sigma, axis=0))


def mix(A, B, w):
    return A * R.from_rotvec((A.inv() * B).as_rotvec() * w[:, None])


def project(x, c=cam):
    v = (x - c[:, None, :3, 3]) @ c[:, :3, :3] @ K.T
    return v[..., :2] / v[..., 2:]


def frame(x, q):
    return np.concatenate([x, np.stack([r.as_quat() for r in q], 1)], -1)


def fk(root, angles):
    x = np.zeros((N, 52, 3))
    x[:, 0] = root
    q = [angles[0]]
    for i in range(1, 52):
        x[:, i] = x[:, par[i]] + q[par[i]].apply(off[i])
        q.append(q[par[i]] * angles[i])
    return x, q


def reconstruction():
    # Reorient the camera-space SMPL-X body into the Z-up 52-rigid-body basis.
    rf = R.from_quat([0.5, 0.5, 0.5, 0.5])
    std = (
        [0, 1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12, 15, 13, 16, 18, 20]
        + [-1] * 15
        + [14, 17, 19, 21]
        + [-1] * 15
    )
    ang = p["incam_body_pose"].reshape(N, 21, 3)
    loc = [R.from_matrix(cam[:, :3, :3]) * R.from_rotvec(p["incam_global_orient"]) * rf.inv()]
    for k in std[1:]:
        loc.append(rf * R.from_rotvec(ang[:, k - 1]) * rf.inv() if k > 0 else R.identity(N))
    if Path("pelvis.npy").exists():
        pel = np.load("pelvis.npy")
    else:
        M = np.load(os.environ["SMPLX_NEUTRAL"])
        J = M["J_regressor"][0]
        pel = J @ M["v_template"] + np.einsum(
            "v,vci,ti->tc", J, M["shapedirs"][:, :, :10], p["incam_betas"], optimize=True
        )
        np.save("pelvis.npy", pel)
    root = R.from_matrix(cam[:, :3, :3]).apply(p["incam_transl"] + pel) + cam[:, :3, 3]
    rel, q = fk(np.zeros_like(root), loc)
    # Robust projective translational alignment of this body shape to visible ViTPose observations.
    sub = [15, 34, 16, 35, 17, 36, 1, 5, 2, 6, 3, 7]
    det = p["kp"][:, 5:]
    dc = rel[:, sub] @ cam[:, :3, :3]
    uv = (det[:, :, :2] - K[:2, 2]) / K[0, 0]
    M0 = np.zeros((N, len(sub), 2, 3))
    M0[:, :, :, :2] = np.eye(2)
    M0[:, :, :, 2] = -uv
    b = uv * dc[:, :, 2:] - dc[:, :, :2]
    r0 = p["incam_transl"] + pel
    r = r0
    for j in range(6):
        e = (M0 @ r[:, None, :, None])[..., 0] - b
        w = det[:, :, 2] ** 3 / np.sqrt(1 + (norm(e) / 0.065) ** 2)
        w[:, 4:6] *= 0.65
        A = M0.reshape(N, -1, 3)
        At = (M0 * w[:, :, None, None]).reshape(N, -1, 3).transpose(0, 2, 1)
        r = np.linalg.solve(
            At @ A + np.eye(3) * 0.44, At @ b.reshape(N, -1, 1) + 0.44 * r0[:, :, None]
        )[:, :, 0]
    root = R.from_matrix(cam[:, :3, :3]).apply(r) + cam[:, :3, 3]
    x = rel + root[:, None]
    return x, q, loc


if __name__ == "__main__":
    x, q, l = reconstruction()
    np.savez_compressed(
        "body002.npz",
        x=x,
        q=np.stack([r.as_quat() for r in q], 1),
        l=np.stack([r.as_rotvec() for r in l], 1),
        names=names,
    )
    for f in [
        0,
        30,
        37,
        43,
        48,
        54,
        59,
        66,
        75,
        85,
        98,
        105,
        115,
        125,
        140,
        150,
        180,
        201,
        224,
        234,
        249,
        268,
        285,
    ]:
        print(
            f,
            *[np.rint(x[f, ids].ravel() * 100).astype(int) for ids in [[0], [3, 7], [17, 36]]],
            np.round([q[i][f].as_euler("ZYX", degrees=True)[0] for i in [0, 3, 7]]).astype(int),
        )
    print(
        np.median(
            norm(project(x[:, [15, 34, 16, 35, 17, 36, 1, 5, 2, 6, 3, 7]]) - p["kp"][:, 5:, :2]), axis=0
        )
    )
