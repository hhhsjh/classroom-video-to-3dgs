"""Room03 3DGS projection, OpenGL meshes and 52-body SMPL-X skinning."""

from pathlib import Path
import os
import numpy as np
import moderngl as gl
import trimesh
from scipy.spatial.transform import Rotation
from scipy.special import expit

R = Rotation
assets = Path(os.environ["ROOM03_ASSETS"])
scene = assets / "Room03_SAGE_7000.ply"
chair_file = assets / "chair.ply"
C0 = 0.28209479177387814


def sh(d):
    x, y, z = d.T
    return np.stack(
        [
            x * 0 + C0,
            -0.4886025119 * y,
            0.4886025119 * z,
            -0.4886025119 * x,
            1.092548431 * x * y,
            -1.092548431 * y * z,
            0.3153915653 * (3 * z * z - 1),
            -1.092548431 * x * z,
            0.5462742153 * (x * x - y * y),
            -0.5900435899 * y * (3 * x * x - y * y),
            2.8906114426 * x * y * z,
            -0.4570457995 * y * (5 * z * z - 1),
            0.3731763326 * z * (5 * z * z - 3),
            -0.4570457995 * x * (5 * z * z - 1),
            1.4453057213 * z * (x * x - y * y),
            -0.5900435899 * x * (x * x - 3 * y * y),
        ],
        axis=-1,
    )


def ply(path):
    with path.open("rb") as fp:
        lines = []
        for line in fp:
            lines.append(line)
            if line.strip() == b"end_header":
                break
        header = b"".join(lines)
        n = int(next(s for s in lines if s.startswith(b"element vertex ")).split()[-1])
        names = [s.decode().split()[-1] for s in lines if s.startswith(b"property float ")]
        expected = (
            ["x", "y", "z"]
            + [f"f_dc_{i}" for i in range(3)]
            + [f"f_rest_{i}" for i in range(45)]
            + ["opacity"]
            + [f"scale_{i}" for i in range(3)]
            + [f"rot_{i}" for i in range(4)]
        )
        if names != expected or b"format binary_little_endian 1.0" not in header:
            raise ValueError("需要 Room03_SAGE_7000.ply")
        return np.memmap(path, offset=fp.tell(), dtype="<f4", mode="r", shape=(n, len(names))), header


def coeff(a):
    return np.concatenate([a[:, 3:6, None], a[:, 6:51].reshape(-1, 3, 15)], axis=2)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def covariance(rot, sc):
    basis = rot * sc[:, None, :]
    return basis @ basis.transpose(0, 2, 1)


class Splat:
    def __init__(self, a):
        self.p = a[:, :3].copy()
        self.sh = coeff(a)
        self.op = expit(a[:, 51])
        R = Rotation.from_quat(a[:, 55:], scalar_first=True).as_matrix().astype("f4")
        self.cov = covariance(R, np.exp(a[:, 52:55]))

    def project(self, cam, rot=None, t=None):
        eye = np.array(cam["c2w_cv"])[:3, 3]
        if rot is None:
            p = self.p
            cov = self.cov
            original_eye = eye
        else:
            p = self.p @ rot.T + t
            cov = rot @ self.cov @ rot.T
            original_eye = (eye - t) @ rot
        return project(p, cov, None, self.op, cam, self, original_eye)


def project(p, cov, rgb, op, cam, source=None, eye=None):
    cm = np.array(cam["c2w_cv"])
    rot = cm[:3, :3]
    camxyz = (p - cm[:3, 3]) @ rot
    z = camxyz[:, 2]
    ids = np.flatnonzero(z > 0.035)
    fx = cam["fx"]
    fy = cam["fy"]
    W = cam["width"]
    H = cam["height"]
    pc = camxyz[ids]
    z = pc[:, 2]
    rat = pc[:, :2] / z[:, None]
    pix = rat * [fx, fy] + [cam["cx"], cam["cy"]]
    rat = np.clip(
        rat, [-1.3 * W / (2 * fx), -1.3 * H / (2 * fy)], [1.3 * W / (2 * fx), 1.3 * H / (2 * fy)]
    )
    j0 = (fx / z[:, None]) * (rot[:, 0] - rat[:, 0, None] * rot[:, 2])
    j1 = (fy / z[:, None]) * (rot[:, 1] - rat[:, 1, None] * rot[:, 2])
    c = cov[ids]
    u = np.einsum("ni,nij->nj", j0, c)
    v = np.einsum("ni,nij->nj", j1, c)
    xx = (u * j0).sum(1) + 0.3
    yy = (v * j1).sum(1) + 0.3
    xy = (u * j1).sum(1)
    rad = 3.33 * np.sqrt(np.stack([xx, yy], 1))
    good = np.all(pix + rad >= 0, axis=1) & np.all(pix - rad < [W, H], axis=1) & (op[ids] >= 1 / 255)
    gi = ids[good]
    if source is not None:
        dirs = unit(source.p[gi] - eye)
        color = np.maximum(np.einsum("nij,nj->ni", source.sh[gi], sh(dirs)) + 0.5, 0)
    else:
        color = rgb[gi]
    det = xx[good] * yy[good] - xy[good] ** 2
    return np.column_stack(
        [pix[good], rad[good], yy[good] / det, -xy[good] / det, xx[good] / det, op[gi], color, z[good]]
    ).astype("f4")


def normals(v, f):
    e = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        for j in range(3):
            n[:, j] += np.bincount(f[:, k], weights=e[:, j], minlength=len(v))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)


class Mesh:
    def __init__(self, r, v, f, rgb):
        self.ctx = r.ctx
        self.f = f.astype("i4")
        self.v = v
        self.vbo = self.ctx.buffer(reserve=len(v) * 9 * 4)
        self.indices = self.ctx.buffer(self.f.tobytes())
        self.vao = self.ctx.vertex_array(
            r.ms, [(self.vbo, "3f 3f 3f", "pos", "norm", "col")], index_buffer=self.indices
        )
        self.color = rgb
        self.update(v)

    def update(self, v):
        n = normals(v, self.f)
        self.vbo.write(np.column_stack([v, n, self.color]).astype("f4").tobytes())

    def draw(self, r, Rc, t):
        r.ms["modelR"].write(np.array(Rc.T, "f4").tobytes())
        r.ms["modelT"].value = tuple(t)
        self.vao.render()


class Render:
    def __init__(self, scale=1):
        self.factor = scale
        self.size = (int(720 * scale), int(1280 * scale))
        self.ctx = gl.create_standalone_context(require=330)
        self.ss = self.ctx.program(
            vertex_shader="""#version 330
        in vec4 rect,conic;in vec3 color;in float depth;uniform vec2 res;
        out vec2 dx;flat out vec4 q;flat out vec3 rgb;
        void main(){vec2 s=vec2((gl_VertexID&1)==0?-1.:1.,(gl_VertexID&2)==0?-1.:1.);
        dx=s*rect.zw;q=conic;rgb=color;gl_Position=vec4(((rect.xy+dx)/res*2.-1.)*vec2(1.,-1.),1.-.07/depth,1.);}""",
            fragment_shader="""#version 330
        in vec2 dx;flat in vec4 q;flat in vec3 rgb;out vec4 c;
        void main(){float a=min(.999,q.w*exp(-.5*(q.x*dx.x*dx.x+q.z*dx.y*dx.y)-q.y*dx.x*dx.y));if(a<.00392157)discard;c=vec4(rgb*a,a);}""",
        )
        self.ss["res"].value = self.size
        self.buf = self.ctx.buffer(reserve=485393 * 48)
        self.vao = self.ctx.vertex_array(
            self.ss, [(self.buf, "4f 4f 3f 1f /i", "rect", "conic", "color", "depth")]
        )
        self.fbo = self.ctx.simple_framebuffer(self.size, components=4, dtype="f4")
        self.ctx.enable(gl.DEPTH_TEST)
        self.ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA

    def begin(self, depth=False, C=np.eye(3)):
        self.fbo.use()
        self.fbo.depth_mask = True
        self.fbo.clear(0, 0, 0, 0, depth=1)
        self.ctx.disable(gl.BLEND)
        self.ms["depthOnly"].value = depth
        self.ms["light"].value = tuple(C.T @ np.array([-0.42, 0.25, 0.875]))

    def read(self, depth=False):
        w, h = self.size
        if depth:
            return (
                np.frombuffer(self.fbo.read(components=1, dtype="f4"), dtype="f4")
                .reshape(h, w)[::-1]
                .copy()
            )
        return (
            np.frombuffer(self.fbo.read(components=3, alignment=1), dtype="u1")
            .reshape(h, w, 3)[::-1]
            .copy()
        )


def chair_mesh(r):
    m = trimesh.load(chair_file, process=False)
    rgb = m.visual.vertex_colors[:, :3] / 255.0
    # Dark blue shell of the measured asset under the bright classroom lighting.
    return Mesh(r, m.vertices, m.faces, rgb)


def skin(poses, names):
    beta = np.load(assets / "human.npz")["betas"]
    model = np.load(assets / "SMPLX_MALE.npz")
    vs = model["v_template"] + np.einsum("vck,k->vc", model["shapedirs"][:, :, :10], beta)
    joints = model["J_regressor"] @ vs
    joints[22:25] = joints[15]
    labels = [
        "Pelvis",
        "L_Hip",
        "R_Hip",
        "Torso",
        "L_Knee",
        "R_Knee",
        "Spine",
        "L_Ankle",
        "R_Ankle",
        "Chest",
        "L_Toe",
        "R_Toe",
        "Neck",
        "L_Thorax",
        "R_Thorax",
        "Head",
        "L_Shoulder",
        "R_Shoulder",
        "L_Elbow",
        "R_Elbow",
        "L_Wrist",
        "R_Wrist",
        "Head",
        "Head",
        "Head",
    ]
    labels += [
        f"{side}_{digit}{i}"
        for side in "LR"
        for digit in ["Index", "Middle", "Pinky", "Ring", "Thumb"]
        for i in [1, 2, 3]
    ]
    w = model["weights"]
    rf = R.from_quat([0.5, 0.5, 0.5, 0.5])
    rot = R.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 52, 3, 3)
    surf = np.zeros((len(poses), len(vs), 3), "f4")
    for j, name in enumerate(labels):
        idx = names.index(name)
        ok = w[:, j] > 1e-7
        if not ok.any():
            continue
        moved = (
            np.einsum("tij,vj->tvi", rot[:, idx], rf.apply(vs[ok] - joints[j]))
            + poses[:, idx, None, :3]
        )
        surf[:, ok] += moved * w[None, ok, j, None]
    return surf, model["f"].astype("i4"), np.load(assets / "skin_colors.npy")
