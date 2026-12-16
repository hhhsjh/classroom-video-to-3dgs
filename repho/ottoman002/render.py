import sys, os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import render_motion as draw
import numpy as np, cv2, moderngl as gl
from human import K, box, dims, base as w, N, names
from scipy.spatial.transform import Rotation as R
import trimesh

obs = np.load("align.npz")
cam = obs["camera_to_room_cv"]
T = obs["room_from_gym"]
rot = R.from_matrix(T[:3, :3])
geo = np.load("geometry.npz")


def surface(arm):
    if arm == "body":
        raw = np.load("body002.npz")
        obj = np.c_[box[:, :3, 3], R.from_matrix(box[:, :3, :3]).as_quat()]
    else:
        raw = np.load(arm + "_roll.npz")
        obj = raw["obj"]
    x = raw["x"][:, :52] @ T[:3, :3].T + T[:3, 3]
    q = (rot * R.from_quat(raw["q"][:, :52].reshape(-1, 4))).as_quat().reshape(N, 52, 4)
    ottoman = np.c_[obj[:, :3] @ T[:3, :3].T + T[:3, 3], (rot * R.from_quat(obj[:, 3:7])).as_quat()]
    poses = np.concatenate([x, q], -1)
    v, f, rgb = draw.skin(poses, names)
    np.savez(w / (arm + "_surf.npz"), v=v, faces=f, rgb=rgb)
    np.savez_compressed(
        w / (arm + ".npz"),
        body_poses=poses,
        body_names=names,
        ottoman_poses=ottoman,
        timestamp_s=np.load("timestamps.npy"),
        camera_to_room_cv=cam,
        K=K,
        room_from_gym=T,
        frame=np.arange(N),
    )
    return v, f, rgb, ottoman


def ottoman_mesh(r):
    def roundbox(size, rad):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=rad).vertices
        return trimesh.convex.convex_hull(sphere + np.sign(sphere) * (size / 2 - rad))

    foot = 0.037
    shape = roundbox(dims - [0, 0, foot], 0.023)
    shape.apply_translation([0, 0, foot / 2])
    parts = [shape]
    rgb = [np.tile([0.815, 0.766, 0.678], (len(shape.vertices), 1))]
    for i in [-1, 1]:
        for j in [-1, 1]:
            pad = roundbox(np.array([0.068, 0.078, foot + 0.004]), 0.006)
            pad.apply_translation(
                [i * (dims[0] / 2 - 0.054), j * (dims[1] / 2 - 0.065), -dims[2] / 2 + foot / 2 + 0.002]
            )
            parts.append(pad)
            rgb.append(np.tile([0.105, 0.09, 0.078], (len(pad.vertices), 1)))
    shape = trimesh.util.concatenate(parts)
    colors = np.concatenate(rgb)
    np.savez("ottoman_mesh.npz", v=shape.vertices, faces=shape.faces, rgb=colors)
    return draw.Mesh(r, shape.vertices, shape.faces, colors)


if __name__ == "__main__":
    scale = 0.75
    r = draw.Render(scale)
    W, H = r.size
    from ground import setup_mesh, Ground

    setup_mesh(r, K)
    ch = ottoman_mesh(r)
    floor = Ground(r, K, ch, geo["corners"])
    states = {}
    import hashlib

    cache = w / ("cache002_" + hashlib.sha256(cam.tobytes()).hexdigest()[:10])
    cache.mkdir(exist_ok=True)
    models = []
    for arm in sys.argv[1:]:
        path = w / "frames" / arm
        path.mkdir(exist_ok=True, parents=True)
        v, f, rgb, c = surface(arm)
        states[str(path)] = np.load(w / (arm + ".npz"))["body_poses"]
        models.append(
            (path, draw.Mesh(r, v[0], f, rgb), v, c[:, :3], R.from_quat(c[:, 3:]).as_matrix())
        )
    bg = None
    for i in [0, 65, 95, 145, 207, 294] if os.getenv("STILLS") else range(N):
        C, T = cam[i, :3, :3], cam[i, :3, 3]
        fil = cache / ("%03d.npy" % i)
        if not fil.exists():
            if bg is None:
                bg = draw.Splat(draw.ply(draw.scene)[0])
            g = bg.project(
                dict(
                    width=W,
                    height=H,
                    fx=scale * K[0, 0],
                    fy=scale * K[1, 1],
                    cx=scale * K[0, 2],
                    cy=scale * K[1, 2],
                    c2w_cv=cam[i],
                )
            )
            ordered = np.ascontiguousarray(g[np.argsort(-g[:, 11], kind="stable")])
            np.save(fil, ordered)
        else:
            ordered = np.load(fil)
        # Floor splats have finite footprints and can wash out the feet. Keep the same color sorting
        # but treat static near-floor splats as background for the dynamic meshes' depth tests.
        fx, fy = K.diagonal()[:2] * scale
        cx, cy = K[:2, 2] * scale
        height = T[2] + ordered[:, 11] * (
            C[2, 2] + C[2, 0] * (ordered[:, 0] - cx) / fx + C[2, 1] * (ordered[:, 1] - cy) / fy
        )
        ordered[height < 0.06, 11] = 100.0
        if ordered.nbytes > r.buf.size:
            r.buf.orphan(ordered.nbytes)
        r.buf.write(ordered)
        for path, mesh, v, p, rot in models:
            r.begin(False, C)
            r.ms["roomUp"].value = tuple(C[2, :])
            r.ms["cameraZ"].value = float(T[2])
            ch.draw(r, C.T @ rot[i], C.T @ (p[i] - T))
            mesh.update(v[i])
            mesh.draw(r, C.T, -C.T @ T)
            r.ctx.enable(gl.BLEND)
            r.fbo.depth_mask = False
            r.vao.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=len(ordered))
            floor.shade(C, T, states[str(path)][i], rot[i], p[i])
            out = r.read()[:, :, ::-1]
            assert cv2.imwrite(str(path / ("%03d.png" % i)), out, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if i % 60 == 0:
            print(i, flush=True)
