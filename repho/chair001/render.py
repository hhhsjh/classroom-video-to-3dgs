import sys, os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import render_motion as draw
import numpy as np, cv2, moderngl as gl
from score import obs, K, here as w, mount, geo
from scipy.spatial.transform import Rotation as R

cam = obs["camera_to_room_cv"]
T = obs["room_from_gym"]


def pose(raw):
    x = raw["human_joint_positions"] @ T[:3, :3].T + T[:3, 3]
    rot = R.from_matrix(T[:3, :3])
    bq = (rot * R.from_quat(raw["human_joint_rotations"].reshape(-1, 4))).as_quat().reshape(304, 52, 4)
    o = raw["object_state"]
    oq = rot * R.from_quat(o[:, 3:7])
    t = o[:, :3] @ T[:3, :3].T + T[:3, 3]
    pq = (oq * R.from_matrix(mount[:3, :3])).as_quat()
    pt = t + oq.apply(mount[:3, 3])
    return x, bq, np.c_[pt, pq], np.c_[t, oq.as_quat()]


def surface(arm):
    from metrics import path as path_arm

    d = path_arm(arm, 43, 1)
    raw = np.load(d / "trajectory.npz")
    assert np.array_equal(raw["simulation_step"], obs["simstep_forward"])
    x, q, chair, act = pose(raw)
    import xml.etree.ElementTree as ET

    names = [n.get("name") for n in ET.parse(w / "body.xml").find(".//worldbody/body").iter("body")]
    poses = np.concatenate([x, q], -1)
    v, f, rgb = draw.skin(poses, names)
    np.savez(w / (arm + "_surf.npz"), v=v, faces=f, rgb=rgb)
    np.savez_compressed(
        w / (arm + ".npz"),
        body_poses=poses,
        body_names=names,
        chair_poses=chair,
        gym_actor_room=act,
        timestamp_s=obs["timestamp_s"],
        camera_to_room_cv=cam,
        K=K,
        room_from_gym=T,
        simulation_step=raw["simulation_step"],
        frame=obs["frame"],
    )
    return v, f, rgb, chair


if __name__ == "__main__":
    scale = 0.75
    r = draw.Render(scale)
    W, H = r.size
    from ground import setup_mesh, Ground

    setup_mesh(r, K)
    ch = draw.chair_mesh(r)
    floor = Ground(r, K, ch, geo["corners"])
    states = {}
    cache = w / "cache001"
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
    for i in [0, 15, 31, 41, 48, 55, 64, 74, 80] if os.getenv("STILLS") else range(304):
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
