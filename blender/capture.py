"""Capture a fitted .blend using known metric cameras and the existing gsplat packer."""

import bpy
import json
import math
import sys
from pathlib import Path
import numpy as np
from mathutils import Vector

out = Path(sys.argv[sys.argv.index("--") + 1])
count = int(sys.argv[sys.argv.index("--") + 2])
fit = Path(bpy.data.filepath).parent
room = json.loads((fit / "scene.json").read_text(encoding="utf8"))["room"]
xmin, xmax, ymin, ymax, H = room
w, h = 640, 432
for name in ("images", "rays"):
    (out / name).mkdir(exist_ok=True, parents=True)
conf = dict(
    views=count,
    width=w,
    height=h,
    cycles_samples=12,
    split="every eighth index is held out",
    units="metres",
)
(out / "capture.json").write_text(json.dumps(conf))
scene = bpy.context.scene
scene.render.resolution_x = w
scene.render.resolution_y = h
scene.render.resolution_percentage = 100
dg = bpy.context.evaluated_depsgraph_get()
scene.use_nodes = False
cam = scene.camera
chairs = [o for o in scene.objects if o.get("role") == "chair"]
desks = [o for o in scene.objects if o.get("role") == "desk"]
for i in range(count):
    name = f"view_{i:05d}"
    rgb_path = out / "images" / (name + ".png")
    ray_path = out / "rays" / (name + ".npz")
    if rgb_path.is_file() and ray_path.is_file():
        with np.load(ray_path) as previous:
            if all(
                k in previous
                for k in ("xyz", "uv", "fx", "chair", "c2w", "kind", "test")
            ):
                continue
    rng = np.random.default_rng(84599 + i)
    kind = ["wide", "chair", "low", "desk", "high"][(i + i // 8) % 5]
    for _ in range(1000):
        target = (chairs if kind == "chair" else desks)[
            rng.integers(len(chairs if kind == "chair" else desks))
        ]
        aim = np.array(target.matrix_world.translation) + [
            0,
            0,
            rng.uniform(0.36, 0.80),
        ]
        a = rng.uniform(0, 2 * np.pi)
        r = (
            rng.uniform(0.85, 2.35)
            if kind in ("chair", "desk")
            else rng.uniform(1.90, 5.4)
        )
        z = (
            rng.uniform(0.25, 0.68)
            if kind == "low"
            else (
                rng.uniform(H * 0.60, H - 0.30)
                if kind == "high"
                else rng.uniform(0.9, 1.80)
            )
        )
        eye = np.array([aim[0] + r * math.cos(a), aim[1] + r * math.sin(a), z])
        if not (
            xmin + 0.18 < eye[0] < xmax - 0.18 and ymin + 0.18 < eye[1] < ymax - 0.18
        ):
            continue
        if any(
            scene.ray_cast(dg, Vector(eye), Vector(axis * s), distance=0.16)[0]
            for axis in np.eye(3)
            for s in [-1, 1]
        ):
            continue
        direction = Vector(aim - eye).normalized()
        hit = scene.ray_cast(dg, Vector(eye), direction, distance=20)
        if not hit[0] or (hit[1] - Vector(eye)).length < 0.62:
            continue
        if kind in ("chair", "desk") and hit[4].parent != target:
            continue
        break
    else:
        raise RuntimeError(f"No clear {kind} view for {i}")
    cam.location = eye
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = 23 if kind in ("chair", "desk") else 20
    bpy.context.view_layer.update()
    C = np.array(cam.matrix_world) @ np.diag([1, -1, -1, 1])
    f = cam.data.lens * w / 36
    scene.render.filepath = str(out / "images" / (name + ".png"))
    bpy.ops.render.render(write_still=True)
    pts = []
    pixels = []
    labels = []
    for v0 in range(0, h, 12):
        for u0 in range(0, w, 16):
            u = int(rng.integers(u0, min(w, u0 + 16)))
            v = int(rng.integers(v0, min(h, v0 + 12)))
            ray = Vector(
                C[:3, :3] @ [(u + 0.5 - w / 2) / f, (v + 0.5 - h / 2) / f, 1.0]
            ).normalized()
            ok, point, _, _, o, _ = scene.ray_cast(dg, Vector(eye), ray, distance=100)
            if ok:
                pts.append(list(point))
                pixels.append([u, v])
                labels.append(o.parent is not None and o.parent.get("role") == "chair")
    temp = ray_path.with_suffix(".partial.npz")
    np.savez_compressed(
        temp,
        c2w=C,
        fx=f,
        xyz=np.asarray(pts, dtype="f4"),
        uv=np.asarray(pixels, dtype="i4"),
        chair=np.asarray(labels, dtype=bool),
        test=i % 8 == 0,
        kind=kind,
    )

    temp.replace(ray_path)
