"""Reopen the saved scene, project pixel-center rays, and verify its EXR depth units."""

import bpy
from pathlib import Path
import json
import numpy as np
from mathutils import Vector

out = Path(bpy.data.filepath).parent
scene = bpy.context.scene
assert scene.unit_settings.system == "METRIC" and scene.unit_settings.scale_length == 1
info = json.loads((out / "heldout.json").read_text())
cameras = [
    (f"new_{i + 1}", bpy.data.objects[n])
    for i, n in enumerate(("后排斜视", "前排回望", "桌腿低视"))
]
cameras += [(Path(n).stem, bpy.data.objects[n]) for n in info]
dg = bpy.context.evaluated_depsgraph_get()
results = {}
refs_path = out / "reference_tracks.json"
reference = json.loads(refs_path.read_text()) if refs_path.exists() else {}
sparse_errors = {}
for i, (name, cam) in enumerate(cameras):
    probe = bpy.data.images.load(str(next((out / "depth").glob(name + "_z_*.exr"))))
    w, h = probe.size
    raw = np.empty(w * h * probe.channels, dtype=np.float32)
    probe.pixels.foreach_get(raw)
    depth = raw.reshape(h, w, -1)[::-1, :, 0]
    f = cam.data.lens * w / cam.data.sensor_width
    cx = w / 2 - cam.data.shift_x * w
    cy = h / 2 + cam.data.shift_y * w
    C = np.array(cam.matrix_world) @ np.diag([1, -1, -1, 1])
    err = []
    rng = np.random.default_rng(1870 + i)
    for u, v in zip(rng.integers(2, w - 2, 400), rng.integers(2, h - 2, 400)):
        ray = C[:3, :3] @ [(u + 0.5 - cx) / f, (v + 0.5 - cy) / f, 1.0]
        ok, p, *_ = scene.ray_cast(
            dg, Vector(C[:3, 3]), Vector(ray).normalized(), distance=80.0
        )
        if ok:
            err.append(
                abs(float((np.array(p) - C[:3, 3]) @ C[:3, 2]) - float(depth[v, u]))
            )
    if len(err) < 150:
        raise ValueError("Insufficient camera hits: " + name)
    results[name] = dict(
        samples=len(err),
        median_m=float(np.median(err)),
        p95_m=float(np.percentile(err, 95)),
    )
    if name in reference:
        errors = [
            abs(float(depth[v, u]) - z)
            for u, v, z in reference[name]
            if 0 < depth[v, u] < 80
        ]
        if errors:
            sparse_errors[name] = {
                "tracks": len(errors),
                "median_m": float(np.median(errors)),
                "within_25cm": float(np.mean(np.array(errors) < 0.25)),
            }
    bpy.data.images.remove(probe)
report = dict(
    units="m",
    depth="camera optical-axis Z",
    comparison="EXR versus evaluated geometry in saved .blend",
    views=results,
    sparse_track_comparison=sparse_errors,
    mesh_objects=sum(o.type == "MESH" for o in scene.objects),
    curve_objects=sum(o.type == "CURVE" for o in scene.objects),
)
(out / "saved_check.json").write_text(json.dumps(report, indent=2))
if max(v["median_m"] for v in results.values()) > 0.01:
    raise RuntimeError("Depth failed optical-axis consistency check")
print(json.dumps(report))
import runpy

runpy.run_path(str(Path(__file__).with_name("export_mesh.py")))
