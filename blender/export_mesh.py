"""Export evaluated, world-space triangles in metres. Keep object IDs for selective use."""

import bpy, json
from pathlib import Path
import numpy as np

root = Path(bpy.data.filepath).parent
dg = bpy.context.evaluated_depsgraph_get()
obs = sorted(
    (
        o
        for o in bpy.context.scene.objects
        if o.type in ("MESH", "CURVE") and not o.hide_render
    ),
    key=lambda o: o.name,
)
parts = []
triangles = []
metadata = []
offset = 0
for i, obj in enumerate(obs):
    e = obj.evaluated_get(dg)
    data = e.to_mesh()
    data.calc_loop_triangles()
    verts = np.empty(3 * len(data.vertices), np.float32)
    data.vertices.foreach_get("co", verts)
    faces = np.empty(3 * len(data.loop_triangles), np.int32)
    data.loop_triangles.foreach_get("vertices", faces)
    M = np.array(e.matrix_world)
    vs = verts.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    fs = faces.reshape(-1, 3)
    e.to_mesh_clear()
    if not len(fs):
        continue
    assert np.isfinite(vs).all() and fs.min() >= 0 and fs.max() < len(vs)
    parts.append(vs.astype("<f4"))
    triangles.append((fs + offset, i))
    metadata.append(
        dict(
            id=i,
            name=obj.name,
            assembly=obj.parent.name if obj.parent else obj.name,
            collection=obj.users_collection[0].name,
            vertices=len(vs),
            triangles=len(fs),
        )
    )
    offset += len(vs)
vertex_count = sum(len(v) for v in parts)
face_count = sum(len(a) for a, _ in triangles)
header = (
    "ply\nformat binary_little_endian 1.0\ncomment Room metric reference mesh, metres, Z up\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nelement face %d\nproperty list uchar int vertex_indices\nproperty int object_id\nend_header\n"
    % (vertex_count, face_count)
).encode()
target = root / "classroom_mesh.ply"
with target.open("wb") as f:
    f.write(header)
    for v in parts:
        v.tofile(f)
    dt = np.dtype([("count", "u1"), ("vertices", "<i4", (3,)), ("object_id", "<i4")])
    for fs, id_ in triangles:
        x = np.empty(len(fs), dt)
        x["count"] = 3
        x["vertices"] = fs
        x["object_id"] = id_
        x.tofile(f)
assert target.stat().st_size == len(header) + 12 * vertex_count + 17 * face_count
(root / "mesh_parts.json").write_text(
    json.dumps(
        dict(
            units="m",
            axes="Same world as poses.json, Z up",
            vertex_count=vertex_count,
            triangle_count=face_count,
            parts=metadata,
        ),
        indent=2,
    ),
    encoding="utf8",
)
print("MESH", len(metadata), vertex_count, face_count, target.stat().st_size)
