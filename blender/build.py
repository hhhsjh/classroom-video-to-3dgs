"""Compile declarative component geometry into an empty, metric Blender scene."""

import itertools
import json
import math
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

out = Path(sys.argv[sys.argv.index("--") + 1])
dims = json.loads((out / "measurements.json").read_text(encoding="utf8"))
spec = json.loads((out / "scene.json").read_text(encoding="utf8"))


def vec(value, n):
    x = np.asarray(value, float)
    if x.shape != (n,) or not np.isfinite(x).all() or np.max(abs(x)) > 100:
        raise ValueError(f"Invalid {n}-vector: {x}")
    return x


xmin, xmax, ymin, ymax, H = vec(spec["room"], 5)
W = xmax - xmin
D = ymax - ymin
if not (2 < W < 35 and 2 < D < 35 and 2 < H < 12):
    raise ValueError("Invalid room dimensions")
center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 1


def collection(name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


arch = collection("建筑与开口")
furniture = collection("可编辑实例")
templates = collection("生成模板")
cameras = collection("相机与照明")
target = arch
material_cache = {}


def material(rgb):
    rgb = tuple(vec(rgb, 3).clip(0, 1).round(4))
    if rgb not in material_cache:
        m = bpy.data.materials.new("RGB " + " ".join(str(float(v)) for v in rgb))
        linear = [
            v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb
        ]
        m.diffuse_color = (*linear, 1)
        m.use_nodes = True
        bs = m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (*linear, 1)
        bs.inputs["Roughness"].default_value = 0.55
        material_cache[rgb] = m
    return material_cache[rgb]


def obj(name, data):
    o = bpy.data.objects.new(str(name)[:60], data)
    target.objects.link(o)
    return o


def mesh(name, vertices, faces, rgb):
    m = bpy.data.meshes.new(str(name)[:60])
    m.from_pydata(vertices, [], faces)
    m.update()
    o = obj(name, m)
    m.materials.append(material(rgb))
    return o


def box(name, at, size, rgb, rounding=True):
    dims = vec(size, 3)
    if np.any(dims <= 0):
        raise ValueError("Non-positive box " + name)
    pts = [
        (a * dims[0] / 2, b * dims[1] / 2, c * dims[2] / 2)
        for c in (-1, 1)
        for a, b in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    o = mesh(
        name,
        pts,
        [
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ],
        rgb,
    )
    o.location = vec(at, 3)
    if rounding:
        b = o.modifiers.new("边缘倒角", "BEVEL")
        b.width = min(0.009, float(min(dims)) * 0.14)
        b.segments = 3
        o.modifiers.new("平面法线", "WEIGHTED_NORMAL")
    return o


def tube(p):
    coords = [vec(x, 3) for x in p["path"]]
    if not 2 <= len(coords) <= 128 or not 0.0005 < float(p["radius"]) < 1:
        raise ValueError("Invalid tube")
    data = bpy.data.curves.new("管件", "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = float(p["radius"])
    data.bevel_resolution = 3
    data.use_fill_caps = True
    line = data.splines.new("POLY")
    line.points.add(len(coords) - 1)
    for point, xyz in zip(line.points, coords):
        point.co = (*xyz, 1)
    o = obj(p["name"], data)
    data.materials.append(material(p["rgb"]))
    return o


def shell(p):
    profile = np.array([vec(x, 3) for x in p["profile"]])
    slots = [vec(x, 3) for x in p.get("slots", [])]
    if not 2 <= len(profile) <= 128 or any(profile[:, 2] <= 0) or len(slots) > 12:
        raise ValueError("Invalid seat profile")
    row = [profile[0]]
    for a, b in zip(profile, profile[1:]):
        heights = sorted(
            {
                h
                for low, high, _ in slots
                for h in (low, high)
                if min(a[1], b[1]) < h < max(a[1], b[1])
            },
            reverse=b[1] < a[1],
        )
        row.extend(a + (b - a) * ((h - a[1]) / (b[1] - a[1])) for h in heights)
        row.append(b)
    xs = sorted({-1.0, 0.0, 1.0} | {v for _, _, w in slots for v in (-w, w)})
    vertices = [(x * w / 2, y, z) for y, z, w in row for x in xs]
    faces = []
    for i, (a, b) in enumerate(zip(row, row[1:])):
        for j, (l, r) in enumerate(zip(xs, xs[1:])):
            if any(
                low < (a[1] + b[1]) / 2 < high and abs((l + r) / 2) < width
                for low, high, width in slots
            ):
                continue
            k = i * len(xs) + j
            faces.append((k, k + 1, k + len(xs) + 1, k + len(xs)))
    o = mesh(p["name"], vertices, faces, p["rgb"])
    for poly in o.data.polygons:
        poly.use_smooth = True
    mod = o.modifiers.new("椅壳厚度", "SOLIDIFY")
    mod.thickness = float(p["thickness"])
    mod.offset = 0
    return o


floor = box(
    "地板", [*center, -0.055], [W + 0.14, D + 0.14, 0.11], [0.72, 0.70, 0.65], False
)
if dims.get("floor_tile_m"):
    floor_mat = floor.data.materials[0].copy()
    floor.data.materials[0] = floor_mat
    nt = floor_mat.node_tree
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(
        nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"], sep.inputs[0]
    )
    lines = []
    for axis in ("X", "Y"):
        mod = nt.nodes.new("ShaderNodeMath")
        mod.operation = "FLOORED_MODULO"
        mod.inputs[1].default_value = dims["floor_tile_m"]
        nt.links.new(sep.outputs[axis], mod.inputs[0])
        threshold = nt.nodes.new("ShaderNodeMath")
        threshold.operation = "LESS_THAN"
        threshold.inputs[1].default_value = 0.0025
        nt.links.new(mod.outputs[0], threshold.inputs[0])
        lines.append(threshold)
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "MAXIMUM"
    for i, n in enumerate(lines):
        nt.links.new(n.outputs[0], mx.inputs[i])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (0.53, 0.50, 0.45, 1)
    mix.inputs[2].default_value = (0.26, 0.25, 0.23, 1)
    nt.links.new(mx.outputs[0], mix.inputs[0])
    nt.links.new(mix.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
box("顶板", [*center, H + 0.05], [W + 0.14, D + 0.14, 0.10], [0.93, 0.93, 0.90], False)


def slab(name, wall, a, b, z0, z1, offset, thick, rgb):
    if b - a <= 1e-5 or z1 - z0 <= 1e-5:
        return
    pos = {
        "xmin": xmin + offset,
        "xmax": xmax - offset,
        "ymin": ymin + offset,
        "ymax": ymax - offset,
    }[wall]
    trav = (a + b) / 2
    zz = (z0 + z1) / 2
    return box(
        name,
        [pos, trav, zz] if wall.startswith("x") else [trav, pos, zz],
        [thick, b - a, z1 - z0] if wall.startswith("x") else [b - a, thick, z1 - z0],
        rgb,
        False,
    )


for wall in ("xmin", "xmax", "ymin", "ymax"):
    lo, hi = (ymin, ymax) if wall.startswith("x") else (xmin, xmax)
    parts = []
    for feature in spec["features"]:
        if feature["wall"] != wall:
            continue
        a, b = vec(feature["span"], 2).clip(lo, hi)
        c, d = vec(feature["z"], 2).clip(0, H)
        if b <= a or d <= c:
            raise ValueError("Invalid wall feature " + str(feature))
        parts.append((feature, a, b, c, d))
    openings = [p for p in parts if p[0]["kind"] in ("door", "window")]
    us = sorted({lo, hi} | {t for _, a, b, c, d in openings for t in (a, b)})
    vs = sorted({0.0, H} | {t for _, a, b, c, d in openings for t in (c, d)})
    for a, b in zip(us, us[1:]):
        for c, d in zip(vs, vs[1:]):
            if any(
                l < (a + b) / 2 < r and bottom < (c + d) / 2 < top
                for _, l, r, bottom, top in openings
            ):
                continue
            slab("墙 " + wall, wall, a, b, c, d, -0.05, 0.1, [0.89, 0.89, 0.86])
    for feat, a, b, c, d in parts:
        kind = feat["kind"]
        col = feat["rgb"]
        trim = [0.28, 0.29, 0.28]
        panel = slab(kind, wall, a, b, c, d, 0.027, 0.045, col)
        if kind == "window":
            glow = panel.data.materials[0].copy()
            panel.data.materials[0] = glow
            bs = glow.node_tree.nodes["Principled BSDF"]
            bs.inputs["Emission Color"].default_value = (0.9, 0.94, 1, 1)
            bs.inputs["Emission Strength"].default_value = 1.05
        for edge in np.linspace(a, b, 4) if kind == "window" else (a, b):
            slab(
                kind + " 立框",
                wall,
                edge - 0.016,
                edge + 0.016,
                c,
                d,
                0.062,
                0.033,
                trim,
            )
        for edge in (c, d):
            slab(
                kind + " 横框",
                wall,
                a,
                b,
                edge - 0.016,
                edge + 0.016,
                0.062,
                0.033,
                trim,
            )


def geom(o, dg, triangles=False):
    e = o.evaluated_get(dg)
    m = e.to_mesh()
    coords = np.empty(len(m.vertices) * 3, dtype="f4")
    m.vertices.foreach_get("co", coords)
    M = np.array(e.matrix_world)
    points = coords.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    if triangles:
        m.calc_loop_triangles()
        tree = BVHTree.FromPolygons(
            points.tolist(),
            [tuple(t.vertices) for t in m.loop_triangles],
            all_triangles=True,
        )
    e.to_mesh_clear()
    return tree if triangles else np.array([points.min(0), points.max(0)])


def bounds(boxes):
    return np.array(
        [np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)]
    )


target = templates
catalog = {}
for key, asset in spec["assets"].items():
    parts = []
    if not 1 <= len(asset["parts"]) <= 120:
        raise ValueError("Invalid asset parts count")
    for p in asset["parts"]:
        if p["type"] == "box":
            o = box(p["name"], p["center"], p["size"], p["rgb"])
        elif p["type"] == "tube":
            o = tube(p)
        elif p["type"] == "shell":
            o = shell(p)
        else:
            raise ValueError("Unknown component type " + p["type"])
        parts.append(o)
    bpy.context.view_layer.update()
    bb = bounds([geom(o, bpy.context.evaluated_depsgraph_get()) for o in parts])
    extent = bb[1] - bb[0]
    offset = np.zeros(3)
    scale = np.ones(3)
    role = asset["role"]
    if role in ("chair", "desk"):
        if any(extent <= 1e-6):
            raise ValueError("Degenerate " + key)
        offset = np.r_[(bb[0, :2] + bb[1, :2]) / 2, bb[0, 2]]
        if role == "chair":
            for j, dim in enumerate(
                ("chair_width_m", "chair_depth_m", "chair_height_m")
            ):
                if dim in dims:
                    scale[j] = dims[dim] / extent[j]
        elif "desk_height_m" in dims:
            scale[2] = dims["desk_height_m"] / extent[2]
    catalog[key] = (parts, offset, scale, role)
target = furniture
groups = {}
roles = {}
for run in spec["runs"]:
    n = run["count"]
    key = run["asset"]
    parts, offset, scale, role = catalog[key]
    if not isinstance(n, int) or not 1 <= n <= 100 or len(groups) + n > 400:
        raise ValueError("Invalid repeat count")
    start = vec(run["start"], 3)
    step = vec(run["step"], 3)
    for i in range(n):
        parent = obj(key + " 实例", None)
        parent.empty_display_size = 0.1
        parent.location = start + i * step
        parent.rotation_euler.z = math.radians(float(run["yaw_deg"]))
        parent.scale = scale
        parent["role"] = role
        children = []
        for p in parts:
            copy = p.copy()
            furniture.objects.link(copy)
            copy.parent = parent
            copy.location = np.array(p.location) - offset
            children.append(copy)
        groups[parent.name] = children
        roles[parent.name] = role
for o in list(templates.objects):
    bpy.data.objects.remove(o, do_unlink=True)
bpy.data.collections.remove(templates)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
boxes = {o: geom(o, dg) for parts in groups.values() for o in parts}
gb = {k: bounds([boxes[o] for o in parts]) for k, parts in groups.items()}
for name, bb in gb.items():
    part_size = bb[1] - bb[0]
    if np.any(part_size > np.array([W, D, H]) + 0.02):
        raise ValueError("Asset too large for room: " + name)
    lower = np.array([xmin, ymin, 0.0]) - bb[0]
    upper = np.array([xmax, ymax, H]) - bb[1]
    delta = np.maximum(lower, np.minimum(upper, np.zeros(3)))
    if roles[name] in ("chair", "desk"):
        delta[2] = -bb[0, 2]
    if np.any(abs(delta) > 1e-6):
        parent = bpy.data.objects[name]
        parent.location = np.array(parent.location) + delta
        bpy.context.view_layer.update()
        for child in groups[name]:
            boxes[child] = geom(child, dg)
        gb[name] = bounds([boxes[o] for o in groups[name]])


def overlap(a, b):
    return np.all(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]) > 0.001)


trees = {}


def tree(o):
    if o not in trees:
        trees[o] = geom(o, dg, True)
    return trees[o]


def intersect(a, b):
    return overlap(gb[a], gb[b]) and any(
        tree(p).overlap(tree(q))
        for p in groups[a]
        for q in groups[b]
        if overlap(boxes[p], boxes[q])
    )


def priority(k):
    if roles[k] == "chair":
        return 3
    if gb[k][0, 2] > H * 0.60 and gb[k][1, 2] < H - 0.035:
        return 2
    return 0 if roles[k] == "other" else 1


fixed = []
moves = {}
for name in sorted(groups, key=priority):
    if any(intersect(name, k) for k in fixed):
        root = bpy.data.objects[name]
        origin = np.array(root.location)
        # Test short displacements from the fitted position and preserve calibrated heights.
        offsets = (
            [(0, 0, -i * 0.025) for i in range(1, 25)]
            if gb[name][0, 2] > H * 0.60
            else sorted(
                (
                    (i * 0.035, j * 0.035, 0)
                    for i in range(-11, 12)
                    for j in range(-11, 12)
                    if i or j
                ),
                key=lambda v: v[0] ** 2 + v[1] ** 2,
            )
        )
        for offset in [*offsets, (0.0, 0.0, 0.0)]:
            root.location = origin + offset
            bpy.context.view_layer.update()
            for child in groups[name]:
                boxes[child] = geom(child, dg)
                trees.pop(child, None)
            gb[name] = bounds([boxes[o] for o in groups[name]])
            bb = gb[name]
            if np.any(bb[0] < np.array([xmin, ymin, 0]) - 0.002) or np.any(
                bb[1] > np.array([xmax, ymax, H]) + 0.002
            ):
                continue
            if not any(intersect(name, k) for k in fixed):
                moves[name] = list(offset)
                break
    fixed.append(name)
(out / "placement_corrections.json").write_text(
    json.dumps(moves, ensure_ascii=False, indent=2), encoding="utf8"
)
collisions = []
for a, b in itertools.combinations(groups, 2):
    if not overlap(gb[a], gb[b]):
        continue
    if intersect(a, b):
        collisions.append([a, b])
floor_objects = {k: v for k, v in gb.items() if roles[k] in ("chair", "desk")}
report = {
    "floor_support_gap_m": {k: float(v[0, 2]) for k, v in floor_objects.items()},
    "instances": {k: list(roles.values()).count(k) for k in set(roles.values())},
    "outside_room": [
        k
        for k, b in gb.items()
        if np.any(b[0] < np.array([xmin, ymin, 0]) - 0.015)
        or np.any(b[1] > np.array([xmax, ymax, H]) + 0.015)
    ],
    "instance_intersections": collisions,
    "collision_method": "All distinct generated asset instances: AABB prune, evaluated triangle surface intersection (1 mm broad-phase tolerance); architecture excluded.",
}
(out / "geometry.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
)

target = cameras


def cam(name, eye, aim, mm):
    data = bpy.data.cameras.new(name)
    data.lens = mm
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36
    data.clip_start = 0.03
    data.clip_end = 100
    o = obj(name, data)
    o.location = eye
    o.rotation_euler = (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    return o


novel = [
    cam("后排斜视", (xmax - 0.5, ymin + 0.45, 1.58), (*center, 1.15), 20),
    cam("前排回望", (xmin + 0.7, ymax - 0.48, 1.70), (*center, 0.82), 20),
    cam("桌腿低视", (xmax - 0.65, ymin + 0.52, 0.56), (*center, 0.4), 23),
]
held = json.loads((out / "heldout.json").read_text())
photo_cams = {}
for n, h in held.items():
    c = h["camera"]
    f, cx, cy, *_ = c["params"]
    o = cam(n, (0, 0, 0), (0, 1, 0), f * 36 / c["width"])
    o.matrix_world = Matrix((np.array(h["pose"]) @ np.diag([1, -1, -1, 1])).tolist())
    o.data.shift_x = (c["width"] / 2 - cx) / c["width"]
    o.data.shift_y = (cy - c["height"] / 2) / c["width"]
    photo_cams[n] = o
for i, (fx, fy) in enumerate([(a, b) for a in (0.2, 0.5, 0.8) for b in (0.22, 0.77)]):
    d = bpy.data.lights.new(f"天光 {i}", "AREA")
    d.energy = 105
    d.shape = "DISK"
    d.size = min(W, D) * 0.43
    o = obj(d.name, d)
    o.location = (xmin + fx * W, ymin + fy * D, H - 0.08)
scene.world = bpy.data.worlds.new("World")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (
    0.82,
    0.85,
    0.91,
    1,
)
scene.render.engine = "CYCLES"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    if any(d.use for d in prefs.devices):
        scene.cycles.device = "GPU"
except (TypeError, RuntimeError):
    pass
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.camera = novel[0]
scene.render.resolution_x = 900
scene.render.resolution_y = 600
scene["generated_layout"] = "See scene.json and design_call.json"
scene["units"] = "metres"
bpy.context.preferences.filepaths.save_version = 0
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
bpy.ops.wm.save_as_mainfile(filepath=str(out / "classroom.blend"), compress=True)
renders = out / "renders"
renders.mkdir(exist_ok=True)
scene.use_nodes = True
nt = scene.node_tree
nt.nodes.clear()
scene.view_layers[0].use_pass_z = True
rl = nt.nodes.new("CompositorNodeRLayers")
comp = nt.nodes.new("CompositorNodeComposite")
nt.links.new(rl.outputs["Image"], comp.inputs[0])
depth = nt.nodes.new("CompositorNodeOutputFile")
depth.base_path = str(out / "depth")
depth.format.file_format = "OPEN_EXR"
depth.format.color_depth = "32"
nt.links.new(rl.outputs["Depth"], depth.inputs[0])
for name, o, w, h in [(f"new_{i + 1}", o, 900, 600) for i, o in enumerate(novel)] + [
    (Path(n).stem, o, held[n]["camera"]["width"] // 2, held[n]["camera"]["height"] // 2)
    for n, o in photo_cams.items()
]:
    scene.camera = o
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.filepath = str(renders / (name + ".png"))
    depth.file_slots[0].path = name + "_z_"
    bpy.ops.render.render(write_still=True)
print("Exported", len(groups), "instances and", len(novel) + len(photo_cams), "views.")
