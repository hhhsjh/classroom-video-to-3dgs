"""Ground metric scale in measured surfaces and multiview feature tracks."""

import json
from pathlib import Path
import cv2
import numpy as np
import pycolmap as pc
from PIL import Image, ImageDraw

ANNOTATE = """Inspect these numbered original video frames. Locate physical surfaces accurately in normalized [0,1] image coordinates (top left origin), using each file name exactly. Return JSON {"views":{"f0000000.jpg":{"floor":[polygon,...],"desk":[polygon,...],"front":[polygon,...],"tile_edges":[[[u1,v1],[u2,v2]],...],"features":[{"label":"window|door|chalkboard|whiteboard","uv":[u,v]},...]}}}. Each polygon is a list of 3-8 [u,v] points. Floor means a small patch on the actual exposed floor with tile/grout texture; desk means only horizontal TOP surfaces of student desks, preferably patches with trackable edges, never floor, chairs or lectern. Front means writing-board/teaching wall surface. Include multiple small credible polygons when possible. tile_edges are pairs of adjacent physical grout intersections exactly one square tile apart on the floor. Include ONLY if both endpoints are clear. Do not invent invisible features. Omit categories that are invisible. Include feature marks for each visible relevant architectural feature. Mark all usable frames. JSON only."""


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def unit(a):
    return a / np.linalg.norm(a)


def pose(im):
    rigid = im.cam_from_world().inverse()
    return np.asarray(rigid.translation), rigid.rotation.matrix()


def select(root, rec):
    ims = sorted((i for i in rec.images.values() if i.has_pose), key=lambda i: i.name)
    eyes = np.array([pose(i)[0] for i in ims])
    dirs = np.array([pose(i)[1][:, 2] for i in ims])
    span = max(
        np.linalg.norm(
            np.percentile(eyes, 90, axis=0) - np.percentile(eyes, 10, axis=0)
        ),
        1e-5,
    )
    chosen = [len(ims) // 2]
    dist = np.full(len(ims), np.inf)
    while len(chosen) < min(23, len(ims)):
        i = chosen[-1]
        dist = np.minimum(
            dist,
            np.linalg.norm(eyes - eyes[i], axis=1) / span + 0.65 * (1 - dirs @ dirs[i]),
        )
        dist[chosen] = -1
        chosen.append(int(dist.argmax()))
    held = chosen[3::7][:3]
    obs = [ims[i] for i in chosen if i not in held]
    folder = root / "evidence"
    folder.mkdir(exist_ok=True)
    for im in obs:
        with Image.open(root / "photos" / im.name) as photo:
            photo.thumbnail((700, 850))
            photo.convert("RGB").save(folder / im.name, quality=88)
    return obs, [ims[i] for i in held]


def anchor_data(rec, obs, labels):
    def coordinates(value):
        if isinstance(value, str):
            return [float(i) for i in value.strip("[]() ").split(",")]
        if isinstance(value, list):
            return [coordinates(i) for i in value]
        return value

    per = {"floor": [], "desk": [], "front": []}
    rays = []
    marks = []
    for im in obs:
        data = labels.get("views", {}).get(im.name, {})
        camera = rec.camera(im.camera_id)
        size = np.array([camera.width, camera.height])
        eye, R = pose(im)
        pixels = []
        xyz = []
        for point in im.points2D:
            if point.has_point3D():
                pt = rec.point3D(point.point3D_id)
                if pt.track.length() >= 3 and pt.error <= 3:
                    pixels.append(point.xy / size)
                    xyz.append(pt.xyz)
        if not pixels:
            continue
        pixels = np.array(pixels)
        xyz = np.array(xyz)

        def ray(uv):
            uv = np.asarray(coordinates(uv), dtype=float)
            if uv.shape != (2,) or not np.all((uv >= 0) & (uv <= 1)):
                raise ValueError("Invalid normalized image coordinate")
            return unit(R @ np.r_[camera.cam_from_img(uv * size), 1.0])

        for kind in per:
            polys = coordinates(data.get(kind, []))
            if not isinstance(polys, list) or not polys:
                continue
            if np.asarray(polys[0], dtype=object).ndim == 1:
                polys = [polys]
            mask = np.zeros(len(xyz), bool)
            for poly in polys:
                arr = np.asarray(poly, np.float32)
                if (
                    arr.ndim != 2
                    or arr.shape[1] != 2
                    or len(arr) < 3
                    or not np.isfinite(arr).all()
                ):
                    continue
                mask |= np.array(
                    [cv2.pointPolygonTest(arr, tuple(p), False) >= 0 for p in pixels]
                )
            if mask.any():
                per[kind].append((im.name, xyz[mask]))
        for edge in data.get("tile_edges", []):
            if len(edge) == 2:
                rays.append((im.name, eye, ray(edge[0]), ray(edge[1])))
        for mark in data.get("features", []):
            if isinstance(mark, dict) and mark.get("label") in (
                "window",
                "door",
                "chalkboard",
                "whiteboard",
            ):
                marks.append((im.name, mark["label"], eye, ray(mark["uv"])))
    return per, rays, marks


def fit_floor(group, prior, tol):
    if len(group) < 2:
        raise ValueError(
            "Floor needs triangulated support from multiple annotated frames"
        )
    points = np.unique(np.concatenate([p for _, p in group]), axis=0)
    rng = np.random.default_rng(17)
    if len(points) < 12:
        raise ValueError("Insufficient floor tracks")
    best = np.zeros(len(points), bool)
    for _ in range(1800):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        norm = np.cross(b - a, c - a)
        if np.linalg.norm(norm) < 1e-9:
            continue
        norm = unit(norm)
        if abs(norm @ prior) < 0.65:
            continue
        mask = np.abs((points - a) @ norm) < tol
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < 12:
        raise ValueError("Floor plane has too few inliers")
    p = points[best]
    center = p.mean(0)
    n = np.linalg.svd(p - center, full_matrices=False)[2][-1]
    if n @ prior < 0:
        n = -n
    names = [name for name, pts in group if np.sum(abs((pts - center) @ n) < tol) >= 3]
    if len(names) < 2:
        raise ValueError("Floor fit only supported by one camera")
    return n, center, len(p), names


def solve(root, m, client):
    rec = pc.Reconstruction(root / "sparse/0")
    obs, held = select(root, rec)
    folder = root / "evidence"
    labels = root / "landmarks.json"
    if not labels.exists():
        from concurrent.futures import ThreadPoolExecutor

        def label_batch(start):
            path = root / f"landmark_batch_{start}.json"
            if not path.exists():
                images = [folder / i.name for i in obs[start : start + 4]]
                result = client.ask(
                    ANNOTATE, images, root / f"landmark_call_{start}.json"
                )
                if not isinstance(result.get("views"), dict):
                    raise ValueError("Missing landmark views")
                save(path, result["views"])
            return read(path)

        with ThreadPoolExecutor(max_workers=2) as pool:
            merged = {
                k: v
                for batch in pool.map(label_batch, range(0, len(obs), 4))
                for k, v in batch.items()
            }
        save(labels, {"views": merged})
    per, rays, marks = anchor_data(rec, obs, read(labels))
    allxyz = np.asarray([p.xyz for p in rec.points3D.values() if p.error < 3])
    allimgs = [im for im in rec.images.values() if im.has_pose]
    eyes = np.array([pose(im)[0] for im in allimgs])
    up = unit(np.median(np.array([-pose(i)[1][:, 1] for i in allimgs]), axis=0))
    span = np.linalg.norm(
        np.percentile(eyes, 95, axis=0) - np.percentile(eyes, 5, axis=0)
    )
    tol = max(0.004 * span, 1e-5)
    z, origin, n, names = fit_floor(per["floor"], up, tol)
    scales = {}
    support = {}
    if m.get("desk_height_m") and len(per["desk"]) >= 2:
        heights = np.concatenate([(pts - origin) @ z for _, pts in per["desk"]])
        heights = heights[
            (heights > 4 * tol) & (heights < np.median((eyes - origin) @ z) * 1.1)
        ]
        if len(heights) > 8:
            # Parallel tabletop mode, independently checked on each annotated image.
            med = max(
                heights[:: max(1, len(heights) // 300)],
                key=lambda v: np.count_nonzero(abs(heights - v) < tol * 1.8),
            )
            d = []
            for _, pts in per["desk"]:
                h = (pts - origin) @ z
                local = h[abs(h - med) < tol * 2.0]
                if len(local) >= 3:
                    d.append(float(np.median(local)))
            if len(d) >= 2:
                scales["desk"] = float(m["desk_height_m"] / np.median(d))
                support["desk_views"] = len(d)
    if m.get("floor_tile_m"):
        spans = {}
        for name, eye, r1, r2 in rays:
            if min(-r1 @ z, -r2 @ z) < 0.12:
                continue
            d = (origin - eye) @ z
            length = np.linalg.norm(d * r1 / (r1 @ z) - d * r2 / (r2 @ z))
            if length > tol:
                spans.setdefault(name, []).append(length)
        vals = np.array([np.median(v) for v in spans.values()])
        if (
            len(vals) >= 2
            and np.median(abs(vals - np.median(vals))) / np.median(vals) < 0.18
        ):
            scales["tile"] = float(m["floor_tile_m"] / np.median(vals))
            support["tile_views"] = len(vals)
    if not scales:
        raise ValueError(
            "No reliable metric anchor. Ensure tabletops and textured floor or measured tile edges are clearly visible from several positions."
        )
    if len(scales) > 1 and max(scales.values()) / min(scales.values()) > 1.35:
        raise ValueError(
            f"Independent metric anchors disagree: {scales}. Inspect landmarks.json or recapture."
        )
    scale = scales.get("desk", scales.get("tile"))
    # Fit horizontal Manhattan directions by recurring coordinates on vertical structures.
    first = unit(np.cross(z, np.eye(3)[np.argmin(abs(z))]))
    second = np.cross(z, first)
    cloud = (allxyz - origin) * scale
    wall = cloud[(cloud @ z > 0.9) & (cloud @ z < 2.6)]
    if len(wall) < 100:
        wall = cloud

    def concentration(angle):
        x = np.cos(angle) * first + np.sin(angle) * second
        y = np.cross(z, x)
        score = 0.0
        for axis in (x, y):
            h = wall @ axis
            lo, hi = np.percentile(h, [1, 99])
            counts, _ = np.histogram(h, bins=np.arange(lo, hi + 0.065, 0.065))
            score += (counts.astype(float) ** 2).sum()
        return score

    angle = max(np.linspace(0, np.pi / 2, 91), key=concentration)
    x = first * np.cos(angle) + second * np.sin(angle)
    y = np.cross(z, x)
    directions = [
        ray for _, label, _, ray in marks if label in ("chalkboard", "whiteboard")
    ]
    if directions:
        v = np.mean(directions, axis=0)
        y = max([x, -x, y, -y], key=lambda a: a @ v)
        x = np.cross(y, z)
    axes = np.array([x, y, z])
    orig = (
        origin + np.median((eyes - origin) @ x) * x + np.median((eyes - origin) @ y) * y
    )
    cloud = (allxyz - orig) @ axes.T * scale
    eye_m = (eyes - orig) @ axes.T * scale
    lim = []
    for k in (0, 1):
        lim.extend(
            [
                float(min(np.percentile(cloud[:, k], 1), eye_m[:, k].min() - 0.15)),
                float(max(np.percentile(cloud[:, k], 99), eye_m[:, k].max() + 0.15)),
            ]
        )
    room = lim + [float(np.percentile(cloud[:, 2], 99.6))]
    if min(room[1] - room[0], room[3] - room[2]) < 2 or not 2 < room[4] < 12:
        raise ValueError(
            f"Unreasonable metric bounds {room}; inspect landmarks and scale"
        )
    walls = {}
    for name, label, eye, ray in marks:
        p = (eye - orig) @ axes.T * scale
        d = axes @ ray
        hits = []
        for k, side in enumerate(("xmin", "xmax", "ymin", "ymax")):
            j = k // 2
            if abs(d[j]) < 0.03:
                continue
            t = (room[k] - p[j]) / d[j]
            q = p + t * d
            if (
                t > 0
                and room[0] - 0.01 <= q[0] <= room[1] + 0.01
                and room[2] - 0.01 <= q[1] <= room[3] + 0.01
                and 0 < q[2] < room[4]
            ):
                hits.append((t, side, float(q[1 - j]), float(q[2])))
        if hits:
            _, side, s, h = min(hits)
            walls.setdefault(label, []).append([side, round(s, 2), round(h, 2), name])
    poses = {}
    for im in allimgs:
        eye, R = pose(im)
        C = np.eye(4)
        C[:3, :3] = axes @ R
        C[:3, 3] = (eye - orig) @ axes.T * scale
        cam = rec.camera(im.camera_id)
        poses[im.name] = {
            "pose": C.tolist(),
            "camera": {
                "model": cam.model_name,
                "width": cam.width,
                "height": cam.height,
                "params": cam.params.tolist(),
            },
        }
    save(root / "poses.json", poses)
    save(root / "heldout.json", {im.name: poses[im.name] for im in held})
    save(
        root / "metric.json",
        dict(
            scale_m_per_sfm_unit=scale,
            scales=scales,
            support=support,
            floor_inlier_points=n,
            floor_support_frames=names,
            axes=axes.tolist(),
            origin=orig.tolist(),
            room=room,
            wall_marks=walls,
            model_frames=[i.name for i in obs],
        ),
    )
    np.savez_compressed(
        root / "cloud.npz",
        xyz=cloud.astype("f4"),
        rgb=np.array(
            [p.color for p in rec.points3D.values() if p.error < 3], dtype="u1"
        ),
    )
