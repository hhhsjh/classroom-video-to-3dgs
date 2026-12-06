"""Prepare geometric evidence and request an editable, bounded scene description."""

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from metric import read, save


def floor_plans(root, bounds, dims):
    cloud = np.load(root / "cloud.npz")
    points, rgb = cloud["xyz"], cloud["rgb"]
    xmin, xmax, ymin, ymax, ceiling = bounds
    scale = 650 / max(xmax - xmin, ymax - ymin)
    width, height = (
        math.ceil((xmax - xmin) * scale) + 70,
        math.ceil((ymax - ymin) * scale) + 68,
    )

    def pixel(x, y):
        return int(45 + (x - xmin) * scale), int(26 + (ymax - y) * scale)

    paths = []
    desk = dims.get("desk_height_m", 0.75)
    for label, low, high in [
        ("floor", -0.05, 0.32),
        ("desk", desk - 0.06, desk + 0.05),
        ("back", desk + 0.05, max(desk + 0.25, dims.get("chair_height_m", 0.9) + 0.10)),
        ("walls", 1.05, min(ceiling, 2.75)),
    ]:
        im = Image.new("RGB", (width, height), (245, 245, 245))
        draw = ImageDraw.Draw(im)
        draw.text(
            (6, 5), f"{label} | Z {low:.2f} to {high:.2f} m | +Y up", fill="black"
        )
        for x in range(math.ceil(xmin), math.ceil(xmax)):
            u, _ = pixel(x, 0)
            draw.line((u, 24, u, height - 32), fill="#c5c5c5")
            if x % 2 == 0:
                draw.text((u - 6, height - 28), str(x), fill="black")
        for y in range(math.ceil(ymin), math.ceil(ymax)):
            _, v = pixel(0, y)
            draw.line((44, v, width - 15, v), fill="#c5c5c5")
            if y % 2 == 0:
                draw.text((7, v - 5), str(y), fill="black")
        mask = (points[:, 2] >= low) & (points[:, 2] <= high)
        for (x, y, _), color in zip(points[mask], rgb[mask]):
            u, v = pixel(x, y)
            draw.ellipse((u - 1, v - 1, u + 1, v + 1), fill=tuple(map(int, color)))
        path = root / "evidence" / f"plan_{label}.jpg"
        im.save(path, quality=94)
        paths.append(path)
    return paths


def validate(scene):
    roles = set()
    if not isinstance(scene["assets"], dict) or not 1 <= len(scene["assets"]) <= 80:
        raise ValueError("Invalid assets")
    for asset in scene["assets"].values():
        if (
            asset["role"] not in ("chair", "desk", "other")
            or not 1 <= len(asset["parts"]) <= 120
        ):
            raise ValueError("Invalid asset role or parts")
        for part in asset["parts"]:
            keys = {
                "box": ("center", "size"),
                "tube": ("radius", "path"),
                "shell": ("profile", "thickness"),
            }[part["type"]]
            for key in (*keys, "rgb"):
                data = np.asarray(part[key], dtype=float)
                if (
                    not data.size
                    or not np.isfinite(data).all()
                    or abs(data).max() > 100
                ):
                    raise ValueError("Invalid component values")
            if not isinstance(part["name"], str):
                raise ValueError("Expected part name")
    total = 0
    centers = {}
    for run in scene["runs"]:
        count = run["count"]
        if type(count) != int or not 1 <= count <= 100:
            raise ValueError("Invalid repeat count")
        total += count
        roles.add(scene["assets"][run["asset"]]["role"])
        for key in ("start", "step"):
            v = np.asarray(run[key], float)
            if v.shape != (3,) or not np.isfinite(v).all():
                raise ValueError("Invalid position")
        role = scene["assets"][run["asset"]]["role"]
        if role in ("chair", "desk"):
            previous = centers.setdefault(role, [])
            for i in range(count):
                pos = np.array(run["start"])[:2] + i * np.array(run["step"])[:2]
                if any(np.linalg.norm(pos - q) < 0.26 for q in previous):
                    raise ValueError(
                        "Coincident furniture rows; enumerate distinct visible rows and clear duplicates"
                    )
                previous.append(pos)
        if not math.isfinite(float(run["yaw_deg"])):
            raise ValueError("Invalid yaw")
    if total > 400 or not {"desk", "chair"} <= roles:
        raise ValueError(
            "Expected a classroom with desks and chairs, at most 400 instances"
        )
    xmin, xmax, ymin, ymax, h = scene["room"]
    for f in scene["features"]:
        wall = f["wall"]
        if f["kind"] in ("whiteboard", "chalkboard"):
            f["label"] = f["kind"]
            f["kind"] = "board"
        if wall not in ("xmin", "xmax", "ymin", "ymax") or f["kind"] not in (
            "board",
            "window",
            "door",
        ):
            raise ValueError("Unknown wall feature")
        lo, hi = (ymin, ymax) if wall[0] == "x" else (xmin, xmax)
        for key, l, u in [("span", lo, hi), ("z", 0, h)]:
            a, b = map(float, f[key])
            if not math.isfinite(a + b) or min(b, u) - max(a, l) < 0.015:
                raise ValueError("Feature outside enclosure")
            f[key] = [max(a, l), min(b, u)]


def design(root, client):
    info = read(root / "metric.json")
    dims = read(root / "measurements.json")
    poses = read(root / "poses.json")
    plans = floor_plans(root, info["room"], dims)
    files = [root / "evidence" / name for name in info["model_frames"]]
    summary = {
        name: {
            "eye": np.round(np.asarray(poses[name]["pose"])[:3, 3], 2).tolist(),
            "forward": np.round(np.asarray(poses[name]["pose"])[:3, 2], 2).tolist(),
        }
        for name in info["model_frames"]
    }
    prompt = Path(__file__).with_name("scene_prompt.txt").read_text(encoding="utf8")
    prompt += "\nMetric calibration and observed evidence:\n" + json.dumps(
        {
            "room": info["room"],
            "measurements": dims,
            "wall_feature_observations": info["wall_marks"],
            "camera_poses": summary,
        }
    )
    for attempt in range(2):
        raw_path = root / f"design_raw_{attempt}.json"
        if not raw_path.exists():
            save(
                raw_path,
                client.ask(
                    prompt,
                    files + plans,
                    root
                    / ("design_call.json" if not attempt else "design_retry_call.json"),
                ),
            )
        scene = read(raw_path)
        try:
            scene["room"] = info["room"]
            validate(scene)
            # Keep adjacent writing boards from occupying the same wall panel.
            for a in scene["features"]:
                for b in scene["features"]:
                    if (
                        a is b
                        or a["kind"] != "board"
                        or b["kind"] != "board"
                        or a["wall"] != b["wall"]
                    ):
                        continue
                    if (
                        a["span"][0] < b["span"][0] < a["span"][1]
                        and b["span"][1] > a["span"][0]
                    ):

                        def marked_center(f):
                            votes = [
                                q[1]
                                for q in info["wall_marks"].get(f.get("label"), [])
                                if q[0] == f["wall"]
                            ]
                            return np.median(votes) if votes else np.mean(f["span"])

                        split = float((marked_center(a) + marked_center(b)) / 2)
                        split = max(
                            a["span"][0] + 0.05, min(b["span"][1] - 0.05, split)
                        )
                        a["span"][1] = split
                        b["span"][0] = split
            save(root / "scene.json", scene)
            return
        except (ValueError, KeyError, TypeError) as exc:
            if attempt:
                raise
            prompt += (
                "\nReturn a fresh complete design. The previous response failed this check: "
                + str(exc)
            )
