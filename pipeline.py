"""Classroom video to editable Blender geometry and metric 3D Gaussian splats."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from filelock import FileLock, Timeout
from train_worker import digest

HERE = Path(__file__).resolve().parent
STAGES = ("sfm", "metric", "design", "mesh", "dataset", "train")
FILES = {
    "sfm": [
        "frames.json",
        "sfm.json",
        "sparse/0/cameras.bin",
        "sparse/0/images.bin",
        "sparse/0/points3D.bin",
    ],
    "metric": ["metric.json", "cloud.npz", "poses.json", "heldout.json"],
    "design": ["scene.json"],
    "mesh": [
        "classroom.blend",
        "classroom_mesh.ply",
        "mesh_parts.json",
        "geometry.json",
        "saved_check.json",
        "renders/new_1.png",
    ],
    "dataset": [
        "dataset/dataset_check.json",
        "dataset/views.json",
        "dataset/sparse/0/points3D.bin",
    ],
    "train": ["training/classroom_3dgs.ply", "training/training.json"],
}


def measurements(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    keys = {
        "desk_height_m",
        "floor_tile_m",
        "chair_height_m",
        "chair_width_m",
        "chair_depth_m",
    }
    if (
        not isinstance(value, dict)
        or set(value) - keys
        or not ({"desk_height_m", "floor_tile_m"} & set(value))
    ):
        raise ValueError(
            "Supply desk_height_m or floor_tile_m; see examples/measurements.json for all supported fields"
        )
    if any(
        type(n) not in (int, float) or not math.isfinite(n) or not 0.01 < n < 5
        for n in value.values()
    ):
        raise ValueError(
            "Dimensions must be finite positive numbers in metres, between .01 and 5"
        )
    return value


def signature(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def store(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def blender(args, root, script, blend=None, extra=()):
    executable = args.blender or os.getenv("BLENDER_EXE")
    if not executable and args.train_config and args.train_config.is_file():
        machine = json.loads(args.train_config.read_text(encoding="utf-8-sig"))
        executable = machine.get("blender")
    executable = executable or shutil.which("blender")
    if not executable:
        raise RuntimeError("Set BLENDER_EXE or --blender to a Blender executable")
    command = [executable, "--background", "--factory-startup"]
    if blend:
        command.append(str(blend))
    command += ["--python-exit-code", "1", "--python", str(HERE / "blender" / script)]
    if extra:
        command += ["--", *map(str, extra)]
    log = root / (Path(script).stem + ".log")
    with log.open("wb") as f:
        rc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f"Blender {script} failed. See {log}")


def config(args, dims):
    provider = args.provider
    training = (
        digest(args.train_config)
        if args.train_config and args.train_config.is_file()
        else None
    )
    return {
        "sfm": {
            "version": 1,
            "video_sha256": digest(args.video),
            "max_frames": args.max_frames,
        },
        "metric": {
            "version": 1,
            "measurements": dims,
            "provider": provider,
            "model": args.model
            or (
                "deepseek-flash"
                if provider == "deepseek"
                else os.getenv("CLASSROOM_MODEL")
            ),
            "endpoint": args.base_url
            or (
                os.getenv("CLASSROOM_BASE_URL")
                if provider == "compatible"
                else "official"
            ),
        },
        "design": {"version": 1},
        "mesh": {"version": 1},
        "dataset": {"version": 1, "views": args.views},
        "train": {"version": 1, "steps": args.steps, "config_sha256": training},
    }


def record(root, stage, key):
    missing = [
        f
        for f in FILES[stage]
        if not (root / f).is_file() or not (root / f).stat().st_size
    ]
    if stage == "sfm" and not missing:
        frames = json.loads((root / "frames.json").read_text())
        missing.extend(
            v["name"] for v in frames if not (root / "photos" / v["name"]).is_file()
        )
    if stage == "dataset" and not missing:
        views = json.loads((root / "dataset/views.json").read_text())
        missing.extend(n for n in views if not (root / "dataset/images" / n).is_file())
    if stage == "train" and not missing:
        from train_worker import check_ply

        summary = json.loads((root / "training/training.json").read_text())
        ply = root / "training/classroom_3dgs.ply"
        if check_ply(ply) != summary["gaussians"] or digest(ply) != summary["sha256"]:
            raise ValueError("Gaussian file changed since training")
    if missing:
        raise RuntimeError("Missing stage products: " + ", ".join(missing))
    store(
        root / (".complete_" + stage + ".json"),
        {"signature": key, "outputs": FILES[stage]},
    )


def execute(args):
    root = (args.out or Path("runs") / args.video.stem).resolve()
    root.mkdir(parents=True, exist_ok=True)
    dims = measurements(args.measurements)
    settings = config(args, dims)
    if (
        not 18 <= args.max_frames <= 10000
        or not 16 <= args.views <= 4096
        or args.steps < 1
    ):
        raise ValueError(
            "Expected 18–10000 max frames, 16–4096 views, and positive steps"
        )
    if args.through == "train" and not settings["train"]["config_sha256"]:
        raise ValueError("Use --train-config or choose --through dataset")
    client = None
    try:
        lock = FileLock(str(root / ".pipeline.lock")).acquire(timeout=0)
    except Timeout:
        raise RuntimeError("Another pipeline is using this output folder") from None
    with lock:
        if not (root / "input.json").exists() and any(
            p.name != ".pipeline.lock" for p in root.iterdir()
        ):
            raise ValueError("Choose an empty output directory for a new run")
        manifest = (
            json.loads((root / "input.json").read_text())
            if (root / "input.json").exists()
            else {}
        )
        for stage in STAGES[: STAGES.index(args.through) + 1]:
            existing = manifest.get(stage)
            if existing is not None and existing != settings[stage]:
                raise ValueError(
                    f"{stage} inputs changed. Use a new --out to keep separate experiments."
                )
            manifest[stage] = settings[stage]
            store(root / "input.json", manifest)
            key = signature({s: settings[s] for s in STAGES[: STAGES.index(stage) + 1]})
            flag = root / (".complete_" + stage + ".json")
            if flag.exists():
                if json.loads(flag.read_text())["signature"] != key:
                    raise ValueError("Incompatible run state")
                record(root, stage, key)
                print(stage, "verified previous outputs", flush=True)
                continue
            print(stage, "running", flush=True)
            if stage == "sfm":
                from sfm import extract, reconstruct

                if not (root / "frames.json").exists():
                    extract(args.video, root, args.max_frames)
                reconstruct(root)
            if stage in ("metric", "design") and client is None:
                from vision import Vision

                client = Vision(
                    args.provider, args.model, args.base_url, args.use_dsh_key
                )
            if stage == "metric":
                from metric import solve

                store(root / "measurements.json", dims)
                solve(root, dims, client)
            elif stage == "design":
                from design import design

                design(root, client)
            elif stage == "mesh":
                blender(args, root, "build.py", extra=[root])
                from real_camera_check import sample

                sample(root)
                blender(args, root, "verify_saved.py", root / "classroom.blend")
                g = json.loads((root / "geometry.json").read_text(encoding="utf8"))
                if (
                    g["outside_room"]
                    or g["instance_intersections"]
                    or max(map(abs, g["floor_support_gap_m"].values()), default=0)
                    > 0.015
                ):
                    raise ValueError(
                        "Placement check failed. Inspect geometry.json and scene.json, correct the design and resume."
                    )
            elif stage == "dataset":
                from pack_dataset import build

                blender(
                    args,
                    root,
                    "capture.py",
                    root / "classroom.blend",
                    [root / "dataset", args.views],
                )
                build(root / "dataset")
            elif stage == "train":
                from training import train

                train(root, args.train_config, args.steps)
            record(root, stage, key)
    return root


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--measurements", type=Path, required=True)
    p.add_argument("--out", type=Path, help="Default: runs/<video stem>")
    p.add_argument("--provider", choices=["deepseek", "compatible"], default="deepseek")
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--use-dsh-key", action="store_true")
    p.add_argument("--blender")
    p.add_argument(
        "--train-config",
        type=Path,
        default=Path(
            os.getenv("CLASSROOM_TRAIN_CONFIG", HERE / "private/gpu.local.json")
        ),
    )
    p.add_argument("--through", choices=STAGES, default="train")
    p.add_argument("--max-frames", type=int, default=610)
    p.add_argument("--views", type=int, default=256)
    p.add_argument("--steps", type=int, default=7000)
    return p


if __name__ == "__main__":
    print(execute(parser().parse_args()))
