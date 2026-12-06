"""Run on the GPU host using its configured Python and gsplat v1.5.3 checkout."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def digest(path):
    with path.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else stream_digest(f)
        )


def stream_digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def check_ply(path):
    with path.open("rb") as f:
        header = []
        for _ in range(512):
            line = f.readline(512).decode("ascii").strip()
            if line == "end_header":
                break
            if not line:
                raise ValueError("Truncated Gaussian PLY header")
            header.append(line)
        else:
            raise ValueError("Invalid Gaussian PLY header")
        props = [l.split()[-1] for l in header if l.startswith("property float ")]
        count = int(
            next(l.split()[-1] for l in header if l.startswith("element vertex "))
        )
        required = {
            "x",
            "y",
            "z",
            "opacity",
            *(f"scale_{i}" for i in range(3)),
            *(f"rot_{i}" for i in range(4)),
            *(f"f_dc_{i}" for i in range(3)),
        }
        if (
            header[:2] != ["ply", "format binary_little_endian 1.0"]
            or count <= 0
            or not required <= set(props)
        ):
            raise ValueError("Invalid Gaussian attributes")
        if path.stat().st_size != f.tell() + 4 * len(props) * count:
            raise ValueError("Truncated Gaussian PLY")
    return count


def run(folder, config):
    cfg = json.loads(config.read_text(encoding="utf8"))
    env = dict(os.environ, **cfg.get("env", {}))
    if cfg.get("prepend_path"):
        env["PATH"] = os.pathsep.join(cfg["prepend_path"] + [env.get("PATH", "")])
    python = cfg.get("python", sys.executable)
    example = Path(cfg["gsplat"]).expanduser().resolve() / "examples"
    trainer = example / "simple_trainer.py"
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    data = folder / "dataset"
    with zipfile.ZipFile(folder / "dataset.zip") as z:
        for member in z.namelist():
            parts = Path(member).parts
            if (
                ".." in parts
                or Path(member).is_absolute()
                or parts[0] not in ("sparse", "images")
            ):
                raise ValueError("Invalid dataset archive")
        z.extractall(data)
    steps = int(cfg["steps"])
    results = folder / "results"
    command = [
        python,
        str(trainer),
        "default",
        "--data-dir",
        str(data),
        "--data-factor",
        "1",
        "--result-dir",
        str(results),
        "--no-normalize-world-space",
        "--disable-viewer",
        "--disable-video",
        "--test-every",
        "8",
        "--init-type",
        "sfm",
        "--max-steps",
        str(steps),
        "--eval-steps",
        str(steps),
        "--save-steps",
        str(steps),
        "--save-ply",
        "--ply-steps",
        str(steps),
    ]
    with (folder / "train.log").open("wb") as log:
        subprocess.run(
            command,
            check=True,
            cwd=example,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    ply = results / "ply" / f"point_cloud_{steps - 1}.ply"
    count = check_ply(ply)
    stats = json.loads(
        (results / "stats" / f"val_step{steps - 1:04d}.json").read_text()
    )
    if not all(math.isfinite(stats[k]) for k in ("psnr", "ssim", "lpips")):
        raise ValueError("Invalid held-out metrics")
    report = {
        "steps": steps,
        "gaussians": count,
        "sha256": digest(ply),
        "synthetic_holdout": stats,
    }
    with zipfile.ZipFile(folder / "result.tmp", "w", zipfile.ZIP_STORED) as z:
        z.write(ply, "classroom_3dgs.ply")
        z.writestr("training.json", json.dumps(report, indent=2))
        renders = sorted((results / "renders").glob(f"val_step{steps - 1}_*.png"))
        if not renders:
            renders = sorted((results / "renders").glob("val*.png"))
        for i, p in enumerate(renders[:4]):
            z.write(p, f"validation_{i}.png")
    (folder / "result.tmp").replace(folder / "result.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    run(args.folder.resolve(), args.config.resolve())
