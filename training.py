"""Transfer synthetic supervision to an optional SSH GPU worker and verify its export."""

import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from train_worker import check_ply, digest


def train(root, config, steps):
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    folder = root / "training"
    folder.mkdir(exist_ok=True)
    source = root / "dataset"
    with zipfile.ZipFile(folder / "dataset.tmp", "w", zipfile.ZIP_STORED) as z:
        for p in sorted((source / "images").glob("*.png")):
            z.write(p, p.relative_to(source).as_posix())
        for name in ("cameras", "images", "points3D"):
            p = source / "sparse" / "0" / (name + ".bin")
            z.write(p, p.relative_to(source).as_posix())
    (folder / "dataset.tmp").replace(folder / "dataset.zip")
    runtime = {
        k: cfg[k] for k in ("gsplat", "python", "env", "prepend_path") if k in cfg
    }
    runtime["steps"] = steps
    settings = folder / "runtime.json"
    settings.write_text(json.dumps(runtime), encoding="utf8")
    worker = Path(__file__).with_name("train_worker.py").resolve()
    transport = cfg.get("transport", "local")
    if transport == "local":
        subprocess.run(
            [sys.executable, str(worker), str(folder), str(settings)], check=True
        )
    elif transport in ("ssh", "wsl-ssh"):
        host = cfg["host"]
        base = cfg["work_root"]
        if not re.fullmatch(r"[\w.@:-]+", host) or host.startswith("-"):
            raise ValueError("Invalid SSH host")
        if not re.fullmatch(r"/[\w./-]+", base) or ".." in base.split("/"):
            raise ValueError("Use an absolute SSH work_root without spaces")
        tag = hashlib.sha256(
            "".join(
                digest(p) for p in (folder / "dataset.zip", settings, worker)
            ).encode()
        ).hexdigest()[:20]
        remote = base.rstrip("/") + "/classroom-" + tag
        prefix = ["wsl", "--exec"] if transport == "wsl-ssh" else []
        flags = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
        if cfg.get("control_path"):
            flags += ["-o", "ControlPath=" + cfg["control_path"]]
        ssh = prefix + ["ssh", *flags, host]
        scp = prefix + ["scp", *flags]

        def local(p):
            if not prefix:
                return str(p)
            return subprocess.check_output(
                prefix + ["wslpath", "-a", "-u", str(p)], text=True
            ).strip()

        subprocess.run(ssh + [f"mkdir -p {remote}"], check=True)
        if subprocess.run(ssh + [f"test -s {remote}/result.zip"]).returncode:
            subprocess.run(
                scp
                + [
                    local(worker),
                    local(settings),
                    local(folder / "dataset.zip"),
                    host + ":" + remote + "/",
                ],
                check=True,
            )
            python = shlex.quote(cfg["python"])
            command = f"cd {remote} && flock -x job.lock sh -c " + shlex.quote(
                f"test -s result.zip || {python} train_worker.py . runtime.json || {{ tail -c 4000 train.log >&2; exit 1; }}"
            )
            subprocess.run(ssh + [command], check=True)
        subprocess.run(
            scp + [host + ":" + remote + "/result.zip", local(folder / "download.tmp")],
            check=True,
        )
        (folder / "download.tmp").replace(folder / "result.zip")
    else:
        raise ValueError("transport must be local, ssh or wsl-ssh")
    with zipfile.ZipFile(folder / "result.zip") as z:
        for name in z.namelist():
            if name in ("classroom_3dgs.ply", "training.json") or re.fullmatch(
                r"validation_\d+\.png", name
            ):
                with z.open(name) as src, (folder / (name + ".tmp")).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                (folder / (name + ".tmp")).replace(folder / name)
    report = json.loads((folder / "training.json").read_text())
    ply = folder / "classroom_3dgs.ply"
    if digest(ply) != report["sha256"] or check_ply(ply) != report["gaussians"]:
        raise ValueError("Downloaded Gaussian PLY failed verification")
