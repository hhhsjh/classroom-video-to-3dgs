"""One-video entry point. Local observations and tuning, remote perception and PPO."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path
from .__main__ import HERE, save, solve, stage
from .observations import read_video, detect, load
from .metric import estimate


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quote(s):
    return shlex.quote(str(s))


class Server:
    """Use the user's SSH agent or existing ControlMaster. No password prompt or key export."""

    def __init__(self, cfg, job):
        self.cfg = cfg
        self.host = cfg["host"]
        if not re.fullmatch("[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", self.host):
            raise ValueError("Invalid SSH host")
        if not re.fullmatch("/[a-zA-Z0-9_./-]+", job) or ".." in job.split("/"):
            raise ValueError("Bad remote job path")
        self.job = job
        self.prefix = ["wsl.exe", "-d", cfg["wsl"], "--"] if cfg.get("wsl") else []
        self.opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20"]
        if cfg.get("control_path"):
            self.opts += ["-o", "ControlPath=" + cfg["control_path"]]

    def shell(self, script):
        command = self.prefix + ["ssh", *self.opts, self.host, "bash -s"]
        inp = "set -eu\numask 077\njob=" + quote(self.job) + "\n" + script + "\n"
        return (
            subprocess.run(command, input=inp.encode(), stdout=subprocess.PIPE, check=True)
            .stdout.decode("utf8", "replace")
            .strip()
        )

    def local(self, path):
        path = Path(path).resolve()
        if self.prefix:
            return "/mnt/" + path.drive[0].lower() + "/" + path.as_posix()[3:]
        return str(path)

    def put(self, path, dest):
        subprocess.run(
            self.prefix
            + ["scp", "-q", *self.opts, self.local(path), self.host + ":" + self.job + "/" + dest],
            check=True,
        )

    def get(self, src, path):
        path = Path(path)
        part = path.with_name(path.name + ".part")
        path.parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            self.prefix
            + ["scp", "-q", *self.opts, self.host + ":" + self.job + "/" + src, self.local(part)],
            check=True,
        )
        part.replace(path)

    def launch(self, tag, lines):
        # The remote log and exit code survive a disconnected client.
        body = "set -eu\n" + lines
        self.shell(f"""cd "$job"
if test -e {tag}.pid; then exit 0; fi
nohup bash -c {quote("bash -c " + quote(body) + '; rc=$?; echo "$rc" > ' + tag + ".code.tmp; mv " + tag + ".code.tmp " + tag + ".code")} </dev/null >{tag}.log 2>&1 &
echo "$!" >{tag}.pid""")

    def wait(self, tag):
        prev = ""
        while True:
            result = self.shell(f"""cd "$job"
if test -f {tag}.code; then echo "exit $(cat {tag}.code)"; exit; fi
if ! kill -0 "$(cat {tag}.pid)" 2>/dev/null; then echo "exit lost"; exit; fi
for log in trial/search/log trial/trainB/log trial/trainA/log {tag}.log; do
 if test -s "$log"; then echo "$log $(tail -c 240 "$log" | tr '\\r' '\\n' | tail -1 | cut -c1-140)"; break; fi
done""")
            if result.startswith("exit "):
                if result == "exit lost":
                    raise RuntimeError(f"Worker lost. Inspect {self.job}/{tag}.log")
                return int(result[5:])
            if result != prev:
                print(result, flush=True)
                prev = result
            time.sleep(15)

    def perception(self, video, poses):
        if not self.shell('test ! -f "$job/perception.pid" || echo running'):
            self.put(video, "video.mp4")
            self.put(poses, "image_hands.npz")
            self.put(HERE / "perceive.py", "perceive.py")
        if self.shell('sha256sum "$job/video.mp4" | cut -d" " -f1') != sha256(video):
            raise ValueError("Video upload checksum mismatch")
        cfg = self.cfg
        self.launch(
            "perception",
            f"""export UV_CACHE_DIR={quote(cfg["uv_cache"])} HF_HUB_OFFLINE=1 UV_OFFLINE=1
export PATH={quote(cfg["uv_bin"])}:"$PATH" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export ROBOSKILLS_MEMORY_FRACTION=.24
cd {quote(cfg["roboskills"])}
.venv/bin/python {quote(self.job + "/perceive.py")} {quote(self.job)}""",
        )
        if self.wait("perception") != 0:
            raise RuntimeError(f"Perception failed. Inspect {self.job}/perception.log")
        for name in ("masks.npz", "metric.npz", "labels.json", "gravity/gravity.json"):
            self.get(name, poses.parent / Path(name).name)

    def training(self, trial):
        cfg = self.cfg
        existing = self.shell('if test -f "$job/training.pid"; then echo started; fi')
        if not existing:
            self.shell('mkdir -p "$job/trial"')
            for path in sorted(trial.iterdir()):
                if (
                    path.is_file()
                    and path.suffix in {".py", ".json", ".npy", ".npz", ".yaml", ".xml", ".sh"}
                    and path.name != "agent.json"
                ):
                    self.put(path, "trial/" + path.name)
            self.launch(
                "training",
                f"""export CONDA_PREFIX={quote(cfg["gym_env"])}
export PATH="$CONDA_PREFIX/bin:$PATH" LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${{LD_LIBRARY_PATH:-}}"
export TORCH_EXTENSIONS_DIR={quote(cfg["torch_extensions"])}
export REPHO_CODE={quote(cfg["repho_code"])} PYTHONNOUSERSITE=1 POP={int(cfg.get("population", 128))}
export RECOVERY_ROUNDS={int(cfg.get("recovery_rounds", 5))} RECOVERY_POP={int(cfg.get("recovery_pop", 1024))}
cd {quote(self.job + "/trial")}
bash workflow.sh run""",
            )
        return self.wait("training")

    def collect(self, trial):
        for name in (
            "trainA/log",
            "trainB/log",
            "search_history.json",
            "search/log",
            "search/result.json",
            "search/params.npy",
            "search/metrics.npz",
        ):
            self.get("trial/" + name, trial / name)
        result = json.loads((trial / "search/result.json").read_text())
        roll = "roll.npz" if result["passed"] else "failed_roll.npz"
        self.get("trial/search/" + roll, trial / "search" / roll)
        checkpoint = "trainB/smplx/nn/mimic_00053048.pth"
        dst = trial / "policy_53048.pth"
        digest = self.shell('sha256sum "$job/trial/' + checkpoint + '" | cut -d" " -f1')
        if not dst.exists() or sha256(dst) != digest:
            self.get("trial/" + checkpoint, dst)
        if sha256(dst) != digest:
            raise ValueError("Policy checksum mismatch")
        result["policy_sha256"] = digest
        return result


def run(args):
    video = args.video.resolve()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    parent = args.config.resolve().parent
    out = (args.out or parent / cfg["output_root"] / video.stem).resolve()
    out.mkdir(parents=True, exist_ok=True)
    state = out / "run.json"
    if not video.is_file():
        raise FileNotFoundError(video)
    if cfg.get("agent", "offline") not in ("offline", "deepseek"):
        raise ValueError("Unsupported provider")
    if args.resume:
        info = json.loads(state.read_text())
        if info["sha256"] != sha256(video) or info["host"] != cfg["host"]:
            raise ValueError("Resume requires the original input and host")
    else:
        if any(out.iterdir()):
            raise ValueError("Use --resume or a new empty --out")
        job = cfg["remote_root"].rstrip("/") + "/repho_" + uuid.uuid4().hex[:16]
        info = dict(sha256=sha256(video), host=cfg["host"], job=job, finished=[])
        save(state, info)
    remote = Server(cfg, info["job"])

    def finish(step):
        info["finished"].append(step)
        save(state, info)
        print(step, "complete", flush=True)

    def pending(step):
        return step not in info["finished"]

    print(out, info["job"], flush=True)
    obs = out / "observations"
    obs.mkdir(exist_ok=True)
    trial = out / "trial"
    poses = obs / "image_hands.npz"
    xml = parent / cfg["body"]
    if not xml.is_file():
        raise ValueError("Missing MJCF")
    clock = read_video(video)
    if pending("pose"):
        detect(video, parent / cfg["pose_model"], poses, clock)
        finish("pose")
    if pending("perception"):
        remote.shell('mkdir -p "$job"')
        remote.perception(video, poses)
        finish("perception")
    if pending("tracking"):
        metrics = estimate(video, obs, clock)
        from .review import trajectories

        trajectories(out)
        print("Estimated dimensions", metrics["dims_m"], "m")
        finish("tracking")
    if args.until == "tracking":
        return
    if pending("reference"):
        trial.mkdir(exist_ok=True)
        stage(trial, xml, cfg.get("mass_kg", 5.0))
        z = load(obs, clock)
        provider = "offline" if args.offline else cfg.get("agent", "offline")
        # Never repeat a completed request on resume.
        replay = args.replay or (trial / "agent.json" if (trial / "agent.json").exists() else None)
        summary = solve(z, xml, trial, provider, cfg.get("use_dsh_key", False), replay)
        print("agent", summary["agent"])
        finish("reference")
    if args.until == "reference":
        return
    if pending("training"):
        code = remote.training(trial)
        if code not in (0, 3):
            raise RuntimeError(f"Training failed. Inspect {remote.job}/training.log")
        finish("training")
    if pending("results"):
        result = remote.collect(trial)
        save(out / "result.json", result)
        finish("results")
    result = json.loads((out / "result.json").read_text())
    print(json.dumps(result, indent=2))
    if pending("review"):
        from .review import movie, analyze

        if cfg.get("preview", True):
            movie(out, video)
        else:
            analyze(out)
        finish("review")
    if not result["passed"]:
        raise SystemExit(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, default=Path("private/repho-raw.local.json"))
    parser.add_argument("--until", choices=["tracking", "reference", "results"], default="results")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--offline", action="store_true", help="skip the tuning API, still use the GPU server"
    )
    group.add_argument("--replay", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
