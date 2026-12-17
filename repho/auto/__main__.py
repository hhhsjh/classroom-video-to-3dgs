"""Build a self-contained RePHO experiment from a tracked interaction."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
import numpy as np
from . import agent
from .observations import load, read_video, detect
from .plan import propose, refine, intervals
from .reference import make_reference, audit, PRE

HERE = Path(__file__).resolve().parent


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def acceptable(m):
    return (
        m["stance_drift_m"] < 0.002
        and m["knee_wrist_penetration_m"] < 0.005
        and m["finger_penetration_m"] < 0.02
        and m["ankle_max_m"] < 0.005
        and m["min_floor_m"] > -0.003
        and m["wrist_p95_m"] < 0.05
        and m["carry_wrist_max_m"] < 0.08
        and m["max_joint_step_rad"] < 1.45
        and m["root_speed_m_s"] < 3.8
    )


def solve(z, xml, out, provider="offline", use_dsh=False, replay=None):
    p = propose(z)
    data, states = make_reference(z, p, xml)
    base = audit(data, states)
    if not acceptable(base):
        save(out / "failed_checks.json", base)
        raise ValueError("Baseline failed kinematic checks. Inspect failed_checks.json and calibration")
    body = agent.payload(agent.summary(z, p, base))
    log = dict(
        source=provider,
        motion_sha256=agent.motion_id(z),
        request_sha256=agent.fingerprint(body),
        status="offline",
        patch={},
    )
    if replay or provider == "deepseek":
        if replay:
            stored = json.loads(Path(replay).read_text(encoding="utf8"))
            if stored["motion_sha256"] != log["motion_sha256"]:
                raise ValueError("Replay does not match this motion")
            edits = stored["patch"]
            log["source"] = "replay"
            log["original_request_sha256"] = stored.get(
                "original_request_sha256", stored["request_sha256"]
            )
        else:
            log["model"] = agent.MODEL
            try:
                edits, log["usage"] = agent.ask(body, use_dsh)
            except ValueError as exc:
                log.update(status="unavailable", error=str(exc))
                edits = None
        if log["status"] != "unavailable":
            try:
                updated = refine(p, edits, z)
                log["patch"] = edits
                y, st = make_reference(z, updated, xml)
                score = audit(y, st)
                log["candidate"] = score
                if acceptable(score) and score["cost"] <= base["cost"] + 0.0001:
                    p, data, states = updated, y, st
                    log["status"] = "accepted" if edits else "unchanged"
                else:
                    # Independent bounded PD settings do not alter the kinematic reference.
                    gains = {k: edits[k] for k in agent.GAINS if k in edits}
                    p = refine(p, gains, z)
                    log["status"] = "gains_only" if gains else "rejected"
            except (ValueError, TypeError, OverflowError, IndexError):
                log.update(status="invalid", patch={})
    save(out / "agent.json", log)
    save(out / "plan.json", p)
    np.savez_compressed(out / "camera.npz", K=z.K, world_from_camera=z.camera)
    np.save(out / "target.npy", data)
    np.savez_compressed(out / "states.npz", **states)
    idx = np.array(p["events"])
    source = np.argmin(abs(z.source_times[:, None] - z.times[idx][None, :]), axis=0)
    report = dict(
        stage="kinematic_reference",
        source_frames=len(z.source_times),
        frames_30hz=z.n,
        warmup_frames=PRE,
        events_30hz=p["events"],
        nearest_source_frames=source.tolist(),
        event_seconds=z.times[idx].round(4).tolist(),
        peak_lift_m=float(z.height.max()),
        horizontal_carry_m=float(np.linalg.norm(z.obj[idx[2], :2, 3] - z.obj[idx[1], :2, 3])),
        weak_ankle_intervals=intervals(z.visibility[:, 27:29].min(1) < 0.5),
        weak_body_intervals=intervals(z.visibility[:, [11, 12, 23, 24]].max(1) < 0.2),
        steps=len(p["steps"]),
        agent=log["status"],
        baseline=base,
        selected=audit(data, states),
    )
    save(out / "report.json", report)
    return report


def stage(out, xml, mass):
    shutil.copyfile(xml, out / "body.xml")
    save(out / "physical.json", dict(mass_kg=mass))
    for folder, names in [
        (HERE.parent / "runtime", ("runtime.sh", "phone_001_physx.yaml", "contact_reward.py")),
        (
            HERE,
            (
                "train.py",
                "explore.py",
                "recover.py",
                "pack.py",
                "rank.py",
                "workflow.sh",
                "export_usd.py",
            ),
        ),
    ]:
        for name in names:
            src = folder / name
            (out / name).write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", help="video path or identifier under video_root")
    parser.add_argument("--config", type=Path, help="trusted local JSON project settings")
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--body", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pose-model", type=Path)
    parser.add_argument("--mass", type=float)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--agent", choices=["offline", "deepseek"], default="offline")
    group.add_argument("--replay", type=Path, help="reuse agent.json without network")
    parser.add_argument("--use-dsh-key", action="store_true")
    parser.add_argument("--pack", action="store_true", help="also build PyTorch data and URDF")
    args = parser.parse_args(argv)
    conf = json.loads(args.config.read_text(encoding="utf-8-sig")) if args.config else {}
    if set(conf) - {
        "body",
        "mass_kg",
        "video_root",
        "observations_root",
        "output_root",
        "pose_model",
        "frontend",
    }:
        parser.error("Unknown settings. Keep secrets out of the project config")

    def setting(key, default=None):
        value = conf.get(key)
        if value is None:
            return default
        return (args.config.resolve().parent / Path(value)).resolve()

    name = Path(args.clip).stem
    if not name or name in (".", ".."):
        parser.error("Invalid clip name")
    video = Path(args.clip)
    if not video.is_file() and (video.suffix or video.parent != Path(".")):
        parser.error("Input video missing")
    if not video.is_file():
        video = setting("video_root", Path(".")) / (name + ".mp4")
    folder = args.observations or setting("observations_root", Path("observations")) / name
    xml = args.body or setting("body")
    out = args.out or setting("output_root", Path("runs/repho")) / name
    mass = args.mass if args.mass is not None else conf.get("mass_kg", 5.0)
    if not 0.01 <= mass <= 200:
        parser.error("Invalid object mass")
    if xml is None or not xml.is_file():
        parser.error("Supply the 52-body MJCF using --body or config")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Select an empty --out directory")
    if not (folder / "agent_track.npz").is_file():
        cmd = conf.get("frontend")
        if (
            not video.is_file()
            or not isinstance(cmd, list)
            or not cmd
            or not all(isinstance(x, str) for x in cmd)
        ):
            parser.error("Need metric agent_track.npz or a video and configured frontend command")
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [*cmd, "--video", str(video.resolve()), "--output", str(folder.resolve())],
            check=True,
            shell=False,
        )
    clock = read_video(video) if video.is_file() else None
    if clock is None and (Path(args.clip).suffix or "video_root" in conf):
        parser.error("Input video missing")
    pose = folder / "image_hands.npz"
    if not pose.is_file():
        model = args.pose_model or setting("pose_model")
        if not model or clock is None:
            parser.error("Need image_hands.npz or video with a MediaPipe --pose-model")
        detect(video, model, pose, clock)
    z = load(folder, clock)
    out.mkdir(parents=True, exist_ok=True)
    stage(out, xml, mass)
    report = solve(z, xml, out, args.agent, args.use_dsh_key, args.replay)
    print(out.resolve(), json.dumps(report, ensure_ascii=False))
    if args.pack:
        from .pack import prepare

        prepare(out)


if __name__ == "__main__":
    main()
