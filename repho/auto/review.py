"""Export per-frame tracking and physics diagnostics and a synchronized visual comparison."""

import csv
import json
import subprocess
from pathlib import Path
from itertools import product
from xml.etree import ElementTree
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SIGNS = np.array(list(product((-1.0, 1.0), repeat=3)))
FACES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
EDGES = [(i, j) for i in range(8) for j in range(i) if (i - j) in (1, 2, 4) and (i ^ j) == i - j]


def write_csv(path, names, body):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(body)


def trajectories(out):
    with np.load(out / "observations/agent_track.npz") as d:
        rows = [np.arange(len(d["timestamps"])), d["timestamps"]]
        names = ["source_frame", "time_s"]
        for key, name in [("ref", "object"), ("world_from_camera", "camera")]:
            rot = Rotation.from_matrix(d[key][:, :3, :3]).as_quat()
            rot[1:] *= np.cumprod(np.where((rot[1:] * rot[:-1]).sum(1) < 0, -1, 1))[:, None]
            rows.extend([d[key][:, :3, 3], rot])
            names.extend(name + "_" + s for s in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"))
        write_csv(out / "trajectories.csv", names, np.column_stack(rows))


def analyze(out, search=None, report_dir=None):
    report_dir = report_dir or out
    trial = out / "trial"
    search = search or trial / "search"
    with np.load(trial / "states.npz") as st:
        dims = st["dims"]
        ref = st["obj"]
        mode = st["mode"]
        times = st["times"]
    result = json.loads((search / "result.json").read_text())
    with np.load(search / ("roll.npz" if result["passed"] else "failed_roll.npz")) as roll:
        obj = roll["obj"][:, :7]
        force = roll["force"][:, [3, 4, 7, 8], 2].reshape(len(obj), 2, 2).sum(-1)
        x = roll["x"][:, :52]
        selected = int(roll["index"])
    if selected != result["index"] or len(times) != len(x):
        raise ValueError("Rollout or selection mismatch")
    with np.load(search / "metrics.npz") as m:
        slips = np.vstack([np.zeros((1, 2)), m["slips"][:, selected]])
        cl = m["clearance"][:, selected]
        err = m["obj"][:, selected]
        angle = np.rad2deg(m["angle"][:, selected])
        root = m["root"][:, selected]
        mismatch = float(m["mismatch"][selected])
        count = int(m["lifts"][selected])
    target = ref[:, 2, 3] - abs(ref[:, 2, :3]) @ (dims / 2)
    write_csv(
        report_dir / "physics.csv",
        [
            "frame_30hz",
            "time_s",
            "target_clearance_m",
            "clearance_m",
            "object_error_m",
            "object_rotation_error_deg",
            "root_error_m",
            "left_mode",
            "right_mode",
            "left_load_N",
            "right_load_N",
            "left_slip_m",
            "right_slip_m",
            "x_m",
            "y_m",
            "z_m",
            "qx",
            "qy",
            "qz",
            "qw",
        ],
        np.column_stack(
            (np.arange(len(times)), times, target, cl, err, angle, root, mode, force, slips, obj)
        ),
    )

    def flight(h):
        air = np.flatnonzero(h > 0.03)
        return [int(air[0]), int(air[-1]) + 1] if len(air) else None

    result.update(
        target_peak_m=float(target.max()),
        target_airborne=flight(target),
        actual_airborne=flight(cl),
        actual_lifts=count,
        airborne_mismatch=mismatch,
        mean_object_error_m=float(err.mean()),
        max_root_error_m=float(root.max()),
        mean_angle_deg=float(angle.mean()),
        actual_displacement_m=float(np.linalg.norm(obj[-1, :2] - obj[0, :2])),
        target_displacement_m=float(np.linalg.norm(ref[-1, :2, 3] - ref[0, :2, 3])),
        loaded_slip_above_1cm=int((slips > 0.01).sum()),
    )
    (report_dir / "physics.json").write_text(json.dumps(result, indent=2))
    return x, obj, cl, result


def draw_actor(frame, project, x, verts, links):
    uv, d = project(x)
    cube, z = project(verts)

    def line(a, b, thick, color):
        cv2.line(frame, a, b, color, thick, cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(frame, p, thick // 2, color, -1, cv2.LINE_AA)

    scene = []
    for j, k in enumerate(links):
        if k < 0 or min(d[j], d[k]) < 0.1:
            continue
        small = 18 <= j < 33 or j >= 37
        thickness = 3 if small else (21 if j in (1, 2, 5, 6, 9, 10, 11, 12, 13) else 12)
        color = (170, 130, 45) if j < 14 else (166, 169, 38)
        scene.append(
            (float((d[j] + d[k]) * 0.5), "link", (tuple(uv[k]), tuple(uv[j]), thickness, color))
        )
    for idx, face in enumerate(FACES):
        if z[face].min() < 0.1:
            continue
        scene.append(
            (
                float(z[face].mean()),
                "box",
                (cube[face], [(64, 152, 225), (55, 130, 202), (88, 169, 237)][idx // 2]),
            )
        )
    for _, kind, value in sorted(scene, key=lambda v: -v[0]):
        if kind == "box":
            poly, color = value
            cv2.fillConvexPoly(frame, poly, color, cv2.LINE_AA)
            cv2.polylines(frame, [poly], True, (45, 96, 153), 2, cv2.LINE_AA)
        else:
            a, b, w, c = value
            line(a, b, w + 2, (95, 75, 30))
            line(a, b, w, c)
            if w > 3:
                cv2.circle(frame, b, w // 3, (213, 230, 215), -1, cv2.LINE_AA)
    if d[13] > 0.1:
        cv2.circle(frame, tuple(uv[13]), 20, (139, 111, 46), -1, cv2.LINE_AA)


def movie(out, video, search=None, report_dir=None):
    report_dir = report_dir or out
    import imageio_ffmpeg

    trial = out / "trial"
    with np.load(trial / "states.npz") as s:
        dims = s["dims"]
        times = s["times"]
        source = s["source_times"]
        obj = s["obj"]
    with np.load(trial / "camera.npz") as c:
        K = c["K"]
        cam = c["world_from_camera"]
    target = np.load(trial / "target.npy")[18:, 162:318].reshape(-1, 52, 3)
    x, physical, clearance, result = analyze(out, search, report_dir)
    rotation = Rotation.from_quat(physical[:, 3:7]).as_matrix()
    nodes = list(ElementTree.parse(trial / "body.xml").find(".//worldbody/body").iter("body"))
    links = [next((i for i, v in enumerate(nodes) if node in list(v)), -1) for node in nodes]
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(3)), int(cap.get(4))
    scale = min(540 / w, 690 / h)
    W, H = int(w * scale / 2) * 2, int(h * scale / 2) * 2
    sw, sh = W * 3 + 48, H + 146
    dest = report_dir / "review.mp4"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{sw}x{sh}",
        "-pix_fmt",
        "bgr24",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-threads",
        "4",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    idx = -1

    def text(frame, label, px, py, color=(235, 235, 235), size=0.58, bold=1):
        cv2.putText(frame, label, (px, py), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA)

    enc = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for i, ts in enumerate(times):
            wanted = np.argmin(abs(source - ts))
            while idx < wanted:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Source decoding failed")
                idx += 1
            page = np.full((sh, sw, 3), [36, 29, 22], np.uint8)
            text(page, "RePHO   /   CARRYING MOTION", 16, 30, (222, 217, 208), 0.64, 2)
            text(
                page,
                f"{ts:05.2f} s     {i + 1:03d} / {len(times)}",
                sw - 240,
                30,
                (196, 200, 198),
                0.56,
            )

            def project(points):
                view = (points - cam[i, :3, 3]) @ cam[i, :3, :3]
                uv = view @ K.T
                return (uv[:, :2] / np.maximum(0.05, uv[:, 2:]) * [W / w, H / h]).round().clip(
                    -10000, 10000
                ).astype("i4"), view[:, 2]

            vertices = SIGNS * dims / 2
            ref = vertices @ obj[i, :3, :3].T + obj[i, :3, 3]
            sim = vertices @ rotation[i].T + physical[i, :3]
            pic = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
            backdrop = cv2.addWeighted(pic, 0.16, np.full_like(pic, 250), 0.84, 0)
            uv, _ = project(ref)
            for a, b in EDGES:
                cv2.line(pic, tuple(uv[a]), tuple(uv[b]), (52, 221, 255), 2, cv2.LINE_AA)
            height = ref[:, 2].min() * 100
            status = "Physics rollout" if result["passed"] else "Physics / failed check"
            for k, (label, caption) in enumerate(
                [
                    ("Video + tracked box", "Monocular estimate"),
                    ("Reference motion", f"Clearance  {height:.1f} cm"),
                    (status, f"Clearance  {100 * clearance[i]:.1f} cm"),
                ]
            ):
                ox = 16 + k * (W + 8)
                text(page, label, ox, 65, (99, 204, 243) if k == 0 else (186, 219, 211), 0.62, 2)
                panel = pic if k == 0 else backdrop.copy()
                if k:
                    draw_actor(
                        panel, project, target[i] if k == 1 else x[i], ref if k == 1 else sim, links
                    )
                page[80 : 80 + H, ox : ox + W] = panel
                text(page, caption, ox, H + 113)
            cv2.rectangle(page, (16, sh - 14), (sw - 16, sh - 10), (74, 66, 59), -1)
            cv2.rectangle(
                page,
                (16, sh - 14),
                (16 + int((sw - 32) * (i + 1) / len(times)), sh - 10),
                (142, 195, 47),
                -1,
            )
            enc.stdin.write(page.tobytes())
    finally:
        cap.release()
        enc.stdin.close()
        rc = enc.wait()
    if rc:
        raise RuntimeError("Video encoder failed")
    return dest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    trajectories(args.job)
    print(movie(args.job, args.video))
