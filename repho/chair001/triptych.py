"""Render the original phone frame, monocular reconstruction and a single new continuous simulation."""

from pathlib import Path
import os, sys, subprocess, cv2, numpy as np, imageio_ffmpeg as ff
from PIL import Image, ImageFont, ImageDraw
from score import obs, here

src = Path(os.environ["CHAIR_PAIRS"])
ticks = obs["usd_timecode"]
arm = sys.argv[1]
out = here / ("movie_" + arm)
out.mkdir(exist_ok=True)
cv2.setNumThreads(3)


def header():
    im = Image.new("RGB", (1620, 64), "#102235")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(os.environ.get("CJK_FONT", "msyhbd.ttc"), 25)
    for j, (label, col) in enumerate(
        zip(["原片", "逐帧重建", "新仿真结果"], ["#f9fafb", "#b8daed", "#77e0c7"])
    ):
        d.text((270 + 540 * j, 28), label, font=font, fill=col, anchor="mm")
        d.rectangle((j * 540 + 1, 61, j * 540 + 538, 63), fill=col)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


head = header()


def process(name, height, rate, slow):
    args = [
        ff.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"1620x{height}",
        "-r",
        str(rate),
        "-i",
        "pipe:0",
    ]
    if not slow:
        skip = np.diff(ticks) - 1
        pts = "N" + "".join(f"+{int(skip[k])}*gte(N\\,{k + 1})" for k in np.flatnonzero(skip))
        args += ["-vf", f"setpts=({pts})/(30*TB)", "-fps_mode", "vfr", "-video_track_timescale", "600"]
    return subprocess.Popen(
        args
        + [
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-threads",
            "5",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / name),
        ],
        stdin=subprocess.PIPE,
    )


def views(i):
    pair = cv2.imdecode(np.fromfile(src / f"frame_{i:04d}.png", np.uint8), 1)
    assert pair.shape == (1280, 1440, 3)
    a, b = pair[:, :720], pair[:, 720:]
    c = cv2.imread(str(here / "frames" / arm / ("%03d.png" % i)))
    assert c.shape == (960, 540, 3)
    full = np.vstack(
        [
            head,
            np.hstack([cv2.resize(t, (540, 960), interpolation=cv2.INTER_AREA) for t in [a, b]] + [c]),
        ]
    )
    # One static crop, identical ray coordinates across all panes. No per-person reframing.
    if i >= 196:
        return full, None
    close = [
        cv2.resize(t[512:1120, 164:644], (540, 684), interpolation=cv2.INTER_CUBIC) for t in [a, b]
    ]
    close.append(cv2.resize(c[384:840, 123:483], (540, 684), interpolation=cv2.INTER_CUBIC))
    return full, np.vstack([head, np.hstack(close)])


a = "Room03-四状态步态-全程.mp4"
b = "Room03-四状态步态-走近与上举慢放.mp4"
with process(a, 1024, 30, False) as pa, process(b, 748, 7.5, True) as pb:
    with pa.stdin, pb.stdin:
        for i in range(304):
            full, crop = views(i)
            pa.stdin.write(full.tobytes())
            if crop is not None:
                pb.stdin.write(crop.tobytes())
            if i == 0:
                (out / "Room03-四状态步态-首帧.png").write_bytes(
                    cv2.imencode(".png", full)[1].tobytes()
                )
assert not pa.returncode and not pb.returncode
for file, n, h in [(a, 304, 1024), (b, 196, 748)]:
    cap = cv2.VideoCapture(str(out / file))
    i = 0
    times = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        assert frame.shape == (h, 1620, 3)
        if (h == 1024 and i in (150, 205, 294)) or (
            h == 748
            and i
            in (
                0,
                31,
                41,
                45,
                46,
                47,
                48,
                49,
                50,
                51,
                52,
                53,
                61,
                70,
                79,
                81,
                86,
                88,
                135,
                137,
                138,
                139,
                140,
                141,
                142,
                143,
                144,
                145,
                146,
                147,
                148,
                149,
                155,
                157,
                174,
                195,
            )
        ):
            cv2.imwrite(str(out / ("check%03d.jpg" % i)), cv2.resize(frame, (810, h // 2)))
        i += 1
    cap.release()
    expected = ticks * 1000 / 30 if n == 304 else np.arange(n) * 1000 / 7.5
    assert i == n and np.max(np.abs(expected - times)) < 1.0, (n, i, np.max(np.abs(expected - times)))
    print(file, n, h, "timestamp error ms", np.max(np.abs(expected - times)))
