"""Render the original phone frame, monocular reconstruction and a single new continuous simulation."""

from pathlib import Path
import os, subprocess, cv2, numpy as np, imageio_ffmpeg as ff
from PIL import Image, ImageFont, ImageDraw

here = Path(__file__).resolve().parent
cap0 = cv2.VideoCapture(str(here / "002.mp4"))
out = here / "movie"
out.mkdir(exist_ok=True)
ticks = np.rint(np.load(here / "timestamps.npy") * 30).astype(int)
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
    ok, original = cap0.read()
    assert ok
    a = cv2.resize(original, (540, 960), interpolation=cv2.INTER_AREA)
    b, c = [cv2.imread(str(here / "frames" / arm / ("%03d.png" % i))) for arm in ["body", "simulation"]]
    full = np.vstack([head, np.hstack([a, b, c])])
    close = [
        cv2.resize(t[372:852, 112:532], (540, 618), interpolation=cv2.INTER_CUBIC) for t in [a, b, c]
    ]
    return full, np.vstack([head, np.hstack(close)])


a = "002-全程对比.mp4"
b = "002-脚步与抬放慢放.mp4"
with process(a, 1024, 30, False) as pa, process(b, 682, 7.5, True) as pb:
    with pa.stdin, pb.stdin:
        for i in range(295):
            full, crop = views(i)
            pa.stdin.write(full.tobytes())
            if crop is not None:
                pb.stdin.write(crop.tobytes())
            if i == 0:
                (out / "002-首帧.png").write_bytes(cv2.imencode(".png", full)[1].tobytes())
assert not pa.returncode and not pb.returncode
for file, n, h in [(a, 295, 1024), (b, 295, 682)]:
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
            h == 682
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
    expected = ticks * 1000 / 30 if h == 1024 else np.arange(n) * 1000 / 7.5
    assert i == n and np.max(np.abs(expected - times)) < 1.0, (n, i, np.max(np.abs(expected - times)))
    print(file, n, h, "timestamp error ms", np.max(np.abs(expected - times)))
