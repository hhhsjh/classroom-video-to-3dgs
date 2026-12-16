"""Create a self-contained script directory outside the source checkout.

Only import known data files from a previous experiment. Never execute scripts
from the archive or unpack its model checkpoints into the source tree.
"""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

SOURCE = Path(__file__).resolve().parent
CASES = {"001": "chair001", "002": "ottoman002"}


def selected(case, name):
    if case == "002":
        return name in {
            "body.xml",
            "geometry.npz",
            "pose.npz",
            "pelvis.npy",
            "render_camera.npz",
            "agent_track.npz",
            "masks_small.npz",
            "timestamps.npy",
            "door.npy",
            "simulation_roll.npz",
            "rank.npz",
            "rank_refined.npz",
            "rank_release.npz",
            "body002.npz",
            "align.npz",
            "ottoman_mesh.npz",
        } or re.fullmatch(r"(?:target[BCD]?\.npy|states[BCD]?\.npz)", name)
    if name in {
        "body.xml",
        "geometry.npz",
        "land.npy",
        "chair_pixel_labels.json",
        "room_observations.npz",
        "smpl_q.npz",
    }:
        return True
    return re.fullmatch(
        r"(?:(?:walkP|lock[FM])_input/(?:target\.npy|states\.npz|ref_hoi\.npz|hoi_data\.pt|fit\.json)"
        r"|train_(?:four|step)_4[234](?:\.log|/guided/train\.log)"
        r"|(?:walkPnew|(?:four|step)(?:ref|new)|lock[A-O])_4[234]_r[123]"
        r"(?:\.log|/eval/guided/forward/(?:trajectory\.npz|measurements\.npz|metrics\.json|checkpoint\.sha256|infer\.log)))",
        name,
    )


def stage(case, work, archive=None):
    work = Path(work).resolve()
    if work == SOURCE or SOURCE in work.parents:
        raise ValueError("Use a private run directory outside repho/")
    work.mkdir(parents=True, exist_ok=False)
    for src in (SOURCE / CASES[case], SOURCE / "runtime", SOURCE / "rendering"):
        for file in src.iterdir():
            if file.suffix in {".py", ".sh", ".json", ".yaml"}:
                shutil.copyfile(file, work / file.name)
    shutil.copyfile(SOURCE / "geometry.py", work / "geometry.py")
    if archive:
        with ZipFile(archive) as z:
            required = "walkP_input/target.npy" if case == "001" else "simulation_roll.npz"
            if required not in z.namelist():
                raise ValueError(f"Archive does not match sequence {case}")
            if case == "001":
                sha = hashlib.sha256(z.read("train.py").replace(b"\r\n", b"\n")).hexdigest()
                (work / "original_train.sha256").write_text(sha)
            for name in z.namelist():
                if selected(case, name):
                    dst = work / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as inp, dst.open("xb") as out:
                        shutil.copyfileobj(inp, out)
    print(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", choices=CASES)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, help="Local experiment ZIP for offline verification")
    args = parser.parse_args()
    stage(args.sequence, args.dest, args.archive)
