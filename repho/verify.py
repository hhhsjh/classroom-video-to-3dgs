"""Replay the results of the two original experiments without Isaac Gym or CUDA."""

import argparse
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from geometry import boxes
from ottoman002.search import parameters
from stage import stage


def run(work, *args):
    subprocess.run([sys.executable, *args], cwd=work, check=True)


def check_chair(archive, work):
    stage("001", work, archive)
    np.testing.assert_allclose(boxes(work / "body.xml"), np.load(work / "geometry.npz")["corners"])
    run(work, "contacts.py", "testlockF", "testlockM")
    for group, reference in [("four", "lockF"), ("step", "lockM")]:
        run(work, "audit_contact.py", group, reference)
    run(work, "events.py")
    for name in ["four_means", "step_means", "four_rollouts", "step_rollouts", "peak_events"]:
        with ZipFile(archive) as z:
            expected = list(csv.DictReader(io.StringIO(z.read(name + ".csv").decode("utf-8-sig"))))
        with (work / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if len(rows) != len(expected):
            raise ValueError(f"{name}: row count differs")
        for i, (row, ref) in enumerate(zip(rows, expected)):
            if row.keys() != ref.keys():
                raise ValueError(f"{name}: different columns")
            for key, val in row.items():
                if val != ref[key]:
                    np.testing.assert_allclose(
                        float(val),
                        float(ref[key]),
                        atol=2e-5,
                        rtol=1e-6,
                        err_msg=f"{name} row {i} field {key}",
                    )
    print("001 verified: 45 rollouts, two sets of PPO logs, peak events.")


def check_ottoman(archive, work):
    stage("002", work, archive)
    np.testing.assert_allclose(boxes(work / "body.xml"), np.load(work / "geometry.npz")["corners"])
    for script in ["human.py", "room.py", "build.py"]:
        run(work, script)
    with ZipFile(archive) as z:
        for suffix in ("", "B", "C", "D"):
            name = f"target{suffix}.npy"
            target = np.load(io.BytesIO(z.read(name)))
            np.testing.assert_allclose(np.load(work / name), target, rtol=1e-5, atol=1e-5)
            name = f"states{suffix}.npz"
            with np.load(io.BytesIO(z.read(name))) as original, np.load(work / name) as new:
                for key in ("mode", "seg"):
                    np.testing.assert_array_equal(new[key], original[key])
        expected = json.loads(z.read("simulation_stats.json"))
    rounds = [
        ("final002", 1280, 558, "rank"),
        ("refine", 1152, 340, "rank_refined"),
        ("releaseD", 1280, 773, "rank_release"),
    ]
    for mode, n, seed, rank in rounds:
        with np.load(work / (rank + ".npz")) as saved:
            np.testing.assert_allclose(
                parameters(mode, n, seed, work), saved["params"], rtol=1e-6, atol=1e-8
            )
            if mode == "releaseD":
                np.testing.assert_equal(int(saved["score"].argmin()), 453)
    run(work, "audit.py", "simulation")
    run(work, "observe.py")
    actual = json.loads((work / "simulation_stats.json").read_text())
    for key in ["lift", "obj_final_xy_cm", "bilateral_force_frames", "air_frames"]:
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-4)
    for period in ["pre", "interact", "post"]:
        for key in ["slip_max_cm", "near_max", "ground_pairs"]:
            np.testing.assert_allclose(actual[period][key], expected[period][key], atol=1e-4)
    print("002 verified: 295 frames, A-D references, three parameter populations and selected rollout.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chair", type=Path)
    parser.add_argument("--ottoman", type=Path)
    args = parser.parse_args()
    if not (args.chair or args.ottoman):
        parser.error("Supply --chair and/or --ottoman with the original local experiment ZIP")
    with TemporaryDirectory(prefix="repho-verify-") as directory:
        root = Path(directory)
        if args.chair:
            check_chair(args.chair, root / "001")
        if args.ottoman:
            check_ottoman(args.ottoman, root / "002")
