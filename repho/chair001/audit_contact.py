"""Run inside the extracted package, only needs numpy and scipy."""

from contact_eval import bench, cols
from compare import get_summary
from compare import digest
from metrics import path
import numpy as np, hashlib, sys, json
from scipy.spatial.transform import Rotation as R
from score import here, geo, norm, write
from contacts import fk, raw
import ast


def inspect_ref(key):
    folder = here / (key + "_input")
    data = np.load(folder / "target.npy")
    z = data[18:]
    pos = z[:, 313:469].reshape(-1, 52, 3).astype(float)
    xx, qq = fk(z)
    q = z[:, 469:677].reshape(-1, 52, 4)
    mask = [*range(18), 33, 34, 35, 36]
    assert np.max(norm(xx[:, mask] - pos[:, mask])) < 1e-5
    assert np.max(abs(np.gradient(pos, axis=0) * 30 - z[:, 677:833].reshape(-1, 52, 3))) < 1e-4
    assert np.max(abs(np.gradient(z[:, 7:160], axis=0) * 30 - z[:, 160:313])) < 1e-4
    for i in mask:
        assert (qq[i] * R.from_quat(q[:, i]).inv()).magnitude().max() < 1.0e-4
    assert np.array_equal(data[:, 989:1002], raw[:, 989:1002])
    ref = np.load(folder / "ref_hoi.npz")["hoi_refs"]
    for l, h, i, j in [(0, 7, 0, 7), (7, 10, 677, 680), (10, 13, 833, 836), (13, 319, 7, 313)]:
        assert np.all(ref[0, :, :, l:h] == data[None, :, i:j])
    state = np.load(folder / "states.npz")
    mode = state["mode"]
    seg = state["seg"]
    sides = "LR"
    ids = [3, 4, 7, 8]
    corners = (
        pos[:, ids, None]
        + geo["corners"]
        @ R.from_quat(q[:, ids].reshape(-1, 4)).as_matrix().reshape(-1, 4, 3, 3).swapaxes(-1, -2)
    ).reshape(-1, 2, 16, 3)
    low = corners[:, :, :, 2].min(-1)
    assert low.min() > -0.0001
    details = []
    for k in range(2):
        for ix in range(3):
            stance = (mode[:, k] == 0) & (seg[:, k] == ix)
            v = corners[stance, k]
            assert len(v) and norm(v[..., :2] - v[0, :, :2]).max() < 2.0e-6
            # Initial four-state experiment started trailing-heel motion one frame early.
            if key == "lockF" and k == 1 and ix == 0:
                assert np.where(stance & (abs(low[:, k]) > 1.0e-5))[0].tolist() == [44]
                assert abs(low[44, k]) < 0.003
            else:
                assert abs(low[stance, k]).max() < 1.0e-5
        assert np.all(low[mode[:, k] == 2, k] > 0.001)
        for i in range(len(z)):
            details.append(
                dict(
                    frame=i,
                    foot=sides[k],
                    state=["support", "unload", "swing", "landing"][mode[i, k]],
                    segment=seg[i, k],
                    min_z_mm=low[i, k] * 1000,
                    ankle_x=pos[i, 3 + 4 * k, 0],
                    ankle_y=pos[i, 3 + 4 * k, 1],
                    ankle_z=pos[i, 3 + 4 * k, 2],
                    root_z=pos[i, 0, 2],
                    wrist_difference_cm=100
                    * norm(pos[i, 17 + 19 * k] - raw[18 + i, 313:469].reshape(-1, 3)[17 + 19 * k]),
                )
            )
    print(
        "Reference",
        key,
        np.bincount(mode.flatten()),
        "support max |z| mm",
        abs(low[mode == 0]).max() * 1000,
    )
    return mode, details


def checksum(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_training(tag, arm, prior, after):
    table = []
    for s in [42, 43, 44]:
        name = "train_" + tag + "_" + str(s)
        log = (here / name / "guided/train.log").read_text(errors="replace")
        outer = (here / (name + ".log")).read_text(errors="replace")
        assert (
            "START_AB guided 56056 32 2e-06" in log
            and "MAX EPOCHS NUM!" in log
            and "Setting seed: " + str(s) in log
        )
        assert "COMPLETE " + name in outer and prior[s] in outer and after[s] != prior[s]
        # An archived run was made before the unused SONIC branch was removed.
        source_hash = checksum(here / "train.py")
        archived = here / "original_train.sha256"
        if archived.exists():
            source_hash = archived.read_text().strip()
            assert source_hash == "e468ae4c283bbeb3db0dfc17e5846a234bf581034b032a74a54c954753b6e2fe"
        else:
            assert checksum(here / "contact_reward.py") in outer
            assert checksum(here / "controller.py") in outer
        assert source_hash in outer
        assert all(
            digest(here / (arm + "_input") / f) in outer
            for f in ("states.npz", "hoi_data.pt", "ref_hoi.npz")
        )
        stats = [x.split(" ", 3) for x in log.splitlines() if x.startswith("CONTACT_STATS ")]
        assert [int(x[1]) for x in stats] == list(range(1, 33))
        val = np.array([json.loads(x[-1]) for x in stats])
        assert val.shape == (32, 15)
        assert (
            np.isfinite(val).all()
            and (val[:, :8] > 0).all()
            and (val[:, [8, 13]] == 0).all()
            and (val[:, 9:11] > 0).all()
        )
        for i, row in enumerate(val):
            rec = dict(seed=s, update=i + 1, steps=512 * 32, prior=prior[s], checkpoint=after[s])
            rec.update(
                zip(
                    "support unload swing landing n_support n_unload n_swing n_landing outside interaction post near anchor stale_anchors captures".split(),
                    row,
                )
            )
            table.append(rec)
    write(tag + "_training.csv", table)


def run(tag, arm):
    target, details = inspect_ref(arm)
    write(tag + "_reference.csv", details)
    rows = []
    frames = []
    means = []
    seeds = []
    sha = {}
    pd = json.loads((here / (arm + "_input") / "fit.json").read_text(encoding="utf-8-sig"))["settings"]
    for g in ["walkPnew", tag + "ref", tag + "new"]:
        sha[g] = {}
        for s in [42, 43, 44]:
            for n in [1, 2, 3]:
                d = path(g, s, n)
                r, f = bench(g, s, n)
                log = (d / "infer.log").read_text(errors="replace")
                assert "Setting seed: 42" in log and "=> loading checkpoint" in log
                assert ast.literal_eval(log.split("PD_BLEND ", 1)[1].splitlines()[0]) == pd
                assert (
                    "COMPLETE " + d.parents[2].name in (here / (d.parents[2].name + ".log")).read_text()
                )
                if n == 1:
                    sha[g][s] = r["checkpoint"]
                assert sha[g][s] == r["checkpoint"]
                for i, fr in enumerate(f):
                    for k, key in enumerate("LR"):
                        fr[key + "_phase4"] = int(target[i, k])
                rows.append(r)
                frames.extend(f)
            seeds.append(get_summary(g, rows[-3:], seed=s))
        means.append(get_summary(g, rows[-9:]))
    assert sha["walkPnew"] == sha[tag + "ref"]
    check_training(tag, arm, sha["walkPnew"], sha[tag + "new"])
    pilot = [
        bench("lock" + k, 42, 1)[0]
        for k in "ABCDEFGHIJKLMNO"
        if (path("lock" + k, 42, 1) / "metrics.json").exists()
    ]
    assert len(rows) == 27 and len(frames) == 8208
    for name, series in [
        ("means", means),
        ("seeds", seeds),
        ("rollouts", rows),
        ("frames", frames),
        ("pilot", pilot),
    ]:
        if series:
            write(tag + "_" + name + ".csv", series)
    for key in cols:
        print(key, *[round(q[key], 3) for q in means])


if __name__ == "__main__":
    run(*sys.argv[1:])
