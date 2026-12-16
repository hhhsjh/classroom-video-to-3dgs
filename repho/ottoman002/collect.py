from pathlib import Path
import numpy as np, sys, shutil

d = Path(sys.argv[1])
m = np.load(d / "metrics.npz")
q = np.load(d / "quality.npz")
h = np.load(d / "clearance.npy")
valid = (h.max(0) > 0.70) & (q["diff"] < 0.10) & (m["err"].max(0) < 0.3) & (q["count"] == 1)
print(d, "filter", valid.sum(), len(valid))
for i in np.argsort(m["score"])[:10]:
    print(
        i,
        np.round(
            [
                m["score"][i],
                h[:, i].max() * 100,
                q["diff"][i] * 100,
                q["angle"][165:191, i].max() * 57.3,
                q["delta"][i],
                *[100 * q["slips"][l:r, i].max() for l, r in [(0, 87), (88, 215), (216, 294)]],
                100 * q["lowstep"][:, i].max(),
            ],
            2,
        ),
    )
np.savez_compressed(
    {"finalC": "rank.npz", "refineC": "rank_refined.npz", "releaseD": "rank_release.npz"}[d.name],
    index=np.arange(len(valid)),
    valid=valid,
    params=np.load(d / "params.npy"),
    score=m["score"],
    height=h.max(0),
    final=q["diff"],
    delta=q["delta"],
    count=q["count"],
    max_root=m["err"].max(0),
    tilt=q["angle"][165:191].max(0),
    loaded=q["slips"].max((0, 2)),
    low=q["lowstep"].max((0, 2)),
)

if d.name == "releaseD":
    with np.load(d / "roll.npz") as winner:
        assert int(winner["index"]) == int(np.argsort(m["score"])[0])
    shutil.copyfile(d / "roll.npz", "simulation_roll.npz")
