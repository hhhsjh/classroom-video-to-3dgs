import numpy as np, sys
from scipy.spatial.transform import Rotation as R
from pathlib import Path

z = np.load("target.npy")[18:]
ref = z[:, 162:318].reshape(-1, 52, 3)
dims = np.load("agent_track.npz")["dims"]


def clearance(o):
    return o[:, 2] - np.abs(R.from_quat(o[:, 3:7]).as_matrix()[:, 2, :]) @ (dims / 2)


def stats(b, detail=True):
    x = b["x"][:, :52]
    o = b["obj"]
    cl = clearance(o)
    dx = np.linalg.norm(ref - x, axis=-1)
    w = np.linalg.norm(x[:, [17, 36]] - o[:, None, :3], axis=-1)
    print(
        "height cm max/when, final xy diff, min root; root err pre/during/post; max ankle step cm",
        np.round(
            [
                100 * cl.max(),
                cl.argmax(),
                100 * np.linalg.norm(o[-1, :2] - z[-1, 318:320]),
                x[:, 0, 2].min(),
                *[100 * np.mean(dx[i:j, 0]) for i, j in [(0, 88), (88, 216), (216, 295)]],
                100 * np.linalg.norm(np.diff(x[:, [3, 7], :2], axis=0), axis=2).max(),
            ],
            2,
        ),
    )
    if detail:
        for i in [0, 35, 60, 75, 88, 100, 110, 120, 135, 150, 165, 185, 210, 240, 294]:
            print(
                i, np.rint(np.concatenate([x[i, 0], o[i, :3], w[i], dx[i, [3, 7]]]) * 100).astype(int)
            )


if __name__ == "__main__":
    print("ref height/time", clearance(z[:, 318:325]).max(), clearance(z[:, 318:325]).argmax())
    for name in sys.argv[1:]:
        print(name)
        stats(np.load(Path(name) / "roll.npz"), len(sys.argv) == 2)
