import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from human import N, t, project, cam, K, norm
import cv2
from scipy.optimize import least_squares

cv2.setNumThreads(4)
if not Path("door.npy").exists():
    cap = cv2.VideoCapture("002.mp4")
    ims = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY) for _ in t]
    cap.release()

    def track(i, v, sign):
        out = []
        pt = np.array(v, np.float32).reshape(-1, 1, 2)
        for k in range(i, -1 if sign < 0 else N, sign):
            if k != i:
                pt, ok, err = cv2.calcOpticalFlowPyrLK(
                    ims[k - sign],
                    ims[k],
                    pt,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                    criteria=(3, 30, 0.01),
                )
            out.append(pt[:, 0].copy())
        return np.array(out)[::sign]

    pix = track(0, [[310, 298], [571, 300], [293, 811], [532, 834]], 1)
    reverse = track(294, [[77, 236], [372, 241], [92, 817], [359, 824]], -1)
    print("drift", pix[[145, -1]].round(), reverse[[0, 145]].round())
    pix[:, :, :] = pix * (1 - t[:, None, None] / 294) + reverse * (t[:, None, None] / 294)
    pix[:80, 2:] = track(0, [[293, 811], [532, 834]], 1)[:80]
    pix[80:227, 2:] = np.nan
    pix[227:, 2:] = reverse[227:, 2:]
    np.save("door.npy", pix)
pix = np.load("door.npy")
# Person occludes lower right corner while passing the door jamb. Keep only the two visible intervals.
pix[36:266, 3] = np.nan
door = np.array(
    [[-0.071, 0.565, 2.29], [-0.071, -0.565, 2.29], [-0.071, 0.565, 0], [-0.071, -0.565, 0]]
)


def matrix(x):
    T = np.eye(4)
    T[:3, :3] = R.from_euler("z", x[0]).as_matrix()
    T[:2, 3] = x[1:3]
    return T


def err(x):
    T = matrix(x)
    return project(door[None], T @ cam) - pix


def loss(x):
    return err(x)[np.isfinite(pix)]


res = least_squares(loss, [-1.45, -1.7, 0.1], loss="soft_l1", f_scale=4.0)
x = res.x
T = matrix(x)
print(
    "room from gym",
    x,
    "median p90",
    np.nanpercentile(norm(err(x)), [50, 90]),
    "medians",
    np.nanmedian(err(x), axis=0).round(2),
)
print("pred", (err(x) + pix)[[0, 145, -1]].round())
print("cam xyz", (T @ cam)[[0, 145, -1], :3, 3])
np.savez(
    "align.npz", room_from_gym=T, camera_to_room_cv=T @ cam, K=K, door=door, pixels=pix, err=err(x)
)
