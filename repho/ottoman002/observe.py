import numpy as np
from scipy.spatial.transform import Rotation as R
from human import box, dims, project, p, norm
import cv2, itertools


def maskscore(mats):
    m = np.load("masks_small.npz")["mask"] == 1
    v = np.array(list(itertools.product([-1, 1], repeat=3))) * dims / 2
    uv = project(v @ mats[:, :3, :3].transpose(0, 2, 1) + mats[:, None, :3, 3])
    z = np.zeros_like(m, dtype="uint8")
    for i, u in enumerate(uv):
        cv2.fillConvexPoly(z[i], cv2.convexHull((u / 4).round().astype("i4")), 1)
    return (z & m).sum((1, 2)) / (z | m).sum((1, 2))


def measure(d):
    o = d["obj"]
    T = box.copy()
    T[:, :3, :3] = R.from_quat(o[:, 3:7]).as_matrix()
    T[:, :3, 3] = o[:, :3]
    ref = maskscore(box)
    sim = maskscore(T)
    projected = project(d["x"][:, [15, 34, 16, 35, 17, 36, 1, 5, 2, 6, 3, 7]])
    kp = p["kp"][:, 5:]
    det = np.where(kp[:, :, 2] > 0.5, norm(projected - kp[:, :, :2]), np.nan)
    return dict(
        iou=np.median(ref),
        sim_iou=np.median(sim),
        lift_iou=np.median(ref[109:191]),
        sim_lift_iou=np.median(sim[109:191]),
        pixel=np.nanmedian(det),
        wrists_px=np.nanmedian(det[88:216, 4:6]),
    )


if __name__ == "__main__":
    print(measure(np.load("simulation_roll.npz")))
