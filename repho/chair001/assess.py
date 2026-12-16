from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
import trimesh


def assess(out):
    base = Path(__file__).resolve().parent
    geom = trimesh.load(base / "chair_f2000.ply", process=False)
    a = np.load(out / "trajectory.npz")
    assert np.array_equal(a["frame"], np.arange(304)) and np.unique(a["rollout_id"]).size == 1
    obj = a["object_state"]
    j = a["human_joint_positions"]
    rot = R.from_quat(obj[:, 3:7]).as_matrix()
    clearance = (geom.vertices[None] @ rot.transpose(0, 2, 1) + obj[:, None, :3])[:, :, 2].min(1)
    surface, _ = trimesh.sample.sample_surface(geom, 25000, seed=112)
    tree = cKDTree(surface)
    gap = np.asarray(
        [
            [
                tree.query(((j[i] - obj[i, :3]) @ rot[i])[k])[0].min()
                for k in [slice(17, 33), slice(36, 52)]
            ]
            for i in range(304)
        ]
    )
    support = np.stack(
        [a["human_contact_forces"][:, idx, 2].sum(1) for idx in ([3, 4], [7, 8])], axis=-1
    )
    np.savez_compressed(
        out / "measurements.npz", chair_clearance_m=clearance, hand_surface_m=gap, foot_load_z_N=support
    )
    metrics = dict(
        frames=len(j),
        episodes=np.unique(a["rollout_id"]).tolist(),
        min_pelvis_z_m=float(j[:, 0, 2].min()),
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    assess(*map(Path, sys.argv[1:]))
