"""Map measured 001 scene observations to the fixed Gym frame, preserving the camera rays."""

from pathlib import Path
import json
import numpy as np

folder = Path(__file__).resolve().parent
ref = np.load(folder / "reconstruction.npz")
hip = ref["human_joints_room"][:, [1, 2]].mean(1)
ank = ref["human_joints_room"][:, [7, 8]]
cam = ref["camera_to_room_cv"]
K = ref["K"]
clock = ref["timestamp_s"]
times = np.rint(clock * 30).astype(int)
archive = json.loads((folder / "alignment.json").read_text(encoding="utf-8"))
T = np.array(archive["room_from_gym"])
mount = np.array(archive["gym_actor_from_blue_mesh"])
phone = np.load(folder / "keypoint25.npz")["openpose25_xyc"]
assert np.array_equal(ref["frame"], np.arange(304)) and phone.shape == (304, 25, 3)


def project(x, c):
    u = (x - c[:, None, :3, 3]) @ c[:, :3, :3] @ K.T
    assert np.all(u[..., 2] > 0)
    return u[..., :2] / u[..., 2:]


def gym(x):
    return (x - T[:3, 3]) @ T[:3, :3]


C = ref["chair_local_to_room"]
goal = np.linalg.inv(T) @ C @ np.linalg.inv(mount)
assert np.allclose(T @ goal @ mount, C)
cn = np.linalg.inv(T) @ cam
xyz = ref["human_joints_room"][:, :22]
mapped = gym(xyz)
assert np.allclose(project(xyz, cam), project(mapped, cn))
assert (
    np.max(abs((T[:3, :3] @ T[:3, :3].T) - np.eye(3))) < 1e-9
    and abs(np.linalg.det(T[:3, :3]) - 1) < 1e-8
)
phase = np.where(np.arange(304) < 78, 0, np.where(np.arange(304) < 266, 1, 2))
# observation channels, no replacement of simulation positions
np.savez_compressed(
    folder / "room_observations.npz",
    frame=ref["frame"],
    timestamp_s=clock,
    usd_timecode=times,
    phase=phase,
    room_from_gym=T,
    actor_from_chair_mesh=mount,
    camera_to_gym_cv=cn,
    camera_to_room_cv=cam,
    K=K,
    smplh22_gym_m=mapped,
    hip_mid_gym_m=gym(hip),
    ankle_lr_gym_m=gym(ank),
    chair_mesh_to_room=C,
    chair_actor_to_gym=goal,
    openpose25_xyc=phone,
    simstep_forward=np.arange(18, 322),
    simstep_backward=np.arange(311, 7, -1),
)
