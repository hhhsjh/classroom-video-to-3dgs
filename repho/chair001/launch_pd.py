"""Instrument the official inference entrypoint and retain the actual simulated states."""

import json
import os
from pathlib import Path
import runpy
import sys
import numpy as np
import isaacgym  # noqa: F401 - load before torch

from controller import install

sys.path.insert(0, str(Path("intermimic").resolve()))
sys.path.insert(1, str(Path.cwd()))
from env.tasks.intermimic import InterMimic


install(InterMimic)
output = Path(os.environ["ALIGN_OUTPUT"])
layout = json.loads((output / "input/layout.json").read_text())
render = os.environ.get("ALIGN_RENDER", "0") == "1"
records = {}
if render:
    import cv2

    (output / "images").mkdir(exist_ok=True)


def capture(env, *args, **kwargs):
    step = int(env.progress_buf[0].item())
    t = step - layout["preroll"]
    if t < 0 or t > 303:
        return
    frame = 303 - t if env.reverse_time else t
    state = dict(frame=frame, simulation_step=step, rollout_id=env._phone_rollout_id)
    for key, tensor in [
        ("object_state", env._target_states),
        ("human_joint_positions", env._rigid_body_pos),
        ("human_joint_rotations", env._rigid_body_rot),
        ("human_contact_forces", env._contact_forces),
        ("object_contact_force", env._tar_contact_forces),
    ]:
        state[key] = tensor[0].detach().cpu().numpy().copy()
    if frame in records:
        raise RuntimeError(f"Duplicate original frame {frame}")
    records[frame] = state
    if render:
        img = env.camera_image_tensors[0].detach().cpu().numpy().astype(np.uint8)
        img = img.reshape(img.shape[0], -1, 4)[:, :, :3]
        if not cv2.imwrite(str(output / "images" / f"{frame:05d}.png"), img):
            raise RuntimeError("Could not save camera frame")
    if len(records) == 304:
        data = {key: np.stack([records[f][key] for f in range(304)]) for key in state}
        assert np.unique(data["rollout_id"]).size == 1
        assert all(np.isfinite(v).all() for v in data.values())
        np.savez_compressed(output / "trajectory.npz", **data)


InterMimic.save_cam_imgs = capture
InterMimic.save_cam_segs = lambda *a, **kw: None
if not render:
    InterMimic.render_camera_sensors = lambda *a, **kw: None
runpy.run_path("intermimic/run.py", run_name="__main__")
