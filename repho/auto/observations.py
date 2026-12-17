"""Read observations, synchronize to the policy rate, and recover metric body cues."""

from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation, Slerp


def smooth(x, s=2):
    return gaussian_filter1d(x, s, axis=0, mode="nearest")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(1e-9, norm(x)[..., None])


def interpolate(x, index, t):
    x = np.asarray(x, dtype=float)
    result = []
    for v in x.reshape(len(x), -1).T:
        ok = np.isfinite(v)
        if not ok.any():
            raise ValueError("No valid samples for a required channel")
        result.append(np.interp(t, index[ok], v[ok]))
    return np.stack(result, axis=1).reshape(len(t), *x.shape[1:])


def transforms(x, index, t):
    if (
        x.shape != (len(index), 4, 4)
        or not np.isfinite(x).all()
        or not np.allclose(x[:, 3], [0, 0, 0, 1], atol=1e-4)
    ):
        raise ValueError("Invalid SE(3) observation")
    rot = x[:, :3, :3]
    if not np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=0.01):
        raise ValueError("Rotation has shear or scale")
    if not np.allclose(np.linalg.det(x[:, :3, :3]), 1, atol=0.01):
        raise ValueError("Observation rotations must have unit determinant")
    y = np.tile(np.eye(4), (len(t), 1, 1))
    y[:, :3, 3] = interpolate(x[:, :3, 3], index, t)
    y[:, :3, :3] = Slerp(index, Rotation.from_matrix(x[:, :3, :3]))(t).as_matrix()
    return y


def read_video(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    clock = []
    try:
        while cap.grab():
            clock.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    finally:
        cap.release()
    if len(clock) < 2:
        raise ValueError("Cannot decode input video")
    if not np.all(np.diff(clock) > 0):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Unknown frame rate")
        return np.arange(len(clock)) / fps
    return np.asarray(clock) - clock[0]


def detect(video, model, path, clock):
    """Optional fallback if no cached 33-point pose observation exists."""
    import cv2
    import mediapipe as mp

    v = mp.tasks.vision
    opts = v.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=v.RunningMode.VIDEO,
        num_poses=1,
    )
    uv = np.full((len(clock), 33, 2), np.nan)
    local = np.full((len(clock), 33, 3), np.nan)
    conf = np.zeros((len(clock), 33))
    cap = cv2.VideoCapture(str(video))
    try:
        with v.PoseLandmarker.create_from_options(opts) as detector:
            for i, t in enumerate(clock):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                pred = detector.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(t * 1000)
                )
                if pred.pose_landmarks:
                    uv[i] = [(j.x * rgb.shape[1], j.y * rgb.shape[0]) for j in pred.pose_landmarks[0]]
                    conf[i] = [j.visibility for j in pred.pose_landmarks[0]]
                    local[i] = [(j.x, j.y, j.z) for j in pred.pose_world_landmarks[0]]
    finally:
        cap.release()
    np.savez_compressed(path, body_uv_px=uv, body_local_m=local, body_visibility=conf)


@dataclass
class Clip:
    obj: np.ndarray
    dims: np.ndarray
    K: np.ndarray
    camera: np.ndarray
    source_times: np.ndarray
    times: np.ndarray
    uv: np.ndarray
    rel: np.ndarray
    visibility: np.ndarray
    root: np.ndarray
    floor: np.ndarray
    height: np.ndarray

    @property
    def n(self):
        return len(self.times)


def load(folder, clock=None, pose_file=None):
    folder = Path(folder)
    with np.load(folder / "agent_track.npz", allow_pickle=False) as z:
        ref = z["ref"]
        dims = z["dims"].astype(float)
        K = z["K"].astype(float)
        path = folder / "render_camera.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as camfile:
                camera = camfile["world_from_camera"]
        else:
            camera = z["world_from_camera"]
        if clock is None:
            if "timestamps" in z:
                clock = z["timestamps"]
            elif "fps" in z and float(z["fps"]) > 0:
                clock = np.arange(len(ref)) / float(z["fps"])
            else:
                raise ValueError("Need video, timestamps or fps")
    if dims.shape != (3,) or not np.isfinite(dims).all() or not (0.02 < dims.min() and dims.max() < 4):
        raise ValueError("Expected positive metric box dimensions")
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    clock = np.asarray(clock, float)
    if clock.ndim != 1 or len(clock) < 2:
        raise ValueError("Need at least two timestamps")
    clock = clock - clock[0]
    if clock.shape != (len(ref),) or not np.isfinite(clock).all() or not np.all(np.diff(clock) > 0):
        raise ValueError("Video and object trajectory must match frame for frame")
    if not 0.001 <= np.median(np.diff(clock)) <= 1 or clock[-1] > 3600:
        raise ValueError("Expected a short clip with timestamps in seconds")
    t = np.arange(round(clock[-1] * 30) + 1) / 30
    if len(t) < 48:
        raise ValueError("Clip too short for approach, lift and release")
    at = np.minimum(t, clock[-1])
    obj = transforms(ref, clock, at)
    cam = transforms(camera, clock, at)
    with np.load(pose_file or folder / "image_hands.npz", allow_pickle=False) as p:
        uv = p["body_uv_px"]
        local = p["body_local_m"]
        vis = p["body_visibility"]
    if (
        uv.shape != (len(clock), 33, 2)
        or local.shape != (len(clock), 33, 3)
        or vis.shape != (len(clock), 33)
    ):
        raise ValueError("Expected 33 MediaPipe keypoints synchronized to every source frame")
    use = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
    ok = np.isfinite(uv).all(2) & np.isfinite(local).all(2) & np.isfinite(vis)
    if (ok[:, use].mean(0) < 0.3).any():
        raise ValueError("Not enough valid pose samples")
    # Entire face channels may be missing. Exclude them from required interpolation.
    unused = sorted(set(range(33)) - set(use))
    uv = uv.astype(float)
    local = local.astype(float)
    uv[:, unused] = 0
    local[:, unused] = 0
    if (np.where(ok[:, [11, 12, 23, 24]], vis[:, [11, 12, 23, 24]], 0).max(1) > 0.2).mean() < 0.65:
        raise ValueError("Insufficient reliable torso detections")
    vis = np.clip(interpolate(np.where(ok, vis, 0), clock, at), 0, 1)
    uv = interpolate(uv, clock, at)
    local = interpolate(local, clock, at)
    local -= local[:, [23, 24]].mean(1, keepdims=True)
    # Weighted perspective translation in camera space, then transform to the Z-up ground plane.
    v = (uv[:, use] - K[:2, 2]) / K.diagonal()[:2]
    mat = np.zeros((*v.shape, 3))
    mat[..., :2] = np.eye(2)
    mat[..., 2] = -v
    rhs = v * local[:, use, 2:] - local[:, use, :2]
    A = mat.reshape(len(t), -1, 3)
    At = (
        (mat * np.maximum(vis[:, use], 0.04)[:, :, None, None] ** 2)
        .reshape(len(t), -1, 3)
        .transpose(0, 2, 1)
    )
    tr = np.linalg.solve(At @ A + np.eye(3) * 0.0001, At @ rhs.reshape(len(t), -1, 1))[..., 0]
    root = cam[:, :3, 3] + np.einsum("nij,nj->ni", cam[:, :3, :3], tr)
    root = smooth(median_filter(root, size=(5, 1), mode="nearest"), 2.1)
    rel = smooth(local @ cam[:, :3, :3].transpose(0, 2, 1), 1.5)
    rays = np.concatenate([uv[:, [27, 28]], np.ones((len(t), 2, 1))], axis=-1) @ np.linalg.inv(K).T
    rays = rays @ cam[:, :3, :3].transpose(0, 2, 1)
    eye = cam[:, None, :3, 3]
    floor = eye + rays * ((0.089 - eye[:, :, 2:]) / np.minimum(-0.04, rays[:, :, 2:]))
    extent = np.abs(obj[:, 2, :3]) @ (dims * 0.5)
    height = obj[:, 2, 3] - extent
    if height.min() < -0.04:
        raise ValueError("Object below floor, check metric axes and floor calibration")
    obj[:, 2, 3] = np.maximum(obj[:, 2, 3], extent)
    return Clip(obj, dims, K, cam, clock, t, uv, rel, vis, root, floor[:, :, :2], np.maximum(height, 0))
