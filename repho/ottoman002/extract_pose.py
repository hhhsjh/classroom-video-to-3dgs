"""Convert the local GVHMR/ViTPose outputs and preserve the phone's video timestamps."""

from pathlib import Path
import cv2
import numpy as np
import torch


def extract(root):
    data = torch.load(root / "body/hmr4d_results.pt", map_location="cpu", weights_only=True)
    kp = torch.load(root / "body/preprocess/vitpose.pt", map_location="cpu", weights_only=True)
    arrays = {"kp": kp.numpy()}
    for space in ("incam", "global"):
        for key, tensor in data["smpl_params_" + space].items():
            arrays[space + "_" + key] = tensor.numpy()
    video = cv2.VideoCapture(str(root / "002.mp4"))
    times = []
    try:
        while video.read()[0]:
            times.append(video.get(cv2.CAP_PROP_POS_MSEC) * 0.001)
    finally:
        video.release()
    if len(times) != 295 or not np.all(np.diff(times) > 0) or arrays["kp"].shape != (295, 17, 3):
        raise ValueError(
            "Expected the 295-frame 002 sequence with increasing timestamps and 17 keypoints"
        )
    if any(len(v) != 295 or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Missing or invalid GVHMR frames")
    np.save(root / "timestamps.npy", times)
    np.savez(root / "pose.npz", **arrays)


if __name__ == "__main__":
    extract(Path(__file__).resolve().parent)
