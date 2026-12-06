"""Compare proxy depths to sparse multiview observations at unused design viewpoints."""

import json
from pathlib import Path
import numpy as np
import pycolmap
from PIL import Image


def sample(root):
    rec = pycolmap.Reconstruction(root / "sparse/0")
    info = json.loads((root / "metric.json").read_text())
    views = json.loads((root / "heldout.json").read_text())
    result = {}
    for image in rec.images.values():
        if image.name not in views:
            continue
        cam = rec.camera(image.camera_id)
        f, cx, cy = cam.params[:3]
        with Image.open(root / "renders" / (Path(image.name).stem + ".png")) as rgb:
            w, h = rgb.size
        measurements = []
        for observation in image.points2D:
            if not observation.has_point3D():
                continue
            pt = rec.point3D(observation.point3D_id)
            if pt.error > 2 or pt.track.length() < 3:
                continue
            xyz = image.cam_from_world() * pt.xyz
            if xyz[2] <= 0:
                continue
            # Saved Blender reference renders use an ideal pinhole. Project 3D tracks
            # through that pinhole rather than sampling at distorted video pixels.
            u = int((f * xyz[0] / xyz[2] + cx) * w / cam.width)
            v = int((f * xyz[1] / xyz[2] + cy) * h / cam.height)
            if 0 <= u < w and 0 <= v < h:
                measurements.append(
                    [u, v, float(xyz[2] * info["scale_m_per_sfm_unit"])]
                )
        result[Path(image.name).stem] = measurements
    (root / "reference_tracks.json").write_text(json.dumps(result))
