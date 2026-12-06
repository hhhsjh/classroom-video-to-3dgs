"""Encode known Blender cameras and coloured mesh samples in gsplat's COLMAP input layout."""

from pathlib import Path
import struct, sys, json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def build(root):
    capture = json.loads((root / "capture.json").read_text())
    w, h = capture["width"], capture["height"]
    out = root / "sparse/0"
    out.mkdir(exist_ok=True, parents=True)
    records = []
    allpoints = []
    seen = set()
    cameras = {}
    splits = {}
    maxpix = 0.0
    for i in range(capture["views"]):
        key = f"view_{i:05d}"
        name = key + ".png"
        im = np.asarray(Image.open(root / "images" / name).convert("RGB"))
        assert im.shape[:2] == (h, w)
        with np.load(root / "rays" / (key + ".npz")) as d:
            test = bool(d["test"])
            f = float(d["fx"])
            C = d["c2w"].copy()
            xyz = d["xyz"].astype(float)
            uv = d["uv"]
            is_chair = d["chair"]
            kind = d["kind"].item()
        assert test == (i % 8 == 0) and np.allclose(
            C[:3, :3].T @ C[:3, :3], np.eye(3), atol=1.0e-5
        )
        cam_id = cameras.setdefault(f, len(cameras) + 1)
        R = C[:3, :3].T
        t = -R @ C[:3, 3]
        q = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
        pc = xyz @ R.T + t
        proj = f * pc[:, :2] / pc[:, 2, None] + [w / 2, h / 2]
        maxpix = max(maxpix, float(np.linalg.norm(proj - (uv + 0.5), axis=1).max()))
        obs = []
        splits[name] = dict(
            split="test" if test else "train",
            kind=kind,
            c2w_cv=C.tolist(),
            fx=f,
            fy=f,
            cx=w / 2,
            cy=h / 2,
        )
        if not test:
            for pt, (u, v), chair in zip(xyz, uv, is_chair):
                # Finer voxels on the target retain thin rails and hole boundaries.
                voxel = tuple(
                    np.floor(pt / (0.008 if chair else 0.045)).astype(int)
                ) + (bool(chair),)
                if voxel in seen:
                    continue
                seen.add(voxel)
                pid = len(allpoints) + 1
                rgb = im[v, u]
                j = len(obs)
                obs.append((u + 0.5, v + 0.5, pid))
                allpoints.append((pt, rgb, i + 1, j))
        records.append((i + 1, cam_id, name, q, t, obs))
    if maxpix > 0.08 or len(allpoints) < 8:
        raise ValueError(("Invalid geometry or calibration", maxpix, len(allpoints)))
    with (out / "cameras.bin.tmp").open("wb") as a:
        a.write(struct.pack("<Q", len(cameras)))
        for f, idx in cameras.items():
            a.write(struct.pack("<iiQQdddd", idx, 1, w, h, f, f, w / 2, h / 2))
    with (out / "images.bin.tmp").open("wb") as a:
        a.write(struct.pack("<Q", len(records)))
        for idx, cid, name, q, t, obs in records:
            a.write(
                struct.pack("<i7di", idx, *q, *t, cid)
                + name.encode()
                + b"\x00"
                + struct.pack("<Q", len(obs))
            )
            for u, v, pid in obs:
                a.write(struct.pack("<ddq", u, v, pid))
    with (out / "points3D.bin.tmp").open("wb") as a:
        a.write(struct.pack("<Q", len(allpoints)))
        for j, (pt, col, i, k) in enumerate(allpoints, 1):
            a.write(struct.pack("<Q3d3BdQii", j, *pt, *col, 0.0, 1, i, k))
    for name in ["cameras", "images", "points3D"]:
        (out / (name + ".bin.tmp")).replace(out / (name + ".bin"))
    (root / "views.json").write_text(json.dumps(splits, indent=2))
    counts = {
        k: sum(v["split"] == k for v in splits.values()) for k in ["train", "test"]
    }
    report = dict(
        views=len(records),
        **counts,
        chair_train=sum(
            v["split"] == "train" and v["kind"] == "chair" for v in splits.values()
        ),
        chair_test=sum(
            v["split"] == "test" and v["kind"] == "chair" for v in splits.values()
        ),
        points=len(allpoints),
        max_geometric_reprojection_error_px=maxpix,
        initialization="First exact mesh hit per occupied voxel in train views, coloured with its rendered RGB. Held-out colours excluded. One known ray observation per initial point.",
    )
    (root / "dataset_check.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
