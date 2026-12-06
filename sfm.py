"""Decode a monocular video and recover camera intrinsics, poses and tracks."""

from pathlib import Path
import json
import cv2
import numpy as np
import pycolmap as pc


def extract(video, root, limit):
    target = root / "photos"
    target.mkdir(exist_ok=True, parents=True)
    clip = cv2.VideoCapture(str(video))
    if not clip.isOpened():
        raise ValueError(f"Cannot decode {video.name}")
    total = int(clip.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = clip.get(cv2.CAP_PROP_FPS)
    if total < 18 or not np.isfinite(fps) or fps <= 0:
        clip.release()
        raise ValueError(
            "Need a video with valid frame count, frame rate and at least 18 frames."
        )
    stride = max(1, int(np.ceil(total / limit)), int(fps / 3))
    frames = []
    best = None
    index = 0

    def flush(candidate):
        _, i, im = candidate
        name = f"f{i:07d}.jpg"
        ok, encoded = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 91])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        encoded.tofile(target / name)
        frames.append({"name": name, "frame": i, "seconds": round(i / fps, 3)})

    try:
        while clip.grab():
            if index % stride in {0, stride // 2}:
                ok, im = clip.retrieve()
                if not ok:
                    raise IOError(f"Cannot decode frame {index}")
                width = min(256, im.shape[1])
                small = cv2.resize(
                    im, (width, max(1, round(im.shape[0] * width / im.shape[1])))
                )
                sharp = cv2.Laplacian(
                    cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F
                ).var()
                if best is None or sharp > best[0]:
                    best = (sharp, index, im.copy())
            index += 1
            if index % stride == 0 and best is not None:
                flush(best)
                best = None
        if best is not None:
            flush(best)
    finally:
        clip.release()
    if len(frames) < 18:
        raise ValueError("Too few sampled frames for pose recovery.")
    (root / "frames.json").write_text(json.dumps(frames, indent=2))
    return frames


def reconstruct(root):
    photos = root / "photos"
    frames = json.loads((root / "frames.json").read_text())
    db = root / "features.db"
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.default_focal_length_factor = 0.87
    extract = pc.FeatureExtractionOptions()
    extract.max_image_size = 1080
    extract.sift.max_num_features = 3200
    extract.num_threads = 6
    pc.extract_features(
        db,
        photos,
        camera_mode=pc.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extract,
        device=pc.Device.cpu,
    )
    # Nearby video frames plus visually similar, temporally distant candidates for loop closure.
    desc = []
    for frame in frames:
        im = cv2.imdecode(np.fromfile(photos / frame["name"], np.uint8), 1)
        desc.append(
            cv2.resize(im, (16, 24), interpolation=cv2.INTER_AREA).astype(float).ravel()
            / 255
        )
    desc = np.array(desc)
    pairs = set()
    for i in range(len(frames)):
        for j in range(i + 1, min(i + 8, len(frames))):
            pairs.add((i, j))
        dist = np.mean((desc - desc[i]) ** 2, axis=1)
        dist[max(0, i - 11) : i + 12] = np.inf
        for _ in range(5):
            j = int(dist.argmin())
            if not np.isfinite(dist[j]):
                break
            pairs.add(tuple(sorted((i, j))))
            dist[max(0, j - 2) : j + 3] = np.inf
    # Colour similarity alone misses revisits in repetitive aisles. Retrieve additional
    # candidate pairs from a run-specific vocabulary of local SIFT descriptors.
    import sqlite3

    with sqlite3.connect(db) as conn:
        records = conn.execute(
            "SELECT name,rows,data FROM descriptors JOIN images USING(image_id) ORDER BY name"
        ).fetchall()
    by_name = {
        n: np.frombuffer(b or b"", np.uint8).reshape(rows, 128)
        for n, rows, b in records
    }
    descriptors = [by_name[f["name"]] for f in frames]
    rng = np.random.default_rng(8)
    training = np.concatenate(
        [
            v[rng.choice(len(v), min(45, len(v)), replace=False)]
            for v in descriptors
            if len(v)
        ]
    ).astype("f4")
    cv2.setNumThreads(6)
    cv2.setRNGSeed(8)
    size = min(512, len(training))
    _, _, words = cv2.kmeans(
        training,
        size,
        None,
        (cv2.TERM_CRITERIA_MAX_ITER, 12, 0),
        1,
        cv2.KMEANS_PP_CENTERS,
    )
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=24))
    matcher.add([words])
    matcher.train()
    bow = np.array(
        [
            np.bincount(
                [m.trainIdx for m in matcher.match(v.astype("f4"))], minlength=size
            )
            if len(v)
            else np.zeros(size)
            for v in descriptors
        ],
        dtype=float,
    )
    bow = np.sqrt(bow / (bow.sum(1, keepdims=True) + 1e-9)) * np.log(
        1 + len(frames) / (1 + (bow > 0).sum(0))
    )
    bow /= np.maximum(np.linalg.norm(bow, axis=1, keepdims=True), 1e-6)
    for i, scores in enumerate(bow @ bow.T):
        scores[max(0, i - 18) : i + 19] = -np.inf
        for _ in range(12):
            j = int(scores.argmax())
            if not np.isfinite(scores[j]):
                break
            pairs.add(tuple(sorted((i, j))))
            scores[max(0, j - 3) : j + 4] = -np.inf
    pairfile = root / "pairs.txt"
    pairfile.write_text(
        "".join(f"{frames[i]['name']} {frames[j]['name']}\n" for i, j in sorted(pairs))
    )
    pp = pc.ImportedPairingOptions()
    pp.match_list_path = pairfile
    m = pc.FeatureMatchingOptions()
    m.num_threads = 8
    pc.match_image_pairs(
        db, pairing_options=pp, matching_options=m, device=pc.Device.cpu
    )
    opt = pc.IncrementalPipelineOptions()
    opt.num_threads = 8
    opt.random_seed = 42
    opt.ba_local_max_num_iterations = 15
    opt.ba_global_max_num_iterations = 28
    opt.ba_global_frames_ratio = 1.35
    opt.ba_global_points_ratio = 1.35
    opt.ba_global_max_refinements = 2
    opt.min_model_size = 12
    opt.mapper.abs_pose_min_num_inliers = 17
    opt.mapper.abs_pose_min_inlier_ratio = 0.09
    opt.mapper.init_min_tri_angle = 7
    opt.mapper.filter_min_tri_angle = 0.7
    opt.triangulation.min_angle = 0.8
    maps = root / "maps"
    maps.mkdir(exist_ok=True)
    models = pc.incremental_mapping(db, photos, maps, options=opt)
    if not models:
        raise RuntimeError(
            "SfM failed; check overlap, parallax, blur and video orientation."
        )
    best = max(models.values(), key=lambda rec: rec.num_reg_images())
    if best.num_reg_images() < max(18, 0.45 * len(frames)):
        raise RuntimeError(
            f"Only {best.num_reg_images()}/{len(frames)} frames registered. Try a denser sampling or slower capture."
        )
    dest = root / "sparse" / "0"
    dest.mkdir(parents=True, exist_ok=True)
    best.write(dest)
    (root / "sfm.json").write_text(
        json.dumps(
            dict(
                extracted=len(frames),
                registered=best.num_reg_images(),
                points=best.num_points3D(),
                median_track_reproj_px=float(
                    np.median([p.error for p in best.points3D.values()])
                ),
            ),
            indent=2,
        )
    )
