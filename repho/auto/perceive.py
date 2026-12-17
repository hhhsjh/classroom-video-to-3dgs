"""Remote worker. Run under the RoboSkills environment with MoGe-3, GeoCalib and SAM 3."""

import argparse
import json
from pathlib import Path
import numpy as np
import cv2

CATEGORIES = (
    "box",
    "cardboard box",
    "crate",
    "storage bin",
    "suitcase",
    "package",
    "stool",
    "ottoman",
    "cushion",
    "footstool",
    "basket",
    "container",
    "small table",
    "rigid object",
)


def read_frames(path, indices):
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(max(indices) + 1):
            if not cap.grab():
                raise ValueError("Video ended before the pose stream")
            if i in indices:
                ok, im = cap.retrieve()
                if not ok:
                    raise ValueError("Frame decode failed")
                yield i, im
    finally:
        cap.release()


def choose(model, video, wrist, visibility):
    # Score competing descriptions across the video. Penalize static background detections.
    n = len(wrist)
    samples = {}
    for i, im in read_frames(video, set(np.linspace(0, n - 1, 7).astype(int))):
        h, w = im.shape[:2]
        samples[i] = model.detect(cv2.resize(im, (w // 2, h // 2))[:, :, ::-1], CATEGORIES, 0.24)
    scores = {}
    for label in CATEGORIES:
        matches = []
        for i, dets in samples.items():
            ranks = []
            for item in dets[label]:
                mask = item["mask"]
                if not 0.008 < mask.mean() < 0.60:
                    continue
                yy, xx = np.where(mask)
                center = np.array([xx.mean(), yy.mean()])
                distance = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 3)
                points = np.nan_to_num(wrist[i] / 2).astype(int)
                d = distance[points[:, 1].clip(0, h // 2 - 1), points[:, 0].clip(0, w // 2 - 1)]
                proximity = (np.exp(-d / (0.07 * w)) * np.nan_to_num(visibility[i])).mean()
                ranks.append((float(item["score"] + 0.8 * proximity), center))
            if ranks:
                matches.append(max(ranks, key=lambda x: x[0]))
        if len(matches) >= 3:
            travel = np.ptp(np.stack([m[1] for m in matches]), 0)
            scores[label] = round(
                float(sum(m[0] for m in matches) / len(samples) + min(0.3, np.linalg.norm(travel) / w)),
                4,
            )
    if not scores:
        raise ValueError("No persistent carry object detected")
    return sorted(scores, key=scores.get, reverse=True), scores


def segment(folder, stride):
    from roboskills.tools.sam3.sam3 import Sam

    video = folder / "video.mp4"
    with np.load(folder / "image_hands.npz") as pose:
        wrist = pose["body_uv_px"][:, 15:17]
        vis = pose["body_visibility"][:, 15:17]
    n = len(wrist)
    indices = np.unique(np.r_[np.arange(0, n, stride), n - 1])
    masks = []
    people = []
    scores = []
    last = None
    model = Sam()
    try:
        labels, ranking = choose(model, video, wrist, vis)
        (folder / "labels.json").write_text(json.dumps(ranking, indent=2))
        print("labels", labels, ranking, flush=True)
        for i, im in read_frames(video, set(indices)):
            h, w = im.shape[:2]
            rgb = cv2.resize(im, (w // 2, h // 2))[:, :, ::-1]
            det = model.detect(rgb, labels[:3] + ["person"], 0.18)
            person = np.zeros(rgb.shape[:2], bool)
            for item in det["person"]:
                person |= item["mask"]
            best = -1
            chosen = np.zeros_like(person)
            for j, label in enumerate(labels[:3]):
                for item in det[label]:
                    cur = item["mask"]
                    if not 0.006 < cur.mean() < 0.60:
                        continue
                    overlap = 0 if last is None else (cur & last).sum() / max(1, (cur | last).sum())
                    score = item["score"] - 0.08 * j + 1.4 * overlap
                    if score > best:
                        best = score
                        chosen = cur
            if best > 0:
                last = chosen
            masks.append(chosen)
            people.append(person)
            scores.append(best)
            if len(scores) % 25 == 0:
                print("segmented", len(scores), len(indices), flush=True)
    finally:
        model.close()
    np.savez_compressed(
        folder / "masks.npz", mask=masks, person=people, scores=scores, indices=indices, size=[w, h]
    )


def compact(folder):
    with np.load(folder / "depth/depth.npz") as f:
        dep = f["depth"]
        n, h, w = dep.shape
        if not np.array_equal(f["frames"], np.arange(n)):
            raise ValueError("Need one depth per source frame")
        small = dep[:, ::6, ::6].copy()
        small[~f["valid"][:, ::6, ::6]] = 0
        np.savez_compressed(folder / "metric.npz", depth=small, K=f["K"], stride=6, size=[w, h])
    print("depth", n, w, h, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--stage", choices=["full", "segment", "compact"], default="full")
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()
    d = args.folder.resolve()
    if args.stage == "full":
        from roboskills.tools.moge3.moge3 import estimate_depth
        from roboskills.tools.geocalib.geocalib import estimate_gravity

        estimate_depth(d / "video.mp4", d / "depth")
        estimate_gravity(d / "video.mp4", d / "gravity")
    if args.stage != "compact":
        segment(d, args.stride)
    if args.stage != "segment":
        compact(d)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
