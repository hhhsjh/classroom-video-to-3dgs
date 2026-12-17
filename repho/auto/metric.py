"""Metric tracking from background correspondences, learned depth and segmented cuboid silhouettes."""

from pathlib import Path
from itertools import product
import json
import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R, Slerp
from .observations import smooth, norm, unit, load
from .plan import intervals


def matrix(rot, tr):
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = tr
    return out


def cloud(depth, K, stride):
    v, u = np.indices(depth.shape)
    return (
        np.stack(
            ((u * stride - K[0, 2]) / K[0, 0], (v * stride - K[1, 2]) / K[1, 1], np.ones(depth.shape)),
            2,
        )
        * depth[:, :, None]
    )


def plane(points, up):
    z = points @ up
    valid = (z < -0.35) & (z > -2.8)
    pts = points[valid]
    if len(pts) < 80:
        raise ValueError("Cannot find enough ground pixels")
    # RANSAC, restricted to normals close to the estimated gravity direction.
    rng = np.random.default_rng(0)
    sample = pts[rng.integers(len(pts), size=(1400, 3))]
    normals = unit(np.cross(sample[:, 1] - sample[:, 0], sample[:, 2] - sample[:, 0]))
    normals *= np.sign(normals @ up)[:, None]
    good = normals @ up > 0.965
    axes = normals[good]
    origin = sample[good, 0]
    if not len(axes):
        raise ValueError("No plausible floor plane")
    distances = -(origin * axes).sum(1)
    test = pts[:: max(1, len(pts) // 2500)]
    support = (abs(test @ axes.T + distances) < 0.035).sum(0)
    idx = int(np.argmax(support))
    a, h = axes[idx], distances[idx]
    for _ in range(3):
        inliers = pts[np.abs(pts @ a + h) < 0.045]
        if len(inliers) < 50:
            raise ValueError("Floor plane has too few inliers")
        a = np.linalg.svd(inliers - inliers.mean(0), full_matrices=False)[2][-1]
        if a @ up < 0:
            a = -a
        h = -np.median(inliers @ a)
    if a @ up < 0.95 or not 0.35 < h < 2.8:
        raise ValueError("Unreliable ground plane")
    right = unit(np.cross([0.0, 0.0, 1.0], a))
    return matrix(np.stack([right, np.cross(a, right), a]), [0, 0, h]), len(inliers)


def features(video, indices, mask, person):
    sift = cv2.SIFT_create(nfeatures=2800, contrastThreshold=0.012)
    cap = cv2.VideoCapture(str(video))
    result = []
    try:
        for i in range(int(indices[-1]) + 1):
            if not cap.grab():
                raise ValueError("Missing frame")
            if i not in indices:
                continue
            _, im = cap.retrieve()
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            blocked = mask[len(result)] | person[len(result)]
            exclude = cv2.dilate(blocked.astype("uint8"), np.ones((17, 17), np.uint8))
            allowed = cv2.resize(1 - exclude, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
            points, desc = sift.detectAndCompute(gray, allowed * 255)
            if desc is None or len(points) < 24:
                raise ValueError(f"Too little static background at {i}")
            result.append((np.array([p.pt for p in points]), desc))
    finally:
        cap.release()
    return result


def relative(first, second, depth, K, stride):
    src, qa = first
    dst, qb = second
    good = [
        (a.queryIdx, a.trainIdx)
        for a, b in cv2.BFMatcher().knnMatch(qa, qb, k=2)
        if a.distance < 0.76 * b.distance
    ]
    if len(good) < 10:
        return
    i, j = np.asarray(good).T
    u, v = src[i], dst[j]
    sample = (u / stride).round().astype(int).clip(0, np.array(depth.shape[::-1]) - 1)
    z = depth[sample[:, 1], sample[:, 0]]
    ok = (z > 0.25) & (z < 15)
    if ok.sum() < 10:
        return
    xyz = (np.c_[u[ok], np.ones(ok.sum())] @ np.linalg.inv(K).T) * z[ok, None]
    v = v[ok]
    success, r, t, idx = cv2.solvePnPRansac(
        xyz,
        v,
        K,
        None,
        iterationsCount=250,
        reprojectionError=3,
        confidence=0.998,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or len(idx) < 9:
        return
    keep = idx[:, 0]
    r, t = cv2.solvePnPRefineLM(xyz[keep], v[keep], K, None, r, t)
    pix = cv2.projectPoints(xyz[keep], r, t, K, None)[0][:, 0]
    error = float(np.median(norm(pix - v[keep])))
    delta = matrix(cv2.Rodrigues(r)[0], t.ravel())
    cov = float(np.sqrt(np.prod(np.maximum(np.ptp(v[keep], axis=0), 1))))
    weight = min(len(idx), 160) ** 0.65 * min(1, cov / 450) / (1 + error)
    if norm(t.ravel()) > 3 or norm(r.ravel()) > 1.45:
        return
    return delta, weight, len(keep), error


def camera_track(video, key, mask, person, depth, K, stride, up):
    cv2.setRNGSeed(17)
    feats = features(video, key, mask, person)
    grid = cloud(depth[0], K, stride)
    valid = (depth[0] > 0.15) & (depth[0] < 12)
    bg = cv2.resize(
        (~(mask[0] | person[0])).astype("uint8"), valid.shape[::-1], interpolation=cv2.INTER_NEAREST
    )
    world, num = plane(grid[valid & (bg > 0)], unit(up))
    centers = [np.eye(4)]
    edges = []
    stats = []
    for j in range(1, len(key)):
        attempts = []
        for i in sorted({0, *[j - x for x in (1, 2, 4, 8, 16, 24, 32, 48) if j >= x]}):
            result = relative(feats[i], feats[j], depth[key[i]], K, stride)
            if result is None:
                continue
            d, weight, inliers, err = result
            attempts.append((weight / (1 + 0.12 * i), i, d, inliers, err))
            edges.append((i, j, d, weight))
        if not attempts:
            raise ValueError(f"No background matches at {key[j]}")
        _, i, d, k, e = max(attempts, key=lambda a: a[0])
        centers.append(d @ centers[i])
        stats.append([int(key[j]), int(key[i]), k, e])
    # Refine all camera poses jointly, fixing the first frame to remove gauge freedom.
    from scipy.sparse import lil_matrix

    first, second, trans, weight = zip(*edges)
    first = np.array(first)
    second = np.array(second)
    trans = np.array(trans)
    weight = np.sqrt(np.array(weight))[:, None]
    centers = np.array(centers)
    p0 = np.c_[R.from_matrix(centers[1:, :3, :3]).as_rotvec(), centers[1:, :3, 3]]

    def residual(p):
        x = np.vstack([np.zeros(6), p.reshape(-1, 6)])
        rot = R.from_rotvec(x[:, :3]).as_matrix()
        offset = x[:, 3:]
        expected = trans[:, :3, :3] @ rot[first]
        rot_err = expected @ rot[second].transpose(0, 2, 1)
        rv = np.stack(
            [
                rot_err[:, 2, 1] - rot_err[:, 1, 2],
                rot_err[:, 0, 2] - rot_err[:, 2, 0],
                rot_err[:, 1, 0] - rot_err[:, 0, 1],
            ],
            1,
        )
        tr = np.einsum("nij,nj->ni", trans[:, :3, :3], offset[first]) + trans[:, :3, 3] - offset[second]
        return (np.c_[rv * 2, tr] * weight).ravel()

    pattern = lil_matrix((len(edges) * 6, p0.size), dtype=int)
    for m, (i, j, _, _) in enumerate(edges):
        for slot in (i, j):
            if slot:
                pattern[6 * m : 6 * m + 6, 6 * slot - 6 : 6 * slot] = 1
    sol = least_squares(
        residual, p0.ravel(), loss="soft_l1", f_scale=0.025, jac_sparsity=pattern.tocsr(), max_nfev=35
    )
    cam = sol.x.reshape(-1, 6)
    centers[1:, :3, :3] = R.from_rotvec(cam[:, :3]).as_matrix()
    centers[1:, :3, 3] = cam[:, 3:]
    wc = world @ np.linalg.inv(centers)
    t = np.arange(len(depth))
    poses = np.tile(np.eye(4), (len(t), 1, 1))
    poses[:, :3, :3] = Slerp(key, R.from_matrix(wc[:, :3, :3]))(t).as_matrix()
    poses[:, :3, 3] = np.stack([np.interp(t, key, axis) for axis in wc[:, :3, 3].T], 1)
    return poses, dict(floor_inliers=num, camera_matches=stats, edges=len(edges))


SIGNS = np.array(list(product((-1, 1), repeat=3)), float)
ANGLES = np.arange(72) * np.pi / 36
NORMALS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])


def box_observation(mask, depth, K, stride, wc, size):
    w, h = size
    inside = cv2.erode(mask.astype("uint8"), np.ones((7, 7), np.uint8))
    all_pts = cloud(depth, K, stride)
    u, v = np.meshgrid(np.arange(depth.shape[1]) * stride, np.arange(depth.shape[0]) * stride)
    select = inside[
        (v * mask.shape[0] // h).clip(0, mask.shape[0] - 1),
        (u * mask.shape[1] // w).clip(0, mask.shape[1] - 1),
    ]
    points = all_pts[(select > 0) & (depth > 0.15) & (depth < 12)] @ wc[:3, :3].T + wc[:3, 3]
    if len(points) < 50:
        return None
    # Remove depth bleed at the contour, retaining all three visible faces.
    center = np.median(points, 0)
    d = norm(points - center)
    points = points[d < np.percentile(d, 98.7) * 1.04]
    hull = cv2.convexHull(np.argwhere(mask)[:, ::-1].copy().astype("f4"))[:, 0]
    hull = (hull + 0.5) * np.array(size) / mask.shape[::-1]
    return points, (hull @ NORMALS).max(0), hull


def initial_box(points):
    angles = np.linspace(-np.pi / 4, np.pi / 4, 161)
    rot = R.from_rotvec(angles[:, None] * np.array([0, 0, 1])).as_matrix()
    local = points[:: max(1, len(points) // 700)] @ rot
    lo, hi = np.percentile(local, [0.8, 99.2], axis=1)
    j = np.argmin(np.prod((hi - lo)[:, :2], 1))
    center = rot[j] @ ((lo[j] + hi[j]) / 2)
    dims = hi[j] - lo[j]
    dims[2] = hi[j, 2]
    center[2] = dims[2] / 2
    return center, dims, angles[j]


def fit_boxes(key, obs, wc, K):
    init = [initial_box(v[0]) for v in obs[: max(3, len(key) // 14)] if v is not None]
    if len(init) < 2:
        raise ValueError("Object is missing at the start")
    start = np.median([p[0] for p in init], 0)
    angles = np.array([p[2] for p in init])
    yaw = np.angle(np.mean(np.exp(4j * angles))) / 4
    dims = np.median([p[1][[1, 0, 2]] if abs(p[2] - yaw) > np.pi / 4 else p[1] for p in init], 0)
    if dims.min() < 0.06 or dims.max() > 2.5:
        raise ValueError("Unreliable initial box dimensions")

    def project(verts, cam):
        x = (verts - cam[:3, 3]) @ cam[:3, :3]
        uv = x @ K.T
        return uv[:, :2] / np.maximum(uv[:, 2:], 0.08)

    def floor_error(x):
        size = x[:3]
        center = np.r_[x[3:5], size[2] / 2]
        rot = R.from_rotvec([0, 0, x[5]]).as_matrix()
        pts = (SIGNS * size / 2) @ rot.T + center
        terms = []
        for t, item in zip(key[: len(init)], obs[: len(init)]):
            if item is None:
                continue
            samples, support, _ = item
            terms.extend(((project(pts, wc[t]) @ NORMALS).max(0) - support) / 5)
            local = (samples[:: max(1, len(samples) // 120)] - center) @ rot
            terms.extend((abs(local) - size / 2).max(1) / 0.024)
        return np.r_[terms, (size - dims) / 0.025, (center - start) / 0.04, (x[5] - yaw) / 0.08]

    x = np.r_[dims, start[:2], yaw]
    bound = np.r_[dims * 0.27, 0.22, 0.22, 0.35]
    init_fit = least_squares(
        floor_error, x, bounds=(x - bound, x + bound), loss="soft_l1", f_scale=1.8
    ).x
    size = init_fit[:3]
    prev = np.r_[init_fit[3:5], size[2] / 2, 0.0, 0.0, init_fit[5]]
    box = SIGNS * size / 2
    fits = []
    errors = []
    ious = []
    for i, item in zip(key, obs):
        if item is None:
            fits.append(np.full(6, np.nan))
            errors.append(999.0)
            ious.append(0.0)
            continue
        points, support, hull = item
        sample = points[:: max(1, len(points) // 110)]

        def objective(p):
            rot = R.from_rotvec(p[3:]).as_matrix()
            proj = project(box @ rot.T + p[:3], wc[i])
            pix = (proj @ NORMALS).max(0) - support
            # Under occlusion the predicted contour can be outside the visible region.
            dist = (np.abs((sample - p[:3]) @ rot) - size / 2).max(1)
            return np.r_[
                pix / 6,
                dist / 0.052,
                (p - prev) / [0.095, 0.095, 0.12, 0.065, 0.065, 0.085],
                p[3:5] / 0.065,
                (p[5] - init_fit[-1]) / 0.35,
            ]

        result = least_squares(objective, prev, loss="soft_l1", f_scale=1.7, max_nfev=25)
        p = result.x
        projected = project(box @ R.from_rotvec(p[3:]).as_matrix().T + p[:3], wc[i])
        hull1 = cv2.convexHull(projected.astype("f4"))
        hull2 = hull.astype("f4")
        overlap, _ = cv2.intersectConvexConvex(hull1, hull2)
        iou = overlap / max(1, cv2.contourArea(hull1) + cv2.contourArea(hull2) - overlap)
        ious.append(float(iou))
        err = np.median(abs((projected @ NORMALS).max(0) - support))
        errors.append(float(err))
        if iou > 0.58:
            prev = p
            fits.append(p)
        else:
            fits.append(np.full(6, np.nan))
    keep = np.isfinite(np.array(fits)[:, 0])
    if keep.mean() < 0.75 or np.diff(np.r_[key[0], key[keep], key[-1]]).max() > 18:
        raise ValueError("Insufficient visible object coverage")
    raw = np.stack(
        [np.interp(np.arange(len(wc)), key[keep], channel[keep]) for channel in np.array(fits).T], 1
    )
    return (
        size,
        raw,
        dict(
            median_hull_iou=float(np.median(ious)),
            hull_iou=ious,
            contour_error_px=errors,
            observed=int(keep.sum()),
        ),
    )


def stabilize(raw, dims, clock):
    n = len(clock)
    t = np.arange(n)
    rate = 1 / np.median(np.diff(clock))
    motion = smooth(median_filter(raw, size=(3, 1), mode="nearest"), max(1.0, rate * 0.075))
    z = motion[:, 2] - dims[2] / 2
    window = max(5, int(0.6 * rate))
    baseline = np.interp(t, [0, n - 1], [np.median(z[:window]), np.median(z[-window:])])
    height = z - baseline
    threshold = max(0.04, 0.12 * np.percentile(height, 95))
    lifts = [(a, b) for a, b in intervals(height > threshold) if b - a > rate * 0.23]
    if len(lifts) != 1:
        raise ValueError(f"Cannot isolate a single lift in depth observations: {len(lifts)}")
    a, b = lifts[0]
    if a < window or n - b < window:
        raise ValueError("Need rest samples before and after the lift")
    # Rest poses are estimated from robust temporal medians; translation remains free under load.
    start = np.median(motion[: a - 3], 0)
    end = np.median(motion[b + 3 :], 0)
    u = np.clip((t - a) / (b - a), 0, 1)
    ref = motion.copy()
    w = np.clip(
        np.minimum((t - a + 0.30 * rate) / (0.46 * rate), (b - t + 0.30 * rate) / (0.46 * rate)), 0, 1
    )
    w = w * w * (3 - 2 * w)
    steady = start + u[:, None] * (end - start)
    steady[:, 3:5] = 0
    ref = steady + w[:, None] * (ref - steady)
    rot = R.from_rotvec(ref[:, 3:]).as_matrix()
    h = np.maximum(0, height) * np.clip(2 * w, 0, 1)
    ref[:, 2] = np.maximum(h + dims[2] / 2, abs(rot[:, 2]) @ (dims / 2))
    box = np.tile(np.eye(4), (n, 1, 1))
    box[:, :3, :3] = rot
    box[:, :3, 3] = ref[:, :3]
    return box, (a, b)


def estimate(video, folder, clock):
    folder = Path(folder)
    with np.load(folder / "metric.npz") as dep:
        depth = dep["depth"].astype(float)
        K = dep["K"].astype(float)
        stride = int(dep["stride"])
        size = dep["size"]
    up = np.array(json.loads((folder / "gravity.json").read_text())["up"])[0]
    with np.load(folder / "masks.npz") as ma:
        key = ma["indices"]
        mask = ma["mask"]
        person = ma["person"]
        if (
            len(depth) != len(clock)
            or key[-1] != len(clock) - 1
            or not np.array_equal(size, ma["size"])
        ):
            raise ValueError("Perception results do not match the source")
    sel = np.unique(np.r_[np.arange(0, len(key), 3), len(key) - 1])
    wc, stats = camera_track(video, key[sel], mask[sel], person[sel], depth, K, stride, up)
    obs = [box_observation(m, depth[i], K, stride, wc[i], size) for m, i in zip(mask, key)]
    dims, raw, quality = fit_boxes(key, obs, wc, K)
    box, lift = stabilize(raw, dims, clock)
    origin = box[0].copy()
    origin[2, 3] = 0
    change = np.linalg.inv(origin)
    obj = change @ box
    cam = change @ wc
    if (folder / "render_camera.npz").exists():
        raise ValueError("Use a fresh measurement directory without camera overrides")

    # A second scale cue is the visible standing subject's foot height. Use the independent
    # pose translation estimate only while both ankles are confidently observed at rest.
    def write_track():
        np.savez_compressed(
            folder / "agent_track.npz", K=K, dims=dims, ref=obj, world_from_camera=cam, timestamps=clock
        )

    write_track()
    z = load(folder, clock)
    upright = (
        (z.visibility[:, 27:29].min(1) > 0.9) & (z.rel[:, 27:29, 2].max(1) < -0.58) & (z.height < 0.01)
    )
    eligible = upright & ((z.times < z.times[-1] * 0.18) | (z.times > z.times[-1] * 0.82))
    ratio = 1.0
    if eligible.sum() >= 10:
        h = z.camera[eligible, 2, 3]
        ground = z.root[eligible, 2] + z.rel[eligible, 27:29, 2].mean(1) - 0.089
        scale = 1 - ground / h
        median = float(np.median(scale))
        if 0.82 < median < 1.22 and np.median(abs(scale - median)) < 0.05:
            ratio = median
    dims *= ratio
    obj[:, :3, 3] *= ratio
    cam[:, :3, 3] *= ratio
    write_track()
    stats.update(standing_scale=ratio, standing_frames=int(eligible.sum()))
    np.savez_compressed(
        folder / "measurement.npz", raw=raw, world_from_camera=wc, key=key, origin=origin
    )
    stats.update(quality)
    stats.update(
        dims_m=dims.tolist(),
        source_lift=lift,
        camera_height_m=float(cam[0, 2, 3]),
        object_label=max((labels := json.loads((folder / "labels.json").read_text())), key=labels.get),
    )
    # Report both the pre-filter fit and the final floor-constrained box in source pixels.
    overlaps = []
    for i, m in zip(key, mask):
        world = (SIGNS * dims / 2) @ obj[i, :3, :3].T + obj[i, :3, 3]
        image = (world - cam[i, :3, 3]) @ cam[i, :3, :3] @ K.T
        uv = image[:, :2] / image[:, 2:] * np.array(m.shape[::-1]) / size
        canvas = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(canvas, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
        overlaps.append(float((m & canvas).sum() / max(1, (m | canvas).sum())))
    stats.update(
        mask_iou=overlaps,
        median_mask_iou=float(np.median(overlaps)),
        median_reprojection_px=float(np.median(np.array(stats["camera_matches"])[:, 3])),
    )
    (folder / "tracking.json").write_text(json.dumps(stats, indent=2))
    return stats
