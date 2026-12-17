"""Infer a carry episode. No sequence names or manually annotated phase labels enter the planner."""

from copy import deepcopy
import numpy as np
from scipy.ndimage import median_filter
from .observations import norm, smooth, unit


def intervals(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def detect_events(z):
    lifts = [(a, b) for a, b in intervals(median_filter(z.height, size=5) > 0.03) if b - a >= 5]
    if len(lifts) != 1:
        raise ValueError(
            f"Expected a single clear lift and placement, found {len(lifts)}. Split multi-lift clips."
        )
    a, b = lifts[0]
    if a < 14 or z.n - b < 14:
        raise ValueError("Include the approach and release around the lift")
    # Detect lowering/rising of the torso relative to the two upright intervals.
    high = np.median(np.r_[z.root[:10, 2], z.root[-10:, 2]])
    bent = smooth(z.root[:, 2], 2) < 0.74 * high
    before = np.flatnonzero(~bent[max(0, a - 45) : a])
    after = np.flatnonzero(~bent[b : min(z.n, b + 46)])
    grasp = int(np.clip(max(0, a - 45) + before[-1] + 1 if len(before) else a - 20, 9, a - 4))
    release = int(np.clip(b + after[0] if len(after) else b + 20, b + 4, z.n - 9))
    return [grasp, int(a), int(b), release]


def motion_window(path, lo, hi, origin, dest):
    d = dest - origin
    u = smooth((path[lo:hi] - origin) @ d / max(d @ d, 1e-6), 2)
    if len(u) < 4:
        return lo, hi
    start = np.flatnonzero(u > 0.09)
    end = np.flatnonzero(u > 0.91)
    a = max(lo, lo + int(start[0]) - 4) if len(start) else lo
    b = min(hi, lo + int(end[0]) + 5) if len(end) else hi
    if b - a < 18:
        mid = int(np.argmax(np.gradient(u))) + lo
        a = max(lo, min(hi - 22, mid - 11))
        b = min(hi, a + 22)
    return int(a), int(b)


def propose(z):
    g, a, b, r = detect_events(z)
    lo = min(15, g)
    hi = min(15, z.n - r)
    center = z.obj[:, :2, 3]
    facing = unit(np.median(z.root[:lo, :2], axis=0) - center[0])
    # Work in the object's local frame. Relabel its horizontal axes so the near face is +Y.
    rel = z.obj[0, :2, :2].T @ facing
    angle = round((np.arctan2(rel[1], rel[0]) - np.pi / 2) / (np.pi / 2)) * (np.pi / 2)
    side = np.array([np.cos(angle), np.sin(angle)])
    toward = np.array([-side[1], side[0]])
    size = np.abs(np.stack([side, toward])) @ z.dims[:2]
    axis = z.obj[:, :2, :2] @ side
    outward = unit(z.obj[:, :2, :2] @ toward)
    offset = float(size[1] / 2 + 0.253)
    pos = center + outward * offset
    stance = np.stack([pos + axis * 0.163, pos - axis * 0.163], axis=1)

    def end_pose(sl):
        estimate = np.median(z.floor[sl], axis=0)
        if np.max(norm(estimate - np.median(z.root[sl, :2], 0))) > 0.75:
            estimate = np.median(z.root[sl, None, :2] + z.rel[sl, [27, 28], :2], axis=0)
        return estimate

    first = end_pose(slice(0, lo))
    last = end_pose(slice(-hi, None))
    near = stance[a - 4].copy()
    far = stance[min(z.n - 1, b + 3)].copy()
    # Use upright, visible feet to refine an otherwise object-relative stance estimate.
    for footholds, idx in [(near, a), (far, b)]:
        stationary = norm(center - center[idx]) < 0.105
        for k in (0, 1):
            sample = stationary & (z.visibility[:, 27 + k] > 0.65) & (z.rel[:, 27 + k, 2] < -0.54)
            sample &= norm(z.floor[:, k] - footholds[k]) < 0.23
            if sample.sum() >= 4:
                footholds[k] += 0.45 * (np.median(z.floor[sample, k], axis=0) - footholds[k])
    if norm(far.mean(0) - near.mean(0)) < 0.16:
        near = far = (near + far) / 2
    anchors = [first, near, far, last]
    # Each step ends in a stable placement. Include movement while holding the load.
    segments = [
        (2, g - 2, z.root[:, :2]),
        (a + 2, b - 2, center + outward * offset),
        (r + 1, z.n - 2, z.root[:, :2]),
    ]
    steps = []
    for j, (l, h, signal) in enumerate(segments):
        start, finish = anchors[j : j + 2]
        shift = finish.mean(0) - start.mean(0)
        length = float(norm(shift))
        if length < 0.12:
            anchors[j + 1] = start.copy()
            continue
        if j != 1:
            s0, s1 = np.median(signal[l : l + 5], 0), np.median(signal[max(l, h - 5) : h], 0)
        else:
            s0, s1 = start.mean(0), finish.mean(0)
        t0, t1 = motion_window(signal, l, h, s0, s1)
        count = max(2, int(np.ceil(length / 0.43)) + 1 if length > 0.72 else 2)
        if np.max(norm(finish - start)) > 0.74:
            count = max(count, 3)
        count = max(count, int(np.ceil(2 * length / 0.75)))
        span = max(10 * count, t1 - t0)
        t0 = max(l, min(h - span, (t0 + t1 - span) // 2))
        t1 = min(h, t0 + span)
        if (t1 - t0) / count < 6:
            raise ValueError("Not enough frames to cover estimated walking distance")
        times = np.linspace(t0, t1, count + 1).round().astype(int)
        # The first foot to move wins. Prefer elevation if ground projections are unreliable.
        sub = slice(t0, min(t1, times[1] + 6))
        projected = (z.floor[sub] - start) @ unit(shift)
        evidence = np.mean(np.clip(projected, 0, 0.5) * z.visibility[sub, 27:29] ** 2, 0)
        evidence += 0.45 * np.mean((z.rel[sub, 27:29, 2] - z.rel[t0, 27:29, 2]).clip(0, 0.15), 0)
        lead = int(np.argmax(evidence))
        for i in range(count):
            k = (lead + i) % 2
            frac = min(1.0, (i + 1) / (count - 1))
            p = start[k] + frac * (finish[k] - start[k])
            steps.append(
                dict(
                    foot=k,
                    off=int(times[i]),
                    down=int(times[i + 1]),
                    xy=p.round(5).tolist(),
                    lift=round(float(np.clip(0.06 + 0.047 * length, 0.065, 0.14)), 4),
                )
            )
    return dict(
        events=[g, a, b, r],
        initial=first.round(5).tolist(),
        steps=steps,
        axis=side.round(6).tolist(),
        grip_y=0.42,
        grip_z=0.04,
        hand_gap=0.025,
        lean=1.0,
        swing_pd=0.38,
        hold_pd=0.13,
        arm_pd=0.36,
        finger_pd=0.42,
    )


def validate(plan, z):
    g, a, b, r = plan["events"]
    if not (3 <= g < a < b < r <= z.n - 3):
        raise ValueError("Invalid interaction interval")
    last = [-5, -5]
    prev = -1
    xy = np.array(plan["initial"])
    for s in plan["steps"]:
        k = s["foot"]
        l, h = s["off"], s["down"]
        if k not in (0, 1) or not (
            1 <= l < h < z.n and 5 <= h - l <= 55 and l >= prev and l - last[k] >= 4
        ):
            raise ValueError("Steps must be ordered with at least one supporting foot")
        travel = float(norm(xy[k] - s["xy"]))
        if travel > 0.985 or travel * 30 / (h - l) > 2.65:
            raise ValueError("Step outside the reachable envelope")
        xy[k] = s["xy"]
        if norm(xy[0] - xy[1]) > 1.15:
            raise ValueError("Excessive leg separation")
        last[k] = prev = h
    return plan


def refine(plan, patch, z):
    # Never allow a model to supply paths, commands, calibration, mass or raw trajectories.
    limits = {
        "grip_y": (-0.85, 0.85),
        "grip_z": (-0.75, 0.75),
        "hand_gap": (0.008, 0.055),
        "lean": (0.72, 1.20),
        "swing_pd": (0.05, 0.65),
        "hold_pd": (0.0, 0.30),
        "arm_pd": (0.05, 0.60),
        "finger_pd": (0.05, 0.85),
    }

    def number(v, l, h, integer=False):
        if type(v) not in (float, int) or not l <= v <= h or (integer and int(v) != v):
            raise ValueError("Agent value outside permitted range")
        return int(v) if integer else float(v)

    if not isinstance(patch, dict) or not patch.keys() <= set(limits) | {"grasp", "release", "steps"}:
        raise ValueError("Unknown adjustment field")
    x = deepcopy(plan)
    for key, (l, h) in limits.items():
        if key in patch:
            x[key] = number(patch[key], l, h)
    for key, i in [("grasp", 0), ("release", 3)]:
        if key in patch:
            x["events"][i] = number(patch[key], plan["events"][i] - 8, plan["events"][i] + 8, True)
    edits = patch.get("steps", [])
    if not isinstance(edits, list) or len(edits) > len(plan["steps"]):
        raise ValueError("Invalid step list")
    seen = set()
    for edit in edits:
        if (
            not isinstance(edit, dict)
            or "index" not in edit
            or not edit.keys() <= {"index", "off", "down", "lift", "dx", "dy"}
        ):
            raise ValueError("Bad step fields")
        idx = number(edit["index"], 0, len(x["steps"]) - 1, True)
        if idx in seen:
            raise ValueError("Repeated step index")
        seen.add(idx)
        s = x["steps"][idx]
        for key in ["off", "down"]:
            if key in edit:
                s[key] = number(edit[key], s[key] - 5, s[key] + 5, True)
        for i, key in enumerate(["dx", "dy"]):
            if key in edit:
                s["xy"][i] += number(edit[key], -0.055, 0.055)
        if "lift" in edit:
            s["lift"] = number(edit["lift"], 0.045, 0.17)
    return validate(x, z)
