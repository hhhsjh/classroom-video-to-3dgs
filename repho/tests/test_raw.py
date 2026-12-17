"""Synthetic motion and transport invariants. No network, GPUs or project data."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as R
from repho.auto.metric import SIGNS, fit_boxes, plane, stabilize, NORMALS
from repho.auto.raw import Server, sha256
from repho.auto.review import trajectories


class RawVideoTests(unittest.TestCase):
    def test_support_plane(self):
        rng = np.random.default_rng(121)
        points = np.c_[rng.normal(size=500), 1.48 + rng.normal(0, 0.007, 500), rng.uniform(1, 5, 500)]
        cam, n = plane(np.vstack((points, rng.normal(size=(300, 3)))), np.array([0, -1, 0]))
        self.assertGreater(n, 450)
        self.assertAlmostEqual(cam[2, 3], 1.48, delta=0.02)
        self.assertAlmostEqual(np.linalg.det(cam[:3, :3]), 1.0, places=6)

    def test_fit_cuboid(self):
        rng = np.random.default_rng(5)
        size = np.array([0.51, 0.62, 0.38])
        center = np.array([0.0, 2.0, 0.19])
        rot = R.from_rotvec([0, 0, 0.21]).as_matrix()
        vertices = (SIGNS * size / 2) @ rot.T + center
        p = rng.uniform(-0.5, 0.5, (2000, 3))
        p[:1000, 2] = 0.5
        p[1000:, 1] = -0.5
        samples = (p * size) @ rot.T + center
        k = np.array([[600.0, 0.0, 250.0], [0.0, 600.0, 300.0], [0, 0, 1.0]])
        cam = np.eye(4)
        cam[:3, :3] = R.from_rotvec([-2.03, 0, 0]).as_matrix()
        cam[:3, 3] = [0, 0, 1.18]
        proj = (vertices - cam[:3, 3]) @ cam[:3, :3] @ k.T
        uv = proj[:, :2] / proj[:, 2:]
        hull = cv2.convexHull(uv.astype("f4"))[:, 0]
        obs = (samples, (hull @ NORMALS).max(0), hull)
        recovered, _, scores = fit_boxes(np.arange(8), [obs] * 8, np.tile(cam, (8, 1, 1)), k)
        np.testing.assert_allclose(recovered, size, atol=0.022)
        self.assertGreater(scores["median_hull_iou"], 0.97)

    def test_floor_and_no_motion(self):
        n = 240
        t = np.arange(n) / 30
        raw = np.zeros((n, 6))
        raw[:, 2] = 0.2
        with self.assertRaisesRegex(ValueError, "single lift"):
            stabilize(raw, np.array([0.4, 0.6, 0.4]), t)
        raw[:, 2] += 0.55 * np.clip(np.minimum(t - 2, 6 - t), 0, 1)
        raw[:, 1] = np.clip(t - 3, 0, 1)
        obj, (a, b) = stabilize(raw, np.array([0.4, 0.6, 0.4]), t)
        self.assertTrue(60 < a < 72 and 170 < b < 180)
        np.testing.assert_allclose(obj[[0, -1], 2, 3], 0.2)
        self.assertAlmostEqual(obj[-1, 1, 3] - obj[0, 1, 3], 1.0)

    def test_trajectory_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            d = path / "observations"
            d.mkdir()
            frames = np.tile(np.eye(4), (12, 1, 1))
            frames[:, :3, :3] = R.from_rotvec(
                np.c_[np.zeros((12, 2)), np.arange(12) * 0.45]
            ).as_matrix()
            np.savez(
                d / "agent_track.npz",
                timestamps=np.arange(12) / 24,
                ref=frames,
                world_from_camera=frames,
            )
            trajectories(path)
            x = np.loadtxt(path / "trajectories.csv", skiprows=1, delimiter=",")
            self.assertEqual(x.shape, (12, 16))
            self.assertTrue(((x[:-1, 5:9] * x[1:, 5:9]).sum(1) > 0).all())
            self.assertEqual(len(sha256(path / "trajectories.csv")), 64)

    def test_transport_isolation(self):
        cfg = {
            "host": "user@host",
            "control_path": "/tmp/training.sock",
            "agent": "deepseek",
            "use_dsh_key": True,
        }
        for name in ("../bad", "/tmp/../bad", "/tmp/x;exit"):
            with self.assertRaises(ValueError):
                Server(cfg, name)
        remote = Server(cfg, "/tmp/a")
        with patch("subprocess.run") as sub:
            sub.return_value.stdout = b"ok"
            remote.launch("perception", "echo hello")
            cmd = sub.call_args.args[0]
            self.assertIn("BatchMode=yes", cmd)
            self.assertIn("ControlPath=/tmp/training.sock", cmd)
            self.assertNotIn("deepseek", sub.call_args.kwargs["input"].decode().lower())
            self.assertNotIn("shell", sub.call_args.kwargs)

    def test_phase_search_and_whole_rollout_selection(self):
        from repho.auto.explore import population
        from repho.auto.recover import select

        plan = dict(events=[38, 60, 121, 140], swing_pd=0.3, hold_pd=0.1, arm_pd=0.35, finger_pd=0.4)
        gains = population(plan, 48, 19)
        self.assertEqual(gains.shape, (48, 7, 5))
        np.testing.assert_allclose(gains[0, 0], [0.3, 0.1, 0.35, 0.4, 0.2])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, score, ok in [
                ("initial", 0.2, False),
                ("broad", 0.8, True),
                ("refine1", 0.93, True),
            ]:
                path = root / name
                path.mkdir()
                np.save(path / "params.npy", gains)
                np.savez(
                    path / "metrics.npz",
                    score=np.full(48, score),
                    valid=np.full(48, ok),
                    root=np.zeros((160, 48)),
                    obj=np.zeros((160, 48)),
                    angle=np.zeros((160, 48)),
                    drift=np.zeros(48),
                )
                (path / "result.json").write_text(json.dumps(dict(passed=ok, trials=48)))
                (path / "source").write_text(name)
            next_round = population(plan, 32, 20, root / "broad")
            self.assertEqual(next_round.shape, (32, 7, 5))
            self.assertTrue(np.all((next_round >= 0) & (next_round <= 0.86)))
            self.assertTrue(select(root, ["initial", "broad", "refine1"]))
            self.assertEqual((root / "search/source").read_text(), "broad")
            self.assertEqual(
                json.loads((root / "search_history.json").read_text())["total_trials"], 144
            )
