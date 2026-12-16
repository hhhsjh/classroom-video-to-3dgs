"""Run from the repository root. No personal video, trained model or Gym installation required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from zipfile import ZipFile

import numpy as np
from repho.stage import stage
from repho.ottoman002.search import parameters

try:
    import torch
except ImportError:
    torch = None


class WorkflowTests(unittest.TestCase):
    def test_archive_allowlist(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            work = root / "002"
            with ZipFile(root / "data.zip", "w") as z:
                for name in (
                    "../leak",
                    "train.py",
                    "simulation_roll.npz",
                    "policy_53048.pth",
                    "002.mp4",
                    "release/log",
                ):
                    z.writestr(name, "archived")
            stage("002", work, root / "data.zip")
            self.assertTrue((work / "simulation_roll.npz").exists())
            self.assertIn("ContactReward", (work / "train.py").read_text())
            self.assertTrue((work / "contact_reward.py").exists())
            for name in ("../leak", "policy_53048.pth", "002.mp4", "release/log"):
                self.assertFalse((work / name).exists())
            with self.assertRaises(FileExistsError):
                stage("002", work)

    def test_control_search(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            first = parameters("final002", 1280, 558, root)
            np.savez(root / "rank.npz", params=first)
            second = parameters("refine", 1152, 340, root)
            np.savez(root / "rank_refined.npz", params=second)
            last = parameters("releaseD", 1280, 773, root)
            self.assertEqual(last.shape, (1280, 8))
            np.testing.assert_allclose(
                last[453],
                [
                    0.37739828,
                    0.01647774,
                    0.00592739,
                    0.20044868,
                    0.36015643,
                    0.66716929,
                    0.46219179,
                    -0.04775039,
                ],
                atol=1e-7,
            )
            np.testing.assert_array_equal(last[1], np.zeros(8))

    @unittest.skipIf(torch is None, "PyTorch required for the reward test")
    def test_anchor_reset_and_foot_phases(self):
        from repho.runtime.contact_reward import ContactReward

        with TemporaryDirectory() as root:
            root = Path(root)
            phases = np.zeros((295, 2), dtype=np.int64)
            phases[2:5, 0] = [1, 2, 3]
            np.savez(
                root / "states.npz",
                mode=phases,
                corners=np.zeros((4, 4, 3)),
                raw=np.zeros((295, 52, 3)),
                obj=np.tile(np.eye(4), (295, 1, 1)),
            )
            env = SimpleNamespace(
                num_envs=1,
                device="cpu",
                hoi_data=torch.zeros(1, 313, 1210),
                max_episode_length=[313],
                reverse_time=False,
                _rigid_body_pos=torch.zeros(1, 52, 3),
                _rigid_body_rot=torch.zeros(1, 52, 4),
                _target_states=torch.zeros(1, 13),
                _contact_forces=torch.zeros(1, 52, 3),
                start_times=torch.zeros(1, dtype=torch.long),
                _sum_reward=torch.zeros(1),
                _curr_reward=torch.zeros(1, 340),
            )
            env._rigid_body_rot[:, :, 3] = 1
            env._target_states[:, 6] = 1
            env._contact_forces[:, :, 2] = 50
            loss = ContactReward(env, root, root / "states.npz", "002")

            def step(t):
                env.progress_buf = torch.tensor([18 + t])
                env.rew_buf = torch.ones(1)
                loss.apply(env)
                return env.rew_buf.item()

            self.assertEqual(step(-1), 1.0)
            self.assertFalse(loss.armed.any())
            base = step(0)
            self.assertTrue(loss.armed.all())
            env._rigid_body_pos[0, 3:5, 0] = 0.04
            self.assertLess(step(1), base)
            self.assertEqual(loss.anchor_xy[0, 0, 0, 0].item(), 0)
            for t in [2, 3]:
                step(t)
                self.assertEqual(loss.armed.tolist(), [[False, True]])
            step(4)
            self.assertTrue(loss.armed.all())
            self.assertAlmostEqual(loss.anchor_xy[0, 0, 0, 0].item(), 0.04)
            env._contact_forces.zero_()
            env.start_times = torch.tensor([18])
            step(0)
            self.assertFalse(loss.armed.any())
            self.assertEqual(loss.walk_stats[13].item(), 0)
            self.assertTrue((loss.walk_stats[4:8] > 0).all())


if __name__ == "__main__":
    unittest.main()
