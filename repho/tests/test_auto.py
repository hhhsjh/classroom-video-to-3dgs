"""Public synthetic tests, with no credentials, videos or human assets."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from repho.auto import agent
from repho.auto.__main__ import solve
from repho.auto.observations import Clip, load, transforms
from repho.auto.plan import propose, refine, validate
from repho.auto.rank import measures
from repho.auto.reference import foot_path

try:
    import torch
except ImportError:
    torch = None


def clip(n=156, distance=0.7):
    t = np.arange(n)
    lift = np.clip(np.minimum(t - 40, n - 40 - t) / 14, 0, 1) * 0.6
    obj = np.tile(np.eye(4), (n, 1, 1))
    obj[:, 2, 3] = lift + 0.18
    obj[:, 1, 3] = distance * np.clip((t - 55) / (n - 110), 0, 1)
    root = obj[:, :3, 3].copy()
    root[:, 1] += 0.603
    root[:, 2] = 0.87
    root[24:46, 2] = 0.46
    root[-45:-24, 2] = 0.46
    floor = root[:, None, :2] + np.array([[0.16, 0], [-0.16, 0]])
    return Clip(
        obj,
        np.array([0.5, 0.7, 0.36]),
        np.eye(3),
        np.tile(np.eye(4), (n, 1, 1)),
        t / 30,
        t / 30,
        np.zeros((n, 33, 2)),
        np.zeros((n, 33, 3)),
        np.ones((n, 33)),
        root,
        floor,
        lift,
    )


class AutoTests(unittest.TestCase):
    def test_dynamic_intervals_and_carry(self):
        for length, distance in [(156, 0), (190, 0.68), (203, 1.2)]:
            z = clip(length, distance)
            p = validate(propose(z), z)
            self.assertEqual(p["events"][1:3], [41, length - 40])
            self.assertEqual(bool(p["steps"]), distance > 0)
            self.assertTrue(all(41 <= s["off"] < s["down"] <= length - 40 for s in p["steps"]))
        z.height[70:90] = 0
        with self.assertRaisesRegex(ValueError, "single clear lift"):
            propose(z)

    def test_foot_phases(self):
        z = clip()
        p = propose(z)
        offset = np.zeros((9, 3))
        offset[[4, 8]] = [0.12, 0, -0.055]
        corners = np.zeros((4, 4, 3))
        corners[[0, 2], :, 2] = -0.05
        mode, _, feet, _ = foot_path(z.n, p, np.zeros(z.n), offset, corners)
        self.assertEqual(set(mode.ravel()), {0, 1, 2, 3})
        self.assertFalse(((mode == 2).sum(1) > 1).any())
        still = (mode[1:] != 2) & (mode[:-1] != 2)
        np.testing.assert_allclose(np.diff(feet, axis=0)[still], 0, atol=1e-7)

    def test_observation_contract(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            n = 101
            t = np.arange(n) / 25
            eye = np.tile(np.eye(4), (n, 1, 1))
            ref = eye.copy()
            ref[:, 2, 3] = 0.2
            np.savez(
                d / "agent_track.npz",
                ref=ref,
                dims=[0.5, 0.5, 0.4],
                K=np.eye(3),
                world_from_camera=eye,
                fps=25,
            )
            uv = np.zeros((n, 33, 2))
            uv[:, 0] = np.nan
            uv[3] = np.nan
            np.savez(
                d / "image_hands.npz",
                body_uv_px=uv,
                body_local_m=np.zeros((n, 33, 3)),
                body_visibility=np.ones((n, 33)),
            )
            self.assertEqual(load(d).n, 121)
            with self.assertRaises(ValueError):
                load(d, t[1:])
            with self.assertRaises(ValueError):
                load(d, t * 0)
            eye[4, 0, 1] = 0.4
            with self.assertRaises(ValueError):
                transforms(eye, t, t)

    def test_agent_bounds(self):
        z = clip()
        p = propose(z)
        for bad in [
            {"mass": 2},
            {"url": "https://invalid"},
            {"lean": True},
            {"grasp": -1},
            {"hold_pd": np.nan},
            {"steps": [{"index": 1, "off": p["steps"][1]["off"] - 1}]},
            {"steps": [{"index": 0, "dx": 1}]},
            {"steps": [{"index": 0}, {"index": 0}]},
        ]:
            with self.assertRaises(ValueError):
                refine(p, bad, z)
        q = refine(p, {"steps": [{"index": 0, "lift": 0.15}], "swing_pd": 0.45}, z)
        self.assertEqual(q["steps"][0]["lift"], 0.15)
        self.assertNotEqual(p["steps"][0]["lift"], 0.15)

    def test_api_transport(self):
        z = clip()
        body = agent.payload(agent.summary(z, propose(z), {}))
        resp = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"hold_pd":0.2}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        }
        with (
            patch.object(agent, "credential", return_value="fake-test-token"),
            patch.object(agent.request, "build_opener") as factory,
        ):
            send = factory.return_value.open
            send.return_value.__enter__.return_value.read.return_value = json.dumps(resp).encode()
            edits, usage = agent.ask(body, False)
            self.assertEqual(edits, {"hold_pd": 0.2})
            self.assertEqual(usage["total_tokens"], 28)
            req = send.call_args.args[0]
            self.assertEqual(req.full_url, "https://api.deepseek.com/chat/completions")
            self.assertIsInstance(factory.call_args.args[0], agent.NoRedirect)
            for forbidden in [
                b"fake-test-token",
                b"base64",
                b"image_url",
                b".mp4",
                b"world_from_camera",
                b"body_uv_px",
            ]:
                self.assertNotIn(forbidden, req.data)
            send.reset_mock()
            send.side_effect = TimeoutError()
            with self.assertRaises(ValueError):
                agent.ask(body, False)
            send.assert_called_once()

    def test_replay_and_fallback(self):
        z = clip()
        m = dict(
            stance_drift_m=0,
            knee_wrist_penetration_m=0,
            finger_penetration_m=0,
            ankle_max_m=0,
            min_floor_m=0,
            wrist_p95_m=0,
            carry_wrist_max_m=0,
            max_joint_step_rad=0.2,
            root_speed_m_s=1,
            cost=0.02,
        )
        with (
            TemporaryDirectory() as tmp,
            patch("repho.auto.__main__.make_reference", return_value=(np.zeros(1), {})),
            patch("repho.auto.__main__.audit", return_value=m),
            patch.object(agent, "ask") as ask,
        ):
            d = Path(tmp)
            ask.return_value = ({"arm_pd": 0.51}, {})
            self.assertEqual(solve(z, None, d, "deepseek")["agent"], "accepted")
            self.assertEqual(solve(z, None, d, replay=d / "agent.json")["agent"], "accepted")
            ask.assert_called_once()
            with self.assertRaises(ValueError):
                solve(clip(175), None, d, replay=d / "agent.json")
            ask.return_value = ({"path": "anything"}, {})
            self.assertEqual(solve(z, None, d, "deepseek")["agent"], "invalid")
            ask.side_effect = ValueError("timeout")
            self.assertEqual(solve(z, None, d, "deepseek")["agent"], "unavailable")

    def test_unedited_rollout_selection(self):
        z = clip()
        n = z.n
        y = np.zeros((n, 591))
        y[:, 318:321] = z.obj[:, :3, 3]
        y[:, 324] = 1
        ob = np.repeat(y[:, None, 318:325], 2, axis=1)
        ob[:, 1, 2] = 0.18
        q = np.zeros((n, 2, 52, 4))
        q[..., 3] = 1
        x = np.zeros_like(q[..., :3])
        x[64:, 1, [3, 4], 0] = 0.05
        plan = dict(
            dims=z.dims, corners=np.zeros((4, 4, 3)), mode=np.zeros((n, 2)), events=propose(z)["events"]
        )
        m = measures(dict(x=x, q=q, obj=ob, force=100 * np.ones_like(x)), y, plan)
        self.assertEqual(m["valid"].tolist(), [True, False])
        self.assertAlmostEqual(m["carry_slip"][1], 0.05)
        self.assertAlmostEqual(m["drift"][1], 0.05)

    @unittest.skipIf(torch is None, "requires torch")
    def test_variable_duration_reward_without_walking(self):
        from repho.runtime.contact_reward import ContactReward

        z = clip(155, 0.0)
        n = z.n
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            np.savez(
                base / "states.npz",
                mode=np.zeros((n, 2)),
                events=propose(z)["events"],
                obj=z.obj,
                raw=np.zeros((n, 52, 3)),
                corners=np.zeros((4, 4, 3)),
            )
            env = SimpleNamespace(
                device="cpu",
                num_envs=1,
                hoi_data=torch.zeros(1, n + 18, 1210),
                reverse_time=False,
                max_episode_length=[n + 18],
                _rigid_body_pos=torch.zeros(1, 52, 3),
                _rigid_body_rot=torch.zeros(1, 52, 4),
                _target_states=torch.zeros(1, 13),
                _contact_forces=torch.zeros(1, 52, 3),
                start_times=torch.zeros(1, dtype=torch.long),
                _sum_reward=torch.zeros(1),
                _curr_reward=torch.zeros(1, n + 18),
            )
            env._rigid_body_rot[:, :, 3] = 1
            env._target_states[:, 6] = 1
            loss = ContactReward(env, base, base / "states.npz", "auto")
            for t in range(32):
                env.progress_buf = torch.tensor([t + 50])
                env.rew_buf = torch.ones(1)
                loss.apply(env)
            self.assertEqual(loss.frames, n)
            self.assertTrue(torch.isfinite(env.rew_buf).all())


if __name__ == "__main__":
    unittest.main()
