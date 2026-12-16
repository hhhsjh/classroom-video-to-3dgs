"""Server-only PPO entry point for the phone_002."""

import os
import sys
import runpy
from pathlib import Path
import numpy as np
import yaml
import isaacgym  # noqa: F401 - load before torch
import torch
from contact_reward import ContactReward
from search import parameters

sys.path.insert(0, str(Path("intermimic").resolve()))
sys.path.insert(1, str(Path.cwd()))
from env.tasks.intermimic import InterMimic
from learning.intermimic_agent import InterMimicAgent

BASE = Path(__file__).resolve().parent
OUT = Path(os.environ["TRIAL"])
ARM = os.environ["ARM"]
NUM = int(os.environ.get("UPDATES", "24"))
SEED = int(os.environ.get("RUN_SEED", "42"))
INPUT = Path(os.environ["INP"])
PRE = 18
SEQ = "phone_002_ottoman"
MODE = os.environ["MODE"]
SUFFIX = {"trainA": "", "trainB": "B", "final002": "C", "refine": "C", "releaseD": "D"}[MODE]
TEST = MODE in ("final002", "refine", "releaseD")
LR = float(os.getenv("LR", "1e-5"))


def install(InterMimic):
    prev = InterMimic._action_to_pd_targets

    def controller(self, action):
        regular = prev(self, action)
        t = self.progress_buf.long()
        target = self.hoi_data[0, (t + 2).clamp(0, 312), 7:160]
        if MODE == "trainA":
            if not hasattr(self, "pre_gain"):
                mask = torch.zeros((51, 3), device=self.device)
                mask[8:13] = 0.20
                mask[[13, 14, 15, 16, 32, 33, 34, 35]] = 0.42
                self.pre_gain = mask.flatten()
            u = ((t - 18 - 37).float() / 35).clamp(0.0, 1.0)
            alpha = (1 - u * u * (3 - 2 * u))[:, None] * self.pre_gain
            out = regular + alpha * (target - regular).clamp(-0.45, 0.45)
            for k, (a, b, c, d) in enumerate([[26, 31, 41, 46], [41, 46, 58, 63]]):
                w = torch.minimum((t - 18 - a) / (b - a), (d - t + 18) / (d - c)).clamp(0.0, 1.0)
                w = (w * w * (3 - 2 * w))[:, None]
                region = slice(k * 12, k * 12 + 12)
                out[:, region] += 0.21 * w * (target[:, region] - regular[:, region]).clamp(-0.6, 0.6)
            return out

        if not hasattr(self, "tune"):
            v = parameters(MODE, self.num_envs, int(os.getenv("SEARCH", "744")), BASE)
            np.save(OUT / "params.npy", v)
            self.tune = torch.as_tensor(v, device=self.device, dtype=torch.float)
        aa, ss, ll, bb, gg, ff = self.tune[:, :6].unbind(-1)
        u = ((t - 18 - 37).float() / 35).clamp(0.0, 1.0)
        alpha = (1 - u * u * (3 - 2 * u))[:, None]
        adjust = (target - regular).clamp(-0.55, 0.55)
        out = regular.clone()
        out[:, 24:39] += adjust[:, 24:39] * (alpha * ss[:, None])
        for h in [39, 96]:
            out[:, h : h + 12] += adjust[:, h : h + 12] * (
                alpha * aa[:, None] + (1 - alpha) * gg[:, None]
            )
            out[:, h + 12 : h + 57] += adjust[:, h + 12 : h + 57] * ff[:, None]
        for k, (a, b, c, d) in enumerate([[26, 31, 41, 46], [41, 46, 58, 63]]):
            w = torch.minimum((t - 18 - a) / (b - a), (d - t + 18) / (d - c)).clamp(0.0, 1.0)
            w = w * w * (3 - 2 * w)
            region = slice(k * 12, k * 12 + 12)
            out[:, region] += (ll * w + bb * (1 - w))[:, None] * adjust[:, region]
        if not TEST:
            return out
        post, back = self.tune[:, 6:].unbind(-1)
        t0 = t - 18
        for k, steps in enumerate(
            [[(224, 229, 239, 245), (264, 269, 279, 285)], [(241, 246, 259, 266)]]
        ):
            gate = torch.zeros_like(post)
            for a, b, c, d in steps:
                w = torch.minimum((t0 - a) / (b - a), (d - t0) / (d - c)).clamp(0.0, 1.0)
                gate += w * w * (3 - 2 * w)
            region = slice(k * 12, k * 12 + 12)
            blend = ((t0 - 212) / 12).clamp(0.0, 1.0)
            out[:, region] += ((back - bb + post * gate) * blend)[:, None] * adjust[:, region]
        return out

    InterMimic._action_to_pd_targets = controller


install(InterMimic)
original_reward = InterMimic._compute_reward


def reward(env, actions):
    original_reward(env, actions)
    if not hasattr(env, "three_phase"):
        env.three_phase = ContactReward(env, BASE, BASE / f"states{SUFFIX}.npz", "002")
    env.three_phase.apply(env)


original_restore = InterMimicAgent.restore


def restore(agent, filename):
    result = original_restore(agent, filename)
    assert agent.epoch_num == (53000 if MODE == "trainA" else 53024), agent.epoch_num
    agent.max_epochs = agent.epoch_num + NUM - 1
    agent.last_lr = LR
    for group in agent.optimizer.param_groups:
        group["lr"] = agent.last_lr
    print("START_AB", ARM, agent.epoch_num, NUM, agent.last_lr, flush=True)
    return result


def run():
    InterMimicAgent.restore = restore
    InterMimic._compute_reward = reward
    # Keep the same reference for both controls, bypass the official dual-run rendezvous.
    InterMimic.save_ref_reward = lambda env, epoch: None
    InterMimic.load_ref_reward = lambda env, epoch: None
    envfile = BASE / "phone_001_physx.yaml"
    env = yaml.safe_load(envfile.read_text())
    env["env"].update(
        thin_obj=True,
        physicalBufferSize=1,
        episodeLength=340,
        rolloutLength=340,
        render_rgb=False,
        render_seg=False,
    )
    cfg = yaml.safe_load(Path("intermimic/data/cfg/train/rlg/omomo.yaml").read_text())
    cfg["params"]["seed"] = SEED
    cfg["params"]["config"].update(
        learning_rate=LR,
        max_epochs=(53000 if MODE == "trainA" else 53024) + NUM - 1,
        save_frequency=8,
        val_freq=-1,
        mini_epochs=3,
        minibatch_size=8192,
        horizon_length=32,
        resume_from=os.environ["FROM_CKPT"],
    )
    (OUT / "env.yaml").write_text(yaml.safe_dump(env))
    (OUT / "train.yaml").write_text(yaml.safe_dump(cfg))
    sys.argv = [
        "intermimic/run.py",
        "--task",
        "InterMimic",
        "--cfg_env",
        str(OUT / "env.yaml"),
        "--cfg_train",
        str(OUT / "train.yaml"),
        "--headless",
        "--output_path",
        str(OUT),
        "--stateInit",
        "Random",
        "--init_range_left",
        "0",
        "--init_range_right",
        str(PRE + 277),
        "--no_reverse_time",
        "--device_id",
        "0",
        "--rl_device",
        "cuda:0",
        "--num_envs",
        "512",
        "--motion_file",
        str(INPUT / SEQ),
        "--sub_file_name",
        "intermimic_vistracker",
    ]
    if TEST:
        sys.argv[sys.argv.index("Random")] = "Start"
        sys.argv[sys.argv.index("512")] = os.getenv("POP", "128")
        sys.argv[sys.argv.index(str(PRE + 277))] = str(PRE + 295)
        sys.argv += ["--test", "--checkpoint", os.environ["FROM_CKPT"]]
        InterMimic._compute_reward = capture
        InterMimic._compute_reset = noreset
    runpy.run_path("intermimic/run.py", run_name="__main__")


rows = []


def noreset(env):
    env.reset_buf.zero_()
    env._terminate_buf.zero_()


def capture(env, actions):
    step = int(env.progress_buf[0].item())
    if step < 18:
        return
    if step != len(rows) + 18:
        raise RuntimeError((step, len(rows)))
    rows.append(
        [
            v.detach().clone()
            for v in (
                env._rigid_body_pos,
                env._rigid_body_rot,
                env._target_states,
                env._contact_forces,
                env._tar_contact_forces,
                env._dof_pos,
            )
        ]
    )
    if step == 18:
        print(
            "MASS",
            env.gym.get_actor_rigid_body_properties(env.envs[0], env._target_handles[0])[0].mass,
            flush=True,
        )
    if step == 312:
        states = {
            k: torch.stack(v).cpu().numpy()
            for k, v in zip(["x", "q", "obj", "force", "of", "dof"], zip(*rows))
        }
        z = np.load(BASE / f"target{SUFFIX}.npy")[18:]
        error = np.linalg.norm(states["x"][:, :, 0, :] - z[:, None, :3], axis=-1)
        foot = np.linalg.norm(
            states["x"][:, :, [3, 7]] - z[:, 162:318].reshape(-1, 1, 52, 3)[:, :, [3, 7]], axis=-1
        )
        obj = np.linalg.norm(states["obj"][:, :, :3] - z[:, None, 318:321], axis=-1)
        from scipy.spatial.transform import Rotation

        ob = states["obj"]
        cl = ob[:, :, 2] - np.abs(
            Rotation.from_quat(ob[:, :, 3:7].reshape(-1, 4))
            .as_matrix()[:, 2, :]
            .reshape(len(ob), -1, 3)
        ) @ (np.load(BASE / "agent_track.npz")["dims"] / 2)
        # Rank complete rollouts. A detached or re-lifted ottoman and a dragging support foot are both penalized.
        x = states["x"]
        q = states["q"]
        ids = [3, 4, 7, 8]
        geo = np.load(BASE / f"states{SUFFIX}.npz")["corners"].astype("f4")
        load = states["force"][:, :, ids, 2].reshape(len(x), -1, 2, 2).sum(3)
        pressed = np.minimum(load[:-1], load[1:]) > 50
        lowstep = []
        slips = []
        for j in range(0, x.shape[1], 64):
            r = (
                Rotation.from_quat(q[:, j : j + 64, ids].reshape(-1, 4))
                .as_matrix()
                .astype("f4")
                .reshape(len(x), -1, 4, 3, 3)
            )
            f = (x[:, j : j + 64, ids, None, :] + geo[None, None] @ r.swapaxes(-1, -2)).reshape(
                len(x), -1, 2, 8, 3
            )
            h = np.maximum(f[:-1, ..., 2], f[1:, ..., 2])
            low = h.min(3)
            mv = np.linalg.norm(np.diff(f[..., :2], axis=0), axis=-1)
            near = np.where(h <= low[:, :, :, None] + 0.008, mv, 1.0).min(3)
            lowstep.append(np.where(low < 0.015, near, 0.0))
            slips.append(np.where(pressed[:, j : j + 64] & (low < 0.015), near, 0.0))
        slips = np.concatenate(slips, axis=1)
        lowstep = np.concatenate(lowstep, axis=1)
        sk = slips.max((0, 2)) + np.maximum(slips - 0.012, 0).sum((0, 2)) * 0.30
        double = (cl[197:].max(0) - 0.009).clip(0)
        air = cl > 0.03
        count = np.sum(air[1:] & ~air[:-1], axis=0)
        delta = np.abs(
            air - (np.arange(295)[:, None] >= 112).astype(int) * (np.arange(295)[:, None] <= 186)
        ).sum(0)
        angle = np.linalg.norm(
            (
                Rotation.from_quat(ob[:, :, 3:7].reshape(-1, 4)).inv()
                * Rotation.from_quat(np.repeat(z[:, 321:325], ob.shape[1], axis=0))
            )
            .as_rotvec()
            .reshape(len(x), -1, 3),
            axis=2,
        )
        diff = np.linalg.norm(ob[-1, :, :2] - z[-1, 318:320], axis=1)
        score = (
            error.mean(0)
            + foot.mean((0, 2))
            + 0.42 * foot[216:].mean((0, 2))
            + 1.45 * obj.mean(0)
            + 0.78 * diff
            + 0.54 * abs(cl.max(0) - 0.80)
            + 0.8 * abs(cl[-1])
            + 0.002 * abs(cl.argmax(0) - 146)
            + 0.0024 * delta
            + 0.85 * sk
            + 0.24 * angle[110:190].mean(0)
            + 0.18 * angle[159:197].max(0)
            + 0.08 * angle[-1]
            + double * 3
            + 0.22 * abs(count - 1)
        )
        score += (
            0.75 * slips[:88].max((0, 2))
            + 0.8 * slips[88:216].max((0, 2))
            + 0.42 * slips[216:].max((0, 2))
            + 0.65 * lowstep.max((0, 2))
            + 0.2 * np.maximum(lowstep - 0.022, 0).sum((0, 2))
            + 0.2 * abs(cl.max(0) - 0.8)
            + 0.18 * diff
        )
        extra = {}
        if MODE in ("refine", "releaseD"):
            planted = x[88:217, :, [3, 7], :2]
            drift = np.linalg.norm(planted - planted[:10].mean(0, keepdims=True), axis=-1)
            score += (
                1.30 * drift.max((0, 2))
                + 0.5 * drift.mean((0, 2))
                + 0.85 * foot[216:].mean((0, 2))
                + 0.5 * diff
                + 0.25 * angle[165:191].mean(0)
                + 0.002 * delta
            )
            extra["drift"] = drift
        if MODE == "releaseD":
            score += (
                0.73 * angle[198:235].max(0)
                + 0.45 * obj[198:235].max(0)
                + 0.75 * slips[216:].max((0, 2))
            )
        np.savez_compressed(
            OUT / "quality.npz",
            lowstep=lowstep,
            slips=slips,
            angle=angle,
            delta=delta,
            diff=diff,
            count=count,
            **extra,
        )
        np.save(OUT / "clearance.npy", cl)
        np.savez(
            OUT / "metrics.npz",
            err=error,
            foot=foot,
            obj=obj,
            score=score,
            height=states["obj"][:, :, 2],
            root=states["x"][:, :, 0, :],
        )
        for j, index in enumerate(np.argsort(score)[:10]):
            np.savez_compressed(
                OUT / ("roll.npz" if j == 0 else "alt%d.npz" % j),
                index=index,
                **{k: v[:, index] for k, v in states.items()},
            )
        print(
            "COMPLETE",
            np.argsort(score)[:5],
            score.min(),
            np.percentile(error[100], [0, 50, 90]),
            states["obj"][:, :, 2].max(),
            flush=True,
        )
        raise SystemExit(0)


if __name__ == "__main__":
    run()
