"""Server-only PPO entry point for a staged carry."""

import os
import sys
import runpy
from pathlib import Path
import numpy as np
import yaml
import isaacgym  # noqa: F401 - load before torch
import torch
from contact_reward import ContactReward
from rank import write_results
import json
from explore import boundaries, population

sys.path.insert(0, str(Path("intermimic").resolve()))
sys.path.insert(1, str(Path.cwd()))
from env.tasks.intermimic import InterMimic
from learning.intermimic_agent import InterMimicAgent

BASE = Path(__file__).resolve().parent
OUT = Path(os.environ["TRIAL"])
NUM = 24
SEED = int(os.getenv("RUN_SEED", "42"))
PRE = 18
MODE = os.environ["MODE"]
TEST = MODE == "search"
LR = float(os.getenv("LR", "1e-5"))
PLAN = json.loads((BASE / "plan.json").read_text())
with np.load(BASE / "states.npz") as st:
    PHASE = st["mode"]
    GRIP = st["grip"]
N = len(PHASE)
LAST = PRE + N - 1
DURATION = max(340, PRE + N + 24)


def install(cls):
    previous = cls._action_to_pd_targets

    def controller(self, action):
        regular = previous(self, action)
        if not hasattr(self, "carry_gains"):
            gains = np.tile(
                [PLAN[key] for key in ("swing_pd", "hold_pd", "arm_pd", "finger_pd")],
                (self.num_envs, 1),
            )
            if TEST:
                # Always include the exact agent setting at index zero.
                rng = np.random.default_rng(SEED)
                gains[1:] += rng.normal(0, [0.08, 0.045, 0.06, 0.08], gains[1:].shape)
                gains = np.clip(gains, [0.05, 0, 0.05, 0.05], [0.65, 0.30, 0.60, 0.85])
            if TEST and os.environ.get("EXPLORE"):
                prev = os.getenv("PARENT")
                gains = population(PLAN, self.num_envs, SEED, Path(prev) if prev else None)
                cut = np.array(boundaries(PLAN))
                self.sections = torch.as_tensor(
                    np.searchsorted(cut, np.arange(N), side="right"), device=self.device
                )
                self.row = torch.arange(self.num_envs, device=self.device)
            np.save(OUT / "params.npy", gains)

            def tensor(value):
                return torch.as_tensor(value, dtype=torch.float, device=self.device)

            self.carry_gains = tensor(gains)
            self.walk_weight = tensor(np.array([0.0, 0.45, 1.0, 0.35])[PHASE])
            self.grip_weight = tensor(GRIP)
        t = self.progress_buf.long()
        idx = (t - PRE).clamp(0, N - 1)
        target = self.hoi_data[0, (t + 2).clamp(0, LAST), 7:160]
        diff = (target - regular).clamp(-0.55, 0.55)
        out = regular.clone()
        grip = self.grip_weight[idx]
        if self.carry_gains.ndim == 3:
            swing, hold, arm, finger, spine = self.carry_gains[self.row, self.sections[idx]].unbind(-1)
        else:
            swing, hold, arm, finger = self.carry_gains.unbind(-1)
            spine = 0.16 + 0.09 * grip
        w = self.walk_weight[idx]
        for k in range(2):
            region = slice(k * 12, (k + 1) * 12)
            out[:, region] += diff[:, region] * torch.lerp(hold, swing, w[:, k])[:, None]
        out[:, 24:39] += diff[:, 24:39] * spine[:, None]
        for h in (39, 96):
            out[:, h : h + 12] += diff[:, h : h + 12] * (arm * (0.85 + 0.15 * grip))[:, None]
            out[:, h + 12 : h + 57] += diff[:, h + 12 : h + 57] * (finger * (0.5 + 0.5 * grip))[:, None]
        return out

    cls._action_to_pd_targets = controller


install(InterMimic)
original_reward = InterMimic._compute_reward


def reward(env, actions):
    original_reward(env, actions)
    if not hasattr(env, "three_phase"):
        env.three_phase = ContactReward(env, BASE, BASE / "states.npz", "auto")
    env.three_phase.apply(env)


original_restore = InterMimicAgent.restore


def restore(agent, filename):
    result = original_restore(agent, filename)
    assert agent.epoch_num == (53000 if MODE == "trainA" else 53024), agent.epoch_num
    agent.max_epochs = agent.epoch_num + NUM - 1
    agent.last_lr = LR
    for group in agent.optimizer.param_groups:
        group["lr"] = agent.last_lr
    print("START_AUTO", MODE, agent.epoch_num, NUM, agent.last_lr, flush=True)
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
        episodeLength=DURATION,
        rolloutLength=DURATION,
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
        str(PRE + N if TEST else N),
        "--no_reverse_time",
        "--device_id",
        "0",
        "--rl_device",
        "cuda:0",
        "--num_envs",
        os.getenv("POP", "128") if TEST else "512",
        "--motion_file",
        str(BASE / "input" / "phone_auto_object"),
        "--sub_file_name",
        "intermimic_vistracker",
    ]
    if TEST:
        sys.argv[sys.argv.index("Random")] = "Start"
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
    if step < PRE:
        return
    if step != len(rows) + PRE:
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
    if step == PRE:
        print(
            "MASS",
            env.gym.get_actor_rigid_body_properties(env.envs[0], env._target_handles[0])[0].mass,
            flush=True,
        )
    if step == LAST:
        states = {
            k: torch.stack(v).cpu().numpy()
            for k, v in zip(["x", "q", "obj", "force", "of", "dof"], zip(*rows))
        }
        raise SystemExit(0 if write_results(BASE, OUT, states) else 3)


if __name__ == "__main__":
    run()
