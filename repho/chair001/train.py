"""Server-only PPO entry point for the phone_001 controlled comparison."""

import os
import sys
import runpy
from pathlib import Path
import json
import yaml
import isaacgym  # noqa: F401 - load before torch
from contact_reward import ContactReward

from controller import install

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
PRE = json.loads((INPUT / "layout.json").read_text())["preroll"]
assert ARM == "guided" and PRE == 18 and NUM > 0
SEQ = "phone_001_chair_measured"


install(InterMimic)
original_reward = InterMimic._compute_reward


def reward(env, actions):
    original_reward(env, actions)
    if not hasattr(env, "three_phase"):
        env.three_phase = ContactReward(env, BASE, INPUT / "states.npz", "001")
    env.three_phase.apply(env)


original_restore = InterMimicAgent.restore


def restore(agent, filename):
    result = original_restore(agent, filename)
    assert agent.epoch_num == 56056, agent.epoch_num
    agent.max_epochs = agent.epoch_num + NUM - 1
    agent.last_lr = 2.0e-6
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
        physicalBufferSize=1, episodeLength=340, rolloutLength=340, render_rgb=False, render_seg=False
    )
    cfg = yaml.safe_load(Path("intermimic/data/cfg/train/rlg/omomo.yaml").read_text())
    cfg["params"]["seed"] = SEED
    cfg["params"]["config"].update(
        learning_rate=2.0e-6,
        max_epochs=56056 + NUM - 1,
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
        str(PRE + 286),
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
        "--hoi_refs_path",
        str(INPUT / "ref_hoi.npz"),
        "--hoi_data_path",
        str(INPUT / "hoi_data.pt"),
    ]
    runpy.run_path("intermimic/run.py", run_name="__main__")


if __name__ == "__main__":
    run()
