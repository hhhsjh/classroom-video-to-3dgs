"""Try full-episode controllers when the narrow search fails. Never splice states."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np


def select(root, candidates):
    def key(tag):
        with np.load(root / tag / "metrics.npz") as m:
            good = m["valid"]
            return (not good.any(), float(m["score"][good].min() if good.any() else m["score"].min()))

    winner = min(candidates, key=key)
    records = {tag: json.loads((root / tag / "result.json").read_text()) for tag in candidates}
    (root / "search_history.json").write_text(
        json.dumps(
            dict(
                selected=winner, total_trials=sum(r["trials"] for r in records.values()), rounds=records
            ),
            indent=2,
        )
    )
    shutil.copytree(root / winner, root / "search")
    return records[winner]["passed"]


def run(root):
    trials = []
    os.chdir(os.environ["REPHO_CODE"])
    polish = False
    for r in range(1 + int(os.getenv("RECOVERY_ROUNDS", "5"))):
        tag = "initial" if r == 0 else ("broad" if r == 1 else f"refine{r - 1}")
        dst = root / tag
        env = dict(os.environ, TRIAL=str(dst), MODE="search")
        env.pop("PARENT", None)
        env.pop("EXPLORE", None)
        if r:
            env.update(
                EXPLORE="1",
                RUN_SEED=str(176 + r),
                POP=str(min(int(os.getenv("RECOVERY_POP", "1024")), 640 + 128 * r)),
            )
            if r > 1:
                env["PARENT"] = str(root / trials[-1])
        dst.mkdir()
        with (dst / "log").open("w") as log:
            code = subprocess.call(
                [sys.executable, str(root / "train.py")], env=env, stdout=log, stderr=subprocess.STDOUT
            )
        if code not in (0, 3) or not (dst / "result.json").exists():
            raise RuntimeError(f"Rollout error. Inspect {dst}/log")
        trials.append(tag)
        print(tag, (dst / "result.json").read_text(), flush=True)
        if polish:
            break
        if code == 0:
            # Spend at most one more round on reducing slip; keep the best valid whole trajectory.
            if json.loads((dst / "result.json").read_text())["max_loaded_slip_m"] <= 0.04:
                break
            polish = True
    return select(root, trials)


if __name__ == "__main__":
    raise SystemExit(0 if run(Path(__file__).resolve().parent) else 3)
