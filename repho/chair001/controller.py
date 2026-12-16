"""Blend upper-body and swing-leg PD targets identically for training and replay."""

import json
import os
from pathlib import Path

import torch


def install(InterMimic):
    prev = InterMimic._action_to_pd_targets

    def controller(self, action):
        regular = prev(self, action)
        if not hasattr(self, "pre_gain"):
            p = Path(os.environ["INP"]) / "fit.json"
            cfg = json.loads(p.read_text())["settings"]
            mask = torch.zeros((51, 3), device=self.device)
            for ids, key in [
                ([9, 10, 11], "spine"),
                ([12, 13], "neck"),
                ([14, 15, 16, 17, 33, 34, 35, 36], "arms"),
            ]:
                for j in ids:
                    mask[j - 1] = cfg.get(key, 0.0)
            self.pre_gain = mask.flatten()
            self.gate_start, self.gate_end = cfg.get("gate", [38, 65])
            self.look = cfg.get("look", 2)
            self.limit = cfg.get("limit", 0.42)
            print("PD_BLEND", cfg, flush=True)
            cfg2 = json.loads(p.read_text()).get("correction", {})
            self.leg_gain = cfg2.get("controller", {}).get("swing_gain", 0.0)
            self.window = cfg2.get("controller", {}).get("window", [[29, 34, 46, 51], [46, 52, 65, 71]])
        t = self.progress_buf.long()
        u = ((t - 18 - self.gate_start).float() / (self.gate_end - self.gate_start)).clamp(0.0, 1.0)
        alpha = (1 - u * u * (3 - 2 * u))[:, None] * self.pre_gain
        target = self.hoi_data[0, (t + self.look).clamp(0, 321), 7:160]
        out = regular + alpha * (target - regular).clamp(-self.limit, self.limit)
        if self.leg_gain > 0:
            t0 = t - 18
            for k, (a, b, c, d) in enumerate(self.window):
                w = torch.minimum((t0 - a) / (b - a), (d - t0) / (d - c)).clamp(0.0, 1.0)
                w = (w * w * (3 - 2 * w))[:, None]
                region = slice(k * 12, k * 12 + 12)
                out[:, region] += (
                    self.leg_gain * w * (target[:, region] - regular[:, region]).clamp(-0.6, 0.6)
                )
        return out

    InterMimic._action_to_pd_targets = controller
