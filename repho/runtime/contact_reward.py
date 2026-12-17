"""PPO reward multiplier shared by the chair and ottoman experiments."""

import numpy as np
import torch
import torch.nn.functional as F

PRE = 18


def mat(q):
    x, y, z, w = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


class ContactReward:
    """Track three video intervals and four independent contact states per foot."""

    def __init__(self, env, base, states, sequence):
        dev = env.device
        self.steps = 0
        self.dynamic = sequence == "auto"
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        self.links = torch.tensor(
            [0, 1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12, 14, 33, 13, 15, 34, 16, 35, 17, 36], device=dev
        )
        self.upper = torch.tensor([9, 12, 15, 16, 17, 18, 19, 20, 21], device=dev)
        self.start_stats = torch.zeros(5, device=dev)
        with np.load(states) as z:
            if self.dynamic:
                self.frames = len(z["mode"])
                self.start, lift, land, self.end = map(int, z["events"])
                if not 0 < self.start < lift < land < self.end < self.frames:
                    raise ValueError("Invalid contact schedule")
            else:
                self.frames, self.start, self.end = {"001": (304, 78, 266), "002": (295, 88, 216)}[sequence]
            self.phase4 = torch.as_tensor(z["mode"], device=dev, dtype=torch.long)
            assert self.phase4.shape == (self.frames, 2) and torch.all(
                (self.phase4 >= 0) & (self.phase4 <= 3)
            )
            if self.dynamic or sequence == "002":
                self.corners = tensor(z["corners"])
                self.full = tensor(z["raw"])[:, self.links]
                self.hip = self.full[:, [1, 2], :2].mean(1)
                self.chair = tensor(z["obj"][:, :2, 3])
                self.ankle = self.full[:, [7, 8], :2]
                self.mount = tensor(np.zeros(3))
                self.phase = tensor(np.digitize(np.arange(self.frames), [self.start, self.end])).long()
        if sequence == "001":
            # In the selected guided runs the SONIC feature weight was zero.
            with np.load(base / "geometry.npz") as geom:
                self.corners = tensor(geom["corners"][:, ::2])
            with np.load(base / "room_observations.npz") as v:
                assert np.array_equal(v["simstep_forward"], np.arange(self.frames) + PRE)
                mesh = v["chair_actor_to_gym"] @ v["actor_from_chair_mesh"]
                assert np.allclose(v["room_from_gym"] @ mesh, v["chair_mesh_to_room"])
                assert np.allclose(v["hip_mid_gym_m"], v["smplh22_gym_m"][:, [1, 2]].mean(1))
                assert np.allclose(v["ankle_lr_gym_m"], v["smplh22_gym_m"][:, [7, 8]])
                self.full = tensor(v["smplh22_gym_m"])
                self.hip = tensor(v["hip_mid_gym_m"][:, :2])
                self.chair = tensor(mesh[:, :2, 3])
                self.ankle = tensor(v["ankle_lr_gym_m"][:, :, :2])
                self.mount = tensor(v["actor_from_chair_mesh"][:3, 3])
                self.phase = tensor(v["phase"]).long()
        self.feet = torch.tensor([3, 4, 7, 8], device=dev)
        n = env.num_envs
        self.last_pos = torch.zeros((n, 2, 8, 3), device=dev)
        self.last_load = torch.zeros((n, 2), device=dev)
        self.last_t = torch.full((n,), -200, dtype=torch.long, device=dev)
        self.indices = torch.arange(n, device=dev)
        self.scene_stats = torch.zeros(9, device=dev)
        self.walk_stats = torch.zeros(15, device=dev)
        self.anchor_xy = torch.zeros(n, 2, 8, 2, device=dev)
        self.armed = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.previous_phase = torch.full((n, 2), -1, dtype=torch.long, device=dev)
        self.last_clearance = torch.zeros(n, 2, device=dev)
        self.cycle = torch.arange(4, device=dev)
        print("CONTACT4_CONFIG", torch.bincount(self.phase4.flatten()).cpu().tolist(), flush=True)
        self.last_ank = torch.zeros(n, 2, 3, device=dev)
        self.trajectory = env.hoi_data[0, :, 313:469].reshape(-1, 52, 3)[:, [3, 7]]
        assert int(env.max_episode_length[0]) == PRE + self.frames and not env.reverse_time

    @torch.no_grad()
    def apply(self, env):
        self.steps += 1
        pos, q = env._rigid_body_pos, env._rigid_body_rot
        t = env.progress_buf.long() - PRE
        age = env.progress_buf - env.start_times
        same = (age > 1) & (t == self.last_t + 1)
        self.last_t = t.clone()
        feet = pos[:, self.feet, None, :] + self.corners[None] @ mat(q[:, self.feet]).transpose(-1, -2)
        feet = feet.reshape(len(t), 2, 8, 3)
        load = env._contact_forces[:, self.feet, 2].reshape(-1, 2, 2).sum(-1)
        height = torch.maximum(feet[..., 2], self.last_pos[..., 2])
        low = height.amin(-1)
        eligible = (low < 0.015) & (torch.minimum(self.last_load, load) > 50) & same[:, None]
        motion = (feet[..., :2] - self.last_pos[..., :2]).norm(dim=-1)
        near = motion.masked_fill(height > low[..., None] + 0.008, 1.0).amin(-1)
        slip = (((near - 0.0015).clamp_min(0.0) / 0.018).clamp_max(2.0) * eligible).sum(-1)
        prevload = self.last_load
        self.last_pos = feet
        self.last_load = load
        clipped = t.clamp(0, self.frames - 1)
        valid = (t >= 0) & (t < self.frames)
        obj = env._target_states
        center = obj[:, :3] + (mat(obj[:, 3:7]) @ self.mount)
        dh = pos[:, [1, 5], :2].mean(1) - self.hip[clipped]
        dc = center[:, :2] - self.chair[clipped]
        # During planted stance use the same corrected ankle reference as the rest of the policy.
        states = self.phase4[clipped]
        stance, unload, flight, land = [states == i for i in range(4)]
        target_xy = torch.lerp(
            self.ankle[clipped],
            self.trajectory[clipped + PRE, :, :2],
            torch.where(stance, 0.88, 0.60).unsqueeze(-1),
        )
        da = pos[:, [3, 7], :2] - target_xy
        errors = torch.stack(
            (dh.norm(dim=-1), da.norm(dim=-1).mean(1), dc.norm(dim=-1), (dh - dc).norm(dim=-1)), 1
        )
        # XY pseudo-Huber errors in metres with a smooth tail. No pushing the subject through the floor.
        e = torch.sqrt(errors.square() + 0.03**2) - 0.03
        cost = (0.42 * e[:, 0] + 0.22 * e[:, 1] + 0.16 * e[:, 2] + 0.20 * e[:, 3]) / 0.20
        strength = 0.62
        penalty = strength * cost.clamp(max=2.5) * valid
        # In the approach only add pelvis-relative pose, shoulder line and step-phase terms.
        observed = self.full[clipped]
        real = pos[:, self.links]
        residual = real - observed
        rel = (residual[:, self.upper] - residual[:, :1]).norm(dim=-1).mean(-1)
        span = F.normalize(real[:, 16] - real[:, 17], dim=-1)
        want = F.normalize(observed[:, 16] - observed[:, 17], dim=-1)
        heading = (span - want).norm(dim=-1)
        approach = (t >= 0) & (t < self.start)
        extra = (0.44 * (rel / 0.14).clamp(max=2.0) + 0.23 * heading) * approach
        penalty = penalty + extra
        ii = clipped + PRE
        ref_ank = self.trajectory[ii]
        delta = ref_ank - self.trajectory[ii - 1]
        ankle = pos[:, [3, 7]]
        step = ankle - self.last_ank
        self.last_ank = ankle.clone()
        continuity = same[:, None] & valid[:, None]
        clear = feet[..., 2].amin(-1)
        # Reference phases govern transitions. Measured force/height cannot turn off the loss.
        strength_z = (torch.minimum(load, prevload).clamp_min(0.0) / 85.0).clamp_max(1.0)
        closeness = torch.sigmoid((0.016 - low) / 0.0038)
        proximity = closeness * (0.72 + 0.28 * strength_z)
        # An eligible point may roll about the toe or heel. Use the lowest shared patch.
        patch = height <= low[..., None] + 0.0045
        avg = (motion * patch).sum(-1) / patch.sum(-1).clamp_min(1)
        horizontal = 0.80 * near + 0.20 * avg

        def robust(v):
            return (torch.sqrt(1.0 + v.square()) - 1.0).clamp_max(5.0)

        near_term = robust((horizontal - 0.0008).clamp_min(0.0) / 0.011) * proximity * continuity
        # Capture the settled horizontal patch once. Never re-anchor just because the foot unloaded.
        active = stance | land
        carried = (
            self.armed & continuity & active & ((self.previous_phase == 0) | (self.previous_phase == 3))
        )
        capture = active & ~carried & valid[:, None] & (clear < 0.012) & (load > 25)
        self.anchor_xy = torch.where(capture[..., None, None], feet[..., :2], self.anchor_xy)
        self.armed = carried | capture
        drift = (feet[..., :2] - self.anchor_xy).norm(dim=-1)
        station = robust((0.65 * drift.amin(-1) + 0.35 * drift.mean(-1)) / 0.042) * self.armed
        self.previous_phase = states
        pose = robust((ankle - ref_ank).norm(dim=-1) / 0.105)
        velocity = robust((step - delta).norm(dim=-1) / 0.036) * continuity
        pressing = (load / 80.0).clamp(0.0, 1.0)
        lost = (1.0 - pressing) + ((clear - 0.004).clamp_min(0.0) / 0.028).clamp_max(1.0)
        # Depart with a toe pivot. Landing rewards low horizontal speed even before full contact.
        lift = (((self.last_clearance - clear) - 0.002).clamp_min(0.0) / 0.015).clamp_max(
            1.0
        ) * continuity
        self.last_clearance = clear
        floor = ((0.022 - clear) / 0.022).clamp(0.0, 1.0)
        late = ((clear - 0.013) / 0.03).clamp(0.0, 1.0)
        hold = 0.14 * pose + 0.15 * lost + 0.30 * station + 0.38 * near_term
        leave = 0.16 * pose + 0.16 * velocity + 0.46 * near_term + 0.12 * lift
        swing = 0.20 * pose + 0.13 * velocity + 0.27 * floor + 0.18 * pressing + 0.30 * near_term
        touch = 0.18 * pose + 0.42 * near_term + 0.16 * late + 0.13 * station + 0.13 * velocity
        by_foot = (stance * hold + unload * leave + flight * swing + land * touch) * valid[:, None]
        gait = by_foot.sum(-1)
        penalty = penalty + gait
        label = (states[..., None] == self.cycle) & valid[:, None, None]
        self.walk_stats[:4] += (by_foot[..., None] * label).sum((0, 1))
        self.walk_stats[4:8] += label.sum((0, 1))
        self.walk_stats[8:] += torch.stack(
            [
                (gait * ~valid).abs().sum(),
                (gait * ((t >= self.start) & (t < self.end))).sum(),
                (gait * (t >= self.end)).sum(),
                (near_term * valid[:, None]).sum(),
                station.sum(),
                (self.armed & ~same[:, None] & ~capture).sum().float(),
                capture.sum().float(),
            ]
        )
        if self.steps % 32 == 0:
            st = self.walk_stats
            assert (
                torch.isfinite(st).all()
                and st[8] == 0
                and st[13] == 0
                and (self.dynamic or (st[9] > 0 and st[:4].min() > 0))
            )
            print("CONTACT_STATS", self.steps // 32, "guided", st.cpu().tolist(), flush=True)
            self.walk_stats.zero_()
        landing = (lost * stance).sum(1)
        self.start_stats += torch.stack(
            [
                extra.sum(),
                (extra * (~approach)).abs().sum(),
                (rel * approach).sum(),
                (landing * approach).sum(),
                approach.sum(),
            ]
        )
        if self.steps % 32 == 0:
            assert (
                (self.dynamic or self.start_stats[0] > 0)
                and self.start_stats[1] == 0
                and torch.isfinite(self.start_stats).all()
            )
            print(
                "START_STATS", self.steps // 32, "guided", self.start_stats.cpu().tolist(), flush=True
            )
            self.start_stats.zero_()
        phase = self.phase[clipped]
        self.scene_stats[:4] += (errors * valid[:, None]).sum(0)
        self.scene_stats[4:7] += torch.stack([(penalty * (phase == i)).sum() for i in range(3)])
        self.scene_stats[7] += valid.sum()
        self.scene_stats[8] += (penalty * (~valid)).abs().sum()

        if self.steps % 32 == 0:
            a = self.scene_stats
            assert a[8] == 0 and torch.isfinite(a).all()
            if strength > 0 and not self.dynamic:
                assert torch.all(a[4:7] > 0)
            print("ROOM_STATS", self.steps // 32, "guided", a.cpu().tolist(), flush=True)
            a.zero_()
        reward = env.rew_buf
        factor = torch.exp(-0.09 * slip - penalty)
        new = reward * factor
        env._sum_reward.add_((new - reward) * 0.99)
        env._curr_reward[self.indices, age.long()] = new
        reward.copy_(new)
