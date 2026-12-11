"""SO(3) task math, goal sampling, 6D visual goal observations, and fast-rotation SuperMimic rewards."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from in_hand_rotation_mjlab.world_model.gear_yaw import FALL_Z, H_OBS, W_TORQUE, W_WORK, GearYaw
from in_hand_rotation_mjlab.world_model.model import quat_conj, quat_log, quat_mul, quat_to_rot6d
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply


def normalize_quat(q: torch.Tensor) -> torch.Tensor:
    """Normalize wxyz quaternion and enforce canonical non-negative scalar part."""
    norm = q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    unit = q / norm
    return torch.where(unit[..., :1] < 0.0, -unit, unit)


def axis_angle_quat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Convert unit axis (..., 3) and angle (...,) in radians to wxyz quaternions."""
    axis = F.normalize(axis, dim=-1, eps=1e-8)
    half = 0.5 * angle.unsqueeze(-1)
    return normalize_quat(torch.cat((half.cos(), axis * half.sin()), dim=-1))


def relative_quat(q_cur: torch.Tensor, q_goal: torch.Tensor) -> torch.Tensor:
    """Shortest rotation quaternion rotating q_cur into q_goal: q_goal * conj(q_cur)."""
    return normalize_quat(quat_mul(q_goal, quat_conj(q_cur)))


def geodesic_error(q_cur: torch.Tensor, q_goal: torch.Tensor) -> torch.Tensor:
    """Smooth differentiable geodesic angle (rad) in [0, pi] between unit quaternions."""
    delta = quat_mul(q_goal, quat_conj(q_cur))
    v_norm = torch.sqrt((delta[..., 1:] * delta[..., 1:]).sum(dim=-1) + 1e-12)
    w_abs = delta[..., 0].abs()
    return 2.0 * torch.atan2(v_norm, w_abs)


def random_uniform_quat(n: int, device: torch.device | str, generator: torch.Generator | None = None) -> torch.Tensor:
    """Sample n uniform unit quaternions on SO(3) (wxyz, w >= 0)."""
    u = torch.rand((n, 3), device=device, generator=generator)
    u1, u2, u3 = u.unbind(-1)
    two_pi = 2.0 * math.pi
    q = torch.stack(
        (
            torch.sqrt(u1) * torch.cos(two_pi * u3),
            torch.sqrt(1.0 - u1) * torch.sin(two_pi * u2),
            torch.sqrt(1.0 - u1) * torch.cos(two_pi * u2),
            torch.sqrt(u1) * torch.sin(two_pi * u3),
        ),
        dim=-1,
    )
    return normalize_quat(q)


def sample_so3_goals(
    q_cur: torch.Tensor,
    max_angle_rad: float,
    min_angle_rad: float = math.radians(45.0),
    device: torch.device | str | None = None,
    full_so3_prob: float = 0.25,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample SO(3) target quaternions in palm frame relative to q_cur.

    When max_angle_rad >= pi - 1e-3, draws uniformly from SO(3) with rejection sampling
    to guarantee geodesic_error >= min_angle_rad. Otherwise mixes full-SO(3) goals
    (probability full_so3_prob) with random-axis rotations across all 3 axes.
    """
    if device is None:
        device = q_cur.device
    n = q_cur.shape[0]
    q_cur = normalize_quat(q_cur)

    def _sample_uniform_far(count: int) -> torch.Tensor:
        out = random_uniform_quat(count, device, generator=generator)
        if min_angle_rad <= 0.0:
            return out
        # Reference baseline for far sampling; caller maps per-env afterwards.
        return out

    if max_angle_rad >= math.pi - 1e-3:
        goal = _sample_uniform_far(n)
        if min_angle_rad > 0.0:
            too_close = geodesic_error(q_cur, goal) < min_angle_rad
            for _ in range(16):
                if not too_close.any():
                    break
                goal[too_close] = random_uniform_quat(int(too_close.sum()), device, generator=generator)
                too_close = geodesic_error(q_cur, goal) < min_angle_rad
        return goal

    lo_angle = min(min_angle_rad, 0.5 * max_angle_rad)
    hi_angle = max(lo_angle + 1e-3, max_angle_rad)
    axis = F.normalize(torch.randn((n, 3), device=device, generator=generator), dim=-1, eps=1e-8)
    angle = lo_angle + (hi_angle - lo_angle) * torch.rand(n, device=device, generator=generator)
    goal = normalize_quat(quat_mul(axis_angle_quat(axis, angle), q_cur))

    if full_so3_prob > 0.0:
        use_full = torch.rand(n, device=device, generator=generator) < full_so3_prob
        if use_full.any():
            full_goal = random_uniform_quat(int(use_full.sum()), device, generator=generator)
            if min_angle_rad > 0.0:
                cur_sub = q_cur[use_full]
                too_close = geodesic_error(cur_sub, full_goal) < min_angle_rad
                for _ in range(16):
                    if not too_close.any():
                        break
                    full_goal[too_close] = random_uniform_quat(
                        int(too_close.sum()), device, generator=generator
                    )
                    too_close = geodesic_error(cur_sub, full_goal) < min_angle_rad
            goal[use_full] = full_goal
    return goal


def goal_obs_from_pose_packet(latest_packet: torch.Tensor, q_goal_palm: torch.Tensor) -> torch.Tensor:
    """Compute deployable 12D SO(3) goal features from the latest 11D camera pose packet.

    latest_packet: (B, 11) [pos/0.05 (3), c0 (3), c1 (3), valid (1), age/0.25 (1)].
    q_goal_palm:   (B, 4) wxyz goal quaternion in palm frame.
    Returns (B, 12): [goal_rot6d (6), rel_rot6d (6)].
    """
    c0 = F.normalize(latest_packet[:, 3:6], dim=-1, eps=1e-8)
    c1_raw = latest_packet[:, 6:9]
    c1 = F.normalize(c1_raw - (c1_raw * c0).sum(dim=-1, keepdim=True) * c0, dim=-1, eps=1e-8)
    c2 = torch.linalg.cross(c0, c1, dim=-1)
    r_obs = torch.stack((c0, c1, c2), dim=-1)

    r_goal = matrix_from_quat(normalize_quat(q_goal_palm))
    r_rel = torch.bmm(r_goal, r_obs.transpose(-1, -2))

    goal_rot6d = r_goal[..., :, :2].transpose(-2, -1).reshape(-1, 6)
    rel_rot6d = r_rel[..., :, :2].transpose(-2, -1).reshape(-1, 6)
    valid = (latest_packet[:, 9:10] > 0.5).to(q_goal_palm.dtype)
    return torch.cat((goal_rot6d, rel_rot6d * valid), dim=-1)


class SO3Task(GearYaw):
    """Full-SO(3) cube reorientation task on the Option B Revo3 world model."""

    def __init__(
        self,
        nj: int,
        q_default: torch.Tensor,
        base_p: torch.Tensor,
        base_q: torch.Tensor,
        dt: float,
        *,
        goal_tol_rad: float = 0.25,
        hold_steps: int = 2,
        w_prog: float = 8.0,
        omega_clip: float = 2.5,
        w_alive: float = 0.6,
        w_align: float = 0.5,
        w_prec: float = 2.0,
        prec_scale: float = 0.35,
        w_reach: float = 2.0,
        w_complete: float = 3.0,
        w_ortho: float = -0.35,
        w_pos_drift: float = 120.0,
        pos_free_m: float = 0.015,
        w_linvel: float = -0.3,
        w_pose: float = -0.15,
        pose_tol: float = 0.35,
        w_fall: float = -15.0,
        w_act_rate: float = -0.01,
    ):
        super().__init__(nj, q_default, base_p, base_q, dt)
        # info layout: [q_reset (nj), anchor_world_pos (3), q_goal_palm (4), goal_hold (1)]
        self.info_dim = nj + 8
        self.goal_tol_rad = float(goal_tol_rad)
        self.hold_steps = int(hold_steps)
        self.w_prog = float(w_prog)
        self.omega_clip = float(omega_clip)
        self.w_alive = float(w_alive)
        self.w_align = float(w_align)
        self.w_prec = float(w_prec)
        self.prec_scale = float(prec_scale)
        self.w_reach = float(w_reach)
        self.w_complete = float(w_complete)
        self.w_ortho = float(w_ortho)
        self.w_pos_drift = float(w_pos_drift)
        self.pos_free_m = float(pos_free_m)
        self.w_linvel = float(w_linvel)
        self.w_pose = float(w_pose)
        self.pose_tol = float(pose_tol)
        self.w_fall = float(w_fall)
        self.w_act_rate = float(w_act_rate)

    def so3_anchor(self, s: torch.Tensor) -> torch.Tensor:
        return self.world_pos(s)

    def max_step_reward(self) -> float:
        max_rate = (
            self.w_alive
            + self.w_align
            + self.w_prog * self.omega_clip
            + self.w_prec
            + self.w_reach
            + self.w_complete / self.dt
        )
        return 1.5 * max_rate * self.dt

    def reward_rates(
        self,
        s: torch.Tensor,
        s2: torch.Tensor,
        info: torch.Tensor,
        q_goal: torch.Tensor,
        hold: torch.Tensor,
        aux_rate: torch.Tensor,
        *,
        a_cur: torch.Tensor | None = None,
        a_prev: torch.Tensor | None = None,
        penalty_scale: float = 1.0,
    ):
        S, nj, dt = self.S, self.nj, self.dt
        q1 = normalize_quat(s[..., S["quat"]])
        q2 = normalize_quat(s2[..., S["quat"]])
        qg = normalize_quat(q_goal)

        err_prev = geodesic_error(q1, qg)
        err_next = geodesic_error(q2, qg)

        pos_err = (self.world_pos(s2) - info[:, nj:nj + 3]).norm(dim=-1)
        g_pos = 0.25 + 0.75 * torch.sigmoid((0.025 - pos_err) / 0.005)
        fallen = ((self.world_pos(s2)[:, 2] < FALL_Z) | (pos_err > 0.08)).float()

        alive_bonus = self.w_alive * g_pos * (1.0 - fallen)
        rot_progress = self.w_prog * ((err_prev - err_next) / dt).clamp(-self.omega_clip, self.omega_clip) * g_pos
        rot_align = (self.w_align * (1.0 - err_next / math.pi) + self.w_prec * torch.exp(-((err_next / self.prec_scale) ** 2))) * g_pos

        within_soft = torch.sigmoid((self.goal_tol_rad - err_next) / 0.04)
        within_hard = (err_next <= self.goal_tol_rad).to(err_next.dtype)
        within_st = within_hard + (within_soft - within_soft.detach())
        next_hold = (hold + 1.0).clamp(max=float(self.hold_steps)) * within_st
        reached_soft = (
            within_soft
            * torch.sigmoid((next_hold - float(self.hold_steps) + 0.5) / 0.35)
            * (hold < float(self.hold_steps)).to(err_next.dtype)
        )
        goal_reach = self.w_reach * within_soft + self.w_complete * reached_soft / dt
        completed_hard = (next_hold >= float(self.hold_steps) - 1e-4) & (err_next <= self.goal_tol_rad)

        ps = float(penalty_scale)
        r_goal = quat_log(relative_quat(q1, qg))
        u_goal = r_goal / torch.sqrt((r_goal * r_goal).sum(dim=-1, keepdim=True) + 1e-8)
        w_step = quat_log(relative_quat(q1, q2)) / dt
        w_par = (w_step * u_goal).sum(dim=-1, keepdim=True) * u_goal
        w_perp = torch.sqrt(((w_step - w_par) ** 2).sum(dim=-1) + 1e-8).clamp_max(4.0)
        far_gate = torch.sigmoid((err_prev - 0.12) / 0.04)
        ortho_spin = self.w_ortho * ps * far_gate * w_perp

        v_w = quat_apply(self.base_q.expand(s2.shape[0], 4), s2[..., S["v"]])
        over = (s2[..., S["q"]] - info[:, :nj]).abs() - self.pose_tol

        pos_drift = -self.w_pos_drift * ps * (pos_err - self.pos_free_m).clamp_min(0.0).square()
        object_linvel = self.w_linvel * ps * v_w.abs().sum(dim=-1)
        pose_diff = self.w_pose * ps * over.clamp_min(0.0).square().sum(dim=-1)
        torque_work = aux_rate * ps
        object_fallen = self.w_fall * fallen

        terms = dict(
            rot_progress=rot_progress,
            rot_align=rot_align,
            alive_bonus=alive_bonus,
            goal_reach=goal_reach,
            ortho_spin=ortho_spin,
            pos_drift=pos_drift,
            object_linvel_penalty=object_linvel,
            pose_diff_penalty=pose_diff,
            torque_work=torque_work,
            object_fallen=object_fallen,
        )
        if a_cur is not None and a_prev is not None and self.w_act_rate != 0.0:
            terms["action_rate"] = self.w_act_rate * ps * (a_cur - a_prev).square().mean(dim=-1)
        return terms, next_hold, completed_hard, err_next

    def so3_critic_features(
        self,
        s: torch.Tensor,
        info: torch.Tensor,
        q_goal: torch.Tensor,
        hold: torch.Tensor,
        ctx: torch.Tensor | None,
    ) -> torch.Tensor:
        S, nj = self.S, self.nj
        q_cur = normalize_quat(s[..., S["quat"]])
        qg = normalize_quat(q_goal)
        q_rel = relative_quat(q_cur, qg)
        err = geodesic_error(q_cur, qg).unsqueeze(-1)
        parts = [
            s[..., S["q"]],
            s[..., S["qd"]],
            s[..., S["cmd"]] - s[..., S["q"]],
            s[..., S["p"]],
            quat_to_rot6d(q_cur),
            s[..., S["v"]],
            s[..., S["w"]],
            s[..., S["q"]] - info[:, :nj],
            self.world_pos(s) - info[:, nj:nj + 3],
            quat_to_rot6d(qg),
            quat_to_rot6d(q_rel),
            quat_log(q_rel),
            err,
            (hold / max(1, self.hold_steps)).unsqueeze(-1),
        ]
        if ctx is not None:
            parts.append(ctx)
        return torch.cat(parts, dim=-1)

    def torque_work_rate_with_bias(
        self,
        s2: torch.Tensor,
        cmd: torch.Tensor,
        plant: torch.Tensor,
        encoder_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if encoder_bias is not None:
            cmd = cmd - encoder_bias
        tau = self.servo_torque(s2, cmd, plant)
        qd = s2[..., self.S["qd"]]
        return W_TORQUE * tau.pow(2).sum(-1) + W_WORK * (tau * qd).sum(-1).pow(2)
