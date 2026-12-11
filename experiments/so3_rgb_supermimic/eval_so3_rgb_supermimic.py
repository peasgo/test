"""Zero-privileged inference wrapper (`RGBPolicyInference`) & SO(3) + D405 RGB evaluator."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
YAW_V9 = ROOT / "experiments" / "yaw_active_v9"
YAW_V10 = ROOT / "experiments" / "yaw_upstream_v10"
UPSTREAM_SRC = YAW_V10 / "upstream_src"
SO3_OPTB = ROOT / "experiments" / "so3_optb_supermimic"

for _p in (str(HERE), str(SO3_OPTB), str(YAW_V9), str(UPSTREAM_SRC), str(ROOT / "dexterity"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from in_hand_rotation_mjlab.world_model.model import CommandMap
from in_hand_rotation_mjlab.world_model.policy import Actor
from pure_yaw_dr import PURE_YAW_DR_DEFAULTS, add_pure_yaw_dr_args, pure_yaw_dr_options

from so3_rgb_task import (
    D405_FOVY_DEG,
    DEFAULT_CALIBRATION,
    DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE,
    DEFAULT_PLANT_PARAM_DIR,
    RollingObsWindow,
    build_so3_rgb_env,
    matrix_to_rot6d,
    proprio_from_raw,
    quat_to_matrix,
    read_d405_rgb_float,
)
from vis_networks import GoalConditionedRGBActor, VisualEncoder


class RGBPolicyInference:
    """Strictly non-privileged deployment policy wrapper.
    Holds ONLY Actor, VisualEncoder, optional static CommandMap (no pose_probe, no critic, no world model, no cube state).
    Reads ONLY (I_t, q_meas, goal_rot6d) and tracks integrated SDK command target.
    """

    def __init__(
        self,
        actor: torch.nn.Module,
        vis_encoder: VisualEncoder,
        q_default: torch.Tensor,
        *,
        obs_window: int = 4,
        num_envs: int = 1,
        device: torch.device | str = "cuda:0",
        cmap: CommandMap | None = None,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device).eval()
        self.vis_encoder = vis_encoder.to(self.device).eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        for p in self.vis_encoder.parameters():
            p.requires_grad_(False)
        self._cmd_map = cmap.to(self.device) if cmap is not None else None

        self.nj = int(actor.act_dim)
        self.obs_window = int(obs_window)
        self.num_envs = int(num_envs)
        self.q_default = q_default.to(self.device).clone()
        self.obs_win = RollingObsWindow(
            self.num_envs, self.obs_window, 2 * self.nj, self.vis_encoder.d_z, self.device
        )
        self.prev_act = torch.zeros(self.num_envs, self.nj, device=self.device)
        self.cur_cmd = torch.zeros(self.num_envs, self.nj, device=self.device)
        self._initialized = False

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path | str,
        *,
        num_envs: int = 1,
        device: torch.device | str = "cuda:0",
    ) -> tuple["RGBPolicyInference", dict[str, Any]]:
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        if ckpt.get("recipe") != "revo3_so3_rgb_supermimic":
            raise ValueError(f"Expected recipe 'revo3_so3_rgb_supermimic', got {ckpt.get('recipe')!r}")
        ack = ckpt["actor"]
        actor = (
            GoalConditionedRGBActor.from_checkpoint(ack)
            if ack.get("kind") == "goal_rgb_actor"
            else Actor.from_checkpoint(ack)
        )
        vis_enc = VisualEncoder(
            d_z=int(ckpt["d_z"]),
            proj_type=str(ckpt["proj_type"]),
            img_hw=tuple(int(v) for v in ckpt["img_hw"]),
            backbone_type=str(ckpt.get("backbone_type", "conv4")),
        )
        vis_enc.load_state_dict(ckpt["vis_encoder"], strict=True)
        cmap = CommandMap(ckpt["cmap_meta"]).to(device) if ckpt.get("cmap_meta") is not None else None
        policy = cls(
            actor=actor,
            vis_encoder=vis_enc,
            q_default=ckpt["q_default"],
            obs_window=int(ckpt["obs_window"]),
            num_envs=num_envs,
            device=device,
            cmap=cmap,
        )
        return policy, ckpt

    def reset_state(
        self,
        rgb_bchw: torch.Tensor,
        q_meas: torch.Tensor,
        env_ids: torch.Tensor | None = None,
        *,
        cmd_cur: torch.Tensor | None = None,
    ) -> None:
        with torch.no_grad():
            z = self.vis_encoder(rgb_bchw.to(self.device))
            q_dev = q_meas.to(self.device)
            use_cmd = (self._cmd_map is not None) or (cmd_cur is not None)
            if env_ids is None:
                self.prev_act.zero_()
                if use_cmd:
                    self.cur_cmd = cmd_cur.to(self.device).clone() if cmd_cur is not None else q_dev.clone()
                    o_prop = proprio_from_raw(q_dev, self.cur_cmd, self.q_default, noise_std=0.0, second_is_cmd=True)
                else:
                    o_prop = proprio_from_raw(q_dev, self.prev_act, self.q_default, noise_std=0.0, second_is_cmd=False)
                self.obs_win.reset_all(o_prop, z)
                self._initialized = True
            else:
                if len(env_ids) == 0:
                    return
                self.prev_act[env_ids] = 0.0
                if use_cmd:
                    c_src = cmd_cur.to(self.device)[env_ids] if cmd_cur is not None else q_dev[env_ids]
                    self.cur_cmd[env_ids] = c_src
                    o_prop = proprio_from_raw(q_dev[env_ids], c_src, self.q_default, noise_std=0.0, second_is_cmd=True)
                else:
                    o_prop = proprio_from_raw(q_dev[env_ids], self.prev_act[env_ids], self.q_default, noise_std=0.0, second_is_cmd=False)
                self.obs_win.reset_envs(env_ids, o_prop, z[env_ids] if z.shape[0] == self.num_envs else z)

    @torch.no_grad()
    def act(
        self,
        rgb_bchw: torch.Tensor,
        q_meas: torch.Tensor,
        goal_rot6d: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
        cmd_cur: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute control action strictly from (rgb_bchw, q_meas, goal_rot6d)."""
        rgb = rgb_bchw.to(self.device)
        q = q_meas.to(self.device)
        g = goal_rot6d.to(self.device)
        use_cmd = (self._cmd_map is not None) or (cmd_cur is not None)

        z_t = self.vis_encoder(rgb)
        if not self._initialized:
            self.prev_act.zero_()
            if use_cmd:
                self.cur_cmd = cmd_cur.to(self.device).clone() if cmd_cur is not None else q.clone()
                o_prop_t = proprio_from_raw(q, self.cur_cmd, self.q_default, noise_std=0.0, second_is_cmd=True)
            else:
                o_prop_t = proprio_from_raw(q, self.prev_act, self.q_default, noise_std=0.0, second_is_cmd=False)
            self.obs_win.reset_all(o_prop_t, z_t)
            self._initialized = True
        else:
            if use_cmd:
                if cmd_cur is not None:
                    self.cur_cmd = cmd_cur.to(self.device).clone()
                elif reset_mask is not None and reset_mask.any():
                    self.cur_cmd = torch.where(reset_mask.to(self.device)[:, None], q, self.cur_cmd)
                o_prop_t = proprio_from_raw(q, self.cur_cmd, self.q_default, noise_std=0.0, second_is_cmd=True)
            else:
                prev = self.prev_act
                if reset_mask is not None and reset_mask.any():
                    prev = torch.where(reset_mask.to(self.device)[:, None], 0.0, prev)
                o_prop_t = proprio_from_raw(q, prev, self.q_default, noise_std=0.0, second_is_cmd=False)
            self.obs_win.push(o_prop_t, z_t)
            if reset_mask is not None and reset_mask.any():
                ids = reset_mask.to(self.device).nonzero(as_tuple=False).squeeze(-1)
                self.obs_win.reset_envs(ids, o_prop_t[ids], z_t[ids])

        obs = self.obs_win.actor_obs(g)
        action = self.actor(obs, noise=0.0).clamp(-1.0, 1.0)
        self.prev_act = action.detach()
        if self._cmd_map is not None:
            self.cur_cmd = self._cmd_map(self.cur_cmd, action, q).detach()
        return action


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    *,
    worlds: int = 16,
    seconds: float = 5.0,
    seed: int = 31415,
    max_goal_deg: float = 180.0,
    gpu: int | str = "auto",
    device: str = "cuda:0",
    out_dir: Path | None = None,
    skip_admit: bool = True,
) -> dict[str, Any]:
    from in_hand_rotation_mjlab.world_model import record as R
    from in_hand_rotation_mjlab.world_model.model import quat_log
    import so3_task
    from train_so3_rgb_supermimic import pick_idle_gpu

    ckpt_path = Path(checkpoint_path).resolve()
    ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    img_h, img_w = tuple(int(v) for v in ckpt_meta["img_hw"])
    depth_mask_max_m = float(ckpt_meta.get("depth_mask_max_m", 0.25))

    eval_args = argparse.Namespace(
        envs=int(worlds),
        seed=int(seed),
        img_height=img_h,
        img_width=img_w,
        d405_fovy=float(ckpt_meta.get("d405_fovy", D405_FOVY_DEG)),
        depth_mask_max_m=depth_mask_max_m,
        d405_pos_jitter_mm=3.0,
        d405_rot_jitter_deg=2.0,
        cube_side_mm=56.7,
        cube_mass_g=104.31,
        delta_max_rad=float(ckpt_meta.get("delta_max_rad", 0.07)),
        episode_seconds=max(float(seconds) + 5.0, 15.0),
        plant_archive=DEFAULT_PLANT_ARCHIVE,
        plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR,
        hardware_calibration=DEFAULT_CALIBRATION,
        hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT,
        calibration_bias_margin_deg=0.5,
        calibration_ramp_mean=False,
        zero_bias_start_scale=1.0,
        **{k: v for k, v in PURE_YAW_DR_DEFAULTS.items()},
    )

    out_path = Path(out_dir) if out_dir is not None else (ckpt_path.parent.parent / "eval_tmp")
    out_path.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        if device.startswith("cuda") and not skip_admit:
            from monitoring.evaluate_yaw_checkpoint import admit
            from portable import select_gpu

            g_idx = pick_idle_gpu(gpu)
            uuid = select_gpu(g_idx)
            stack.enter_context(admit(g_idx, uuid, out_path, ROOT))

        env, wenv, L, rec, _hw_cal, _digest, _ext = build_so3_rgb_env(eval_args, out_path, stack, device=device)
        policy, _ = RGBPolicyInference.from_checkpoint(ckpt_path, num_envs=worlds, device=device)

        robot = env.scene["robot"]
        dt = env.step_dt
        steps = max(1, int(round(seconds / dt)))
        rng = torch.Generator(device=device).manual_seed(seed + 101)

        max_rad = math.radians(float(max_goal_deg))
        min_rad = min(math.radians(45.0), 0.5 * max_rad)
        f_prob = 0.5 if float(max_goal_deg) >= 179.0 else 0.15

        s_raw = R.read_state(env, L)
        goal_q = so3_task.sample_so3_goals(
            s_raw[:, 3 * L.nj + 3 : 3 * L.nj + 7], max_rad, min_rad, device=device, full_so3_prob=f_prob, generator=rng
        )
        goal_r6 = matrix_to_rot6d(quat_to_matrix(goal_q))

        wbias = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else 0.0
        q_meas0 = (robot.data.joint_pos[:, L.term.target_ids] + wbias).clone()
        rgb0 = read_d405_rgb_float(env, out_hw=(img_h, img_w), depth_mask_max_m=depth_mask_max_m)
        policy.reset_state(rgb0, q_meas0, cmd_cur=L.term._target)

        drops = 0
        hits = 0
        hold = torch.zeros(worlds, device=device)
        goal_age = torch.zeros(worlds, dtype=torch.long, device=device)
        timeout_steps = max(1, round(8.0 / dt))
        errs_deg = []
        omega_list = []
        dir_list = []

        t0 = time.perf_counter()
        cur_done = torch.zeros(worlds, dtype=torch.bool, device=device)
        for _ in range(steps):
            rgb_t = read_d405_rgb_float(env, out_hw=(img_h, img_w), depth_mask_max_m=depth_mask_max_m)
            wbias_t = robot.data.encoder_bias[:, L.term.target_ids] if hasattr(robot.data, "encoder_bias") else 0.0
            q_meas = robot.data.joint_pos[:, L.term.target_ids] + wbias_t
            act = policy.act(rgb_t, q_meas, goal_r6, reset_mask=cur_done, cmd_cur=L.term._target)

            rec.clear()
            _obs, _r, dones, _ex = wenv.step(act)
            cur_done = dones.bool()
            s_post = R.read_state(env, L)
            s_true = s_post.clone()
            if cur_done.any() and rec.ids is not None and len(rec.ids):
                s_true[rec.ids] = rec.rows

            q_prev_cube = s_raw[:, 3 * L.nj + 3 : 3 * L.nj + 7]
            q_next_cube = s_true[:, 3 * L.nj + 3 : 3 * L.nj + 7]
            dq = so3_task.relative_quat(q_prev_cube, q_next_cube)
            omega_3d = quat_log(dq).norm(dim=-1) / dt
            err_prev = so3_task.geodesic_error(q_prev_cube, goal_q)
            err = so3_task.geodesic_error(q_next_cube, goal_q)

            alive = ~cur_done
            if alive.any():
                errs_deg.append(float((err[alive].mean() * 180.0 / math.pi).item()))
                omega_list.append(float(omega_3d[alive].mean().item()))
                dir_list.append(float(((err_prev[alive] - err[alive]) / dt).mean().item()))

            drops += int((cur_done & ~env.reset_time_outs.bool()).sum().item())
            within = (err <= 0.25) & alive
            hold = torch.where(within, hold + 1.0, 0.0)
            reached = (hold >= 2.0) & alive
            hits += int(reached.sum().item())
            goal_age = torch.where(cur_done, 0, goal_age + 1)
            timed_out = (goal_age >= timeout_steps) & alive & ~reached

            resample = cur_done | reached | timed_out
            if resample.any():
                ids = resample.nonzero(as_tuple=False).squeeze(-1)
                new_q = so3_task.sample_so3_goals(
                    s_post[ids, 3 * L.nj + 3 : 3 * L.nj + 7],
                    max_rad,
                    min_rad,
                    device=device,
                    full_so3_prob=f_prob,
                    generator=rng,
                )
                goal_q[ids] = new_q
                goal_r6[ids] = matrix_to_rot6d(quat_to_matrix(new_q))
                hold[ids] = 0.0
                goal_age[ids] = 0
            s_raw = s_post

        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        env_minutes = (worlds * steps * dt) / 60.0
        summary = {
            "checkpoint": str(ckpt_path),
            "worlds": int(worlds),
            "steps": int(steps),
            "sim_seconds": float(steps * dt),
            "max_goal_deg": float(max_goal_deg),
            "eval_fps": float((worlds * steps) / elapsed_s),
            "goals_per_env_min": float(hits / max(env_minutes, 1e-9)),
            "drops_per_env_min": float(drops / max(env_minutes, 1e-9)),
            "mean_geodesic_err_deg": float(sum(errs_deg) / max(len(errs_deg), 1)),
            "omega_3d_rad_s": float(sum(omega_list) / max(len(omega_list), 1)),
            "directed_rad_s": float(sum(dir_list) / max(len(dir_list), 1)),
        }
        (out_path / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--max-goal-deg", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=31415)
    ap.add_argument("--skip-admit-wait", action="store_true")
    args = ap.parse_args()

    if args.device.startswith("cuda"):
        from train_so3_rgb_supermimic import pick_idle_gpu

        g = pick_idle_gpu(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(g)
        args.gpu = g

    res = evaluate_checkpoint(
        args.checkpoint,
        worlds=args.worlds,
        seconds=args.seconds,
        seed=args.seed,
        max_goal_deg=args.max_goal_deg,
        gpu=args.gpu,
        device=args.device,
        out_dir=args.out,
        skip_admit=args.skip_admit_wait,
    )
    print(f"[eval_so3_rgb] {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", default="cuda:0")
    known, _ = ap.parse_known_args()
    if str(known.device).startswith("cuda") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        from train_so3_rgb_supermimic import pick_idle_gpu
        os.environ["CUDA_VISIBLE_DEVICES"] = str(pick_idle_gpu(known.gpu))
    main()
