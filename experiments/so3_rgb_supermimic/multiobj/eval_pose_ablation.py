"""Matched first-goal trials for the visual actor, exact rotations, and zero joint increments."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch

from eval_multiobj_supermimic import (
    MultiObjImageGoalInference, OpenPalmGoalEnv, build_multiobj_rgb_env,
    eval_env_args, pick_idle_gpu, read_d405_rgbd_4ch,
)
from multiobj.multiobj_networks import _rotmat_to_rotvec
from so3_rgb_task import geodesic_error_matrix, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix
import so3_task


def oracle_features(observed, history, goal_rotation):
    """Replace the rotation channels, preserving the similarity and shape channels."""
    # history has the same chronology and padding as the image observations.
    current = history[:, -1]
    previous = history[:, max(0, history.shape[1] - 2)]
    relative = goal_rotation @ current.transpose(-1, -2)
    current_vector = _rotmat_to_rotvec(relative)
    previous_vector = _rotmat_to_rotvec(goal_rotation @ previous.transpose(-1, -2))
    angular_change = _rotmat_to_rotvec(current @ previous.transpose(-1, -2))
    result = observed.clone()
    result[:, :6] = matrix_to_rot6d(relative)
    result[:, 6:9] = current_vector
    result[:, 9:10] = torch.sqrt(current_vector.square().sum(-1, keepdim=True) + 1e-8)
    result[:, 10:13] = ((current_vector - previous_vector) * 1.5).clamp(-3.0, 3.0)
    result[:, 13:16] = (angular_change * 1.5).clamp(-3.0, 3.0)
    if observed.shape[1] == 32:
        second = history[:, max(0, history.shape[1] - 3)]
        third = history[:, max(0, history.shape[1] - 4)]
        second_vector = _rotmat_to_rotvec(goal_rotation @ second.transpose(-1, -2))
        result[:, 24:27] = 0.50 * current_vector + 0.30 * previous_vector + 0.20 * second_vector
        result[:, 27:30] = (0.75 * _rotmat_to_rotvec(current @ third.transpose(-1, -2))).clamp(-3.0, 3.0)
    elif observed.shape[1] != 24:
        raise ValueError(f"Unsupported geometry feature dimension: {observed.shape[1]}")
    return result


class AblationPolicy(MultiObjImageGoalInference):
    def start_trial(self, mode, orientation, goal):
        if mode not in ("visual", "oracle", "zero_action"):
            raise ValueError(f"Unknown rotation ablation mode: {mode}")
        if not self.actor.use_vis_readout:
            raise ValueError("This ablation requires an actor with geometric readouts.")
        self.mode = mode
        self.goal_rotation = quat_to_matrix(goal)
        self.rotations = quat_to_matrix(orientation)[:, None].repeat(1, self.obs_window, 1, 1)

    def push_rotation(self, orientation):
        rotation = quat_to_matrix(orientation)
        self.rotations = torch.cat((self.rotations[:, 1:], rotation[:, None]), dim=1)

    def _actor_action(self, obs):
        geometry = self.actor.compute_geo_feat(obs)
        relative = self.goal_rotation @ self.rotations[:, -1].transpose(-1, -2)
        self.readout_error = geodesic_error_matrix(rot6d_to_matrix(geometry[:, :6]), relative)
        if self.mode == "zero_action":
            return torch.zeros_like(self.prev_act)
        if self.mode == "oracle":
            geometry = oracle_features(geometry, self.rotations, self.goal_rotation)
        prop = self.actor.extract_prop_flat(obs)
        action, self.h = self.actor.forward_from_geo_step(prop, geometry, h=self.h, noise=0.0)
        return action.clamp(-1.0, 1.0)


def summarize(rows):
    n = len(rows)
    active_s = sum(r["active_s"] for r in rows)
    return {
        "trials": n,
        "hits": sum(r["outcome"] == "hit" for r in rows),
        "drops": sum(r["outcome"] == "drop" for r in rows),
        "termination_term_counts": {
            term: sum(r["termination_terms"][term] for r in rows) for term in rows[0]["termination_terms"]
        },
        "timeouts": sum(r["outcome"] == "timeout" for r in rows),
        "success_fraction": sum(r["outcome"] == "hit" for r in rows) / n,
        "drop_fraction": sum(r["outcome"] == "drop" for r in rows) / n,
        "mean_progress_deg": sum(r["progress_deg"] for r in rows) / n,
        "directed_rad_s": math.radians(sum(r["progress_deg"] for r in rows)) / active_s,
        "mean_live_readout_error_deg": sum(r["readout_error_deg"] * r["active_s"] for r in rows) / active_s,
    }


def group_by(rows, key):
    return {value: summarize([r for r in rows if r[key] == value]) for value in sorted({r[key] for r in rows})}


@torch.inference_mode()
def run_mode(args, mode):
    import warp as wp
    from in_hand_rotation_mjlab.world_model import record
    from upstream_env import context_full, read_plant

    dev = args.device
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(dev)
    policy, ckpt = AblationPolicy.from_checkpoint(args.ckpt, num_envs=args.worlds, device=dev)
    cfg = eval_env_args(ckpt, args.worlds, args.timeout_s, args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    work = args.report.parent / (args.report.stem + "_env") / mode
    with ExitStack() as stack:
        env, vec, layout, rec, _, _, _, objects, cam = build_multiobj_rgb_env(
            cfg, work, stack, device=dev, split=args.split, grouped_per_env=True
        )
        # Training staggers resets. Every first-goal evaluation gets the full trial time.
        env.episode_length_buf.zero_()
        target_env = OpenPalmGoalEnv(cfg, work, stack, batch_worlds=min(64, args.worlds), device=dev, split=args.split)
        state = record.read_state(env, layout)
        dt = float(env.step_dt)
        task = so3_task.SO3Task(layout.nj, policy.q_default, layout.base_p[0], layout.base_q[0], dt)
        quat = task.S["quat"]
        rng = torch.Generator(device=dev).manual_seed(args.seed + 101)
        axes = torch.nn.functional.normalize(torch.randn((args.worlds, 3), device=dev, generator=rng), dim=-1)
        angles = args.min_goal_deg + (args.max_goal_deg - args.min_goal_deg) * torch.rand(
            args.worlds, device=dev, generator=rng
        )
        goal = so3_task.normalize_quat(so3_task.quat_mul(so3_task.axis_angle_quat(axes, angles.deg2rad()), state[:, quat]))
        hw = tuple(ckpt["img_hw"])
        target = target_env.render_goal_rgbd(
            objects.obj_idx, objects.mat_idx, goal, env.sim.model.cam_pos[:, cam],
            env.sim.model.cam_quat[:, cam], training=False, out_hw=hw,
        )
        z_goal = policy.encode_goal_rgbd(target)
        robot = env.scene["robot"]

        def read_q():
            q = state[:, :layout.nj]
            if hasattr(robot.data, "encoder_bias"):
                q = q + robot.data.encoder_bias[:, layout.term.target_ids]
            return q

        current_image = read_d405_rgbd_4ch(env, layout, cam, out_hw=hw, training=False)
        policy.reset_state(current_image, read_q(), cmd_cur=state[:, 2 * layout.nj:3 * layout.nj])
        policy.start_trial(mode, state[:, quat], goal)
        init_error = so3_task.geodesic_error(state[:, quat], goal)
        init_context, _ = context_full(env)
        initial = {k: v.detach().cpu().clone() for k, v in {
            "state": state, "goal": goal, "object": objects.obj_idx, "material": objects.mat_idx,
            "episode_age": env.episode_length_buf,
            "object_context": objects.obj_xi, "context": init_context, "plant": read_plant(env),
            "camera_position": env.sim.model.cam_pos[:, cam], "camera_orientation": env.sim.model.cam_quat[:, cam],
        }.items()}
        limit = max(1, int(round(args.timeout_s / dt)))
        active = torch.ones(args.worlds, device=dev, dtype=torch.bool)
        hit = torch.zeros_like(active)
        drop = torch.zeros_like(active)
        term_manager = env.termination_manager
        first_terminal_terms = {
            name: torch.zeros_like(active) for name in term_manager.active_terms
            if not term_manager.get_term_cfg(name).time_out
        }
        hold = torch.zeros(args.worlds, device=dev, dtype=torch.long)
        steps = torch.zeros_like(hold)
        last_error = init_error.clone()
        readout_sum = torch.zeros_like(init_error)
        for i in range(limit):
            rec.clear()
            if i:
                current_image = read_d405_rgbd_4ch(env, layout, cam, out_hw=hw, training=False)
            policy.push_rotation(state[:, quat])
            action = policy.act(current_image, read_q(), z_goal)
            readout_sum.add_(torch.where(active, policy.readout_error, 0.0))
            steps.add_(active.long())
            _, _, dones, _ = vec.step(torch.where(active[:, None], action, 0.0))
            done = dones.bool()
            if i + 1 < limit and (active & done & env.reset_time_outs.bool()).any():
                raise RuntimeError("A first-goal trial timed out before its declared time limit")
            state = record.read_state(env, layout)
            actual = state.clone()
            if rec.ids is not None and len(rec.ids):
                actual[rec.ids] = rec.rows
            elif (done & active).any():
                raise RuntimeError("No pre-reset terminal object state for an active trial")
            error = so3_task.geodesic_error(actual[:, quat], goal)
            last_error = torch.where(active, error, last_error)
            hold = torch.where(active & ~done & (error <= args.tol_rad), hold + 1, 0)
            hit |= active & (hold >= args.hold_steps)
            first_non_timeout = active & done & ~env.reset_time_outs.bool()
            drop |= first_non_timeout
            for name, flags in first_terminal_terms.items():
                flags |= first_non_timeout & term_manager.get_term(name).bool()
            active &= ~done & ~hit
            if not active.any():
                break
        init_deg = init_error.rad2deg().tolist()
        end_deg = last_error.rad2deg().tolist()
        errors = (readout_sum / steps).rad2deg().tolist()
        n_steps, hits, drops = steps.tolist(), hit.tolist(), drop.tolist()
        terminal_flags = {name: flags.tolist() for name, flags in first_terminal_terms.items()}
        rows = []
        for i, oid in enumerate(initial["object"].tolist()):
            lo = min(120, int(init_deg[i] // 60) * 60)
            rows.append({
                "world": i, "object": objects.pool[oid].name, "material": int(initial["material"][i]),
                "angle_bin_deg": f"{lo}-{lo + 60}", "initial_angle_deg": init_deg[i],
                "final_angle_deg": end_deg[i], "progress_deg": init_deg[i] - end_deg[i],
                "active_s": n_steps[i] * dt, "readout_error_deg": errors[i],
                "termination_terms": {name: flags[i] for name, flags in terminal_flags.items()},
                "outcome": "hit" if hits[i] else "drop" if drops[i] else "timeout",
            })
    if initial["state"].dtype != torch.float32 or not torch.isfinite(initial["state"]).all():
        raise RuntimeError("Expected a finite float32 physical state for each trial")
    result = {
        "initial_state_f32": initial["state"].tolist(),
        "initial_draw_sha256": {
            k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k, v in initial.items()
        },
        "overall": summarize(rows), "by_object": group_by(rows, "object"),
        "by_angle": group_by(rows, "angle_bin_deg"), "trials": rows,
    }
    if mode == "zero_action":
        result["control"] = "Zero normalized joint-position increments; simulator PD remains active. Visual readout error is diagnostic only."
    return initial, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "ood", "all", "unseen"], default="train")
    ap.add_argument("--worlds", type=int, default=96)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--min-goal-deg", type=float, default=45.0)
    ap.add_argument("--max-goal-deg", type=float, default=180.0)
    ap.add_argument("--tol-rad", type=float, default=0.4)
    ap.add_argument("--hold-steps", type=int, default=2)
    ap.add_argument("--timeout-s", type=float, default=7.0)
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    ap.add_argument("--modes", nargs="+", choices=["visual", "oracle", "zero_action"], default=["visual", "oracle"])
    args = ap.parse_args()
    if (args.worlds < 1 or args.timeout_s <= 0 or args.hold_steps < 1
            or not 0 < args.tol_rad <= math.pi or not 0 <= args.min_goal_deg < args.max_goal_deg <= 180):
        ap.error("Check worlds, time limit, hold duration, tolerance, and angular bounds.")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda"):
        if args.gpu != "auto" or not os.environ.get("CUDA_VISIBLE_DEVICES"):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(pick_idle_gpu(args.gpu))
        if "," in os.environ["CUDA_VISIBLE_DEVICES"]:
            ap.error("Select one physical GPU with --gpu.")
    report = {"protocol": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "first_goal_only": True, "modes": {}}
    reference_state = reference_hashes = None
    for mode in dict.fromkeys(args.modes):
        initial, result = run_mode(args, mode)
        if reference_state is None:
            reference_state = initial["state"]
            reference_hashes = result["initial_draw_sha256"]
        else:
            for key in reference_hashes.keys() | result["initial_draw_sha256"].keys():
                if key != "state" and reference_hashes.get(key) != result["initial_draw_sha256"].get(key):
                    raise RuntimeError(f"Pairing mismatch for {key}: initial draw hashes differ")
            diffs = (reference_state.double() - initial["state"].double()).abs().amax(dim=1)
            outside = (~torch.isfinite(diffs) | (diffs > 1e-5)).nonzero().flatten().tolist()
            result["initial_state_match"] = {"max_abs_diff": diffs.max().item(), "outside_tolerance_worlds": outside}
            if outside:
                raise RuntimeError(f"Pairing mismatch for state, max absolute difference {diffs.max().item()}, worlds {outside}")
        report["modes"][mode] = result
        partial = args.report.with_suffix(args.report.suffix + ".tmp")
        partial.write_text(json.dumps(report, indent=2) + "\n")
        partial.replace(args.report)
        print(mode, json.dumps(result["overall"]), flush=True)


if __name__ == "__main__":
    main()

