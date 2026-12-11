"""Calibrate the deployed student's relative-rotation readout on its own simulated trajectories."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval_multiobj_supermimic import (
    D405_FOVY_DEG, DEFAULT_CALIBRATION, DEFAULT_CALIBRATION_MULTIBOOT,
    DEFAULT_PLANT_ARCHIVE, DEFAULT_PLANT_PARAM_DIR, MultiObjImageGoalInference,
    OpenPalmGoalEnv, PURE_YAW_DR_DEFAULTS, build_multiobj_rgb_env, read_d405_rgbd_4ch, unit_vec,
)
from so3_rgb_task import geodesic_error_matrix, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix


@torch.no_grad()
def collect(args, policy, ckpt):
    import warp as wp
    from in_hand_rotation_mjlab.world_model import record as R
    import so3_task

    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(args.device)
    hw = tuple(ckpt["img_hw"])
    ns = argparse.Namespace(
        envs=args.worlds, seed=args.seed, img_height=hw[0], img_width=hw[1],
        d405_fovy=ckpt.get("d405_fovy", D405_FOVY_DEG), d405_pos_jitter_mm=3.0,
        d405_rot_jitter_deg=2.0, delta_max_rad=ckpt.get("delta_max_rad", 0.07),
        episode_seconds=20.0, plant_archive=DEFAULT_PLANT_ARCHIVE,
        plant_parameter_dir=DEFAULT_PLANT_PARAM_DIR, hardware_calibration=DEFAULT_CALIBRATION,
        hardware_calibration_multiboot=DEFAULT_CALIBRATION_MULTIBOOT, calibration_bias_margin_deg=0.5,
        calibration_ramp_mean=False, zero_bias_start_scale=1.0, **PURE_YAW_DR_DEFAULTS,
    )
    all_ids = torch.arange(ns.envs, device=args.device)
    records = {k: [] for k in ("z", "g", "R", "G", "episode")}
    with ExitStack() as stack:
        env, wenv, layout, rec, _, _, _, objects, cam = build_multiobj_rgb_env(
            ns, args.out, stack, device=args.device, split="train", grouped_per_env=True,
        )
        renderer = OpenPalmGoalEnv(ns, args.out, stack, batch_worlds=min(64, ns.envs), device=args.device)
        task = so3_task.SO3Task(layout.nj, policy.q_default, layout.base_p[0], layout.base_q[0], env.step_dt)
        goal_rng = torch.Generator(device=args.device).manual_seed(args.seed + 101)
        pose_slice = task.S["quat"]
        state = R.read_state(env, layout)
        goal = torch.empty_like(state[:, pose_slice])
        g = state.new_empty(ns.envs, policy.vis_encoder.d_z)
        age = torch.zeros_like(all_ids)
        hold = torch.zeros_like(all_ids)
        episode = torch.zeros_like(all_ids)
        # Worlds retain their object ID across resets. Separate replicas give both splits every shape.
        split_ids = objects.obj_idx.cpu().clone()
        is_val = torch.zeros(ns.envs, dtype=torch.bool)
        for oid in split_ids.unique():
            replicas = (split_ids == oid).nonzero().flatten()
            if len(replicas) < 2:
                raise ValueError("Need at least two independent environment replicas for every shape; use --worlds 48 or more.")
            is_val[replicas[-max(1, len(replicas) // 4):]] = True

        def render_goals(ids):
            new_goal = so3_task.sample_so3_goals(
                state[ids, pose_slice], math.radians(args.max_goal_deg),
                math.radians(args.min_goal_deg), device=args.device,
                full_so3_prob=args.full_so3_prob, generator=goal_rng,
            )
            frames = renderer.render_goal_rgbd(
                objects.obj_idx[ids], objects.mat_idx[ids], new_goal,
                env.sim.model.cam_pos[ids, cam], env.sim.model.cam_quat[ids, cam],
                training=False, out_hw=hw,
            )
            goal[ids] = new_goal
            g[ids] = policy.encode_goal_rgbd(frames)
            hold[ids] = age[ids] = 0

        def camera_frame():
            return read_d405_rgbd_4ch(env, layout, cam, out_hw=hw, training=False)

        def measured_q():
            robot_data = env.scene["robot"].data
            bias = robot_data.encoder_bias[:, layout.term.target_ids] if hasattr(robot_data, "encoder_bias") else 0.0
            return state[:, :layout.nj] + bias

        render_goals(all_ids)
        rgbd = camera_frame()
        policy.reset_state(rgbd, measured_q(), cmd_cur=state[:, 2 * layout.nj:3 * layout.nj])
        for step in range(args.steps):
            rec.clear()
            action = policy.act(rgbd, measured_q(), g)
            # Capture the exact normalized embedding used for the physical step, before autoreset.
            records["z"].append(policy.obs_win.buf[:, -1, -policy.vis_encoder.d_z:].to(device="cpu", dtype=torch.float16))
            records["g"].append(unit_vec(g).to(device="cpu", dtype=torch.float16))
            records["R"].append(quat_to_matrix(state[:, pose_slice]).cpu())
            records["G"].append(quat_to_matrix(goal).cpu())
            records["episode"].append(episode.cpu().clone())
            _, _, done, _ = wenv.step(action)
            done = done.bool()
            state = R.read_state(env, layout)
            err = so3_task.geodesic_error(state[:, pose_slice], goal)
            hold = torch.where((err <= args.tol_rad) & ~done, hold + 1, 0)
            age += 1
            new_goals = done | (hold >= 2) | (age >= round(args.timeout_s / env.step_dt))
            if new_goals.any():
                ids = new_goals.nonzero().flatten()
                render_goals(ids)
                policy.reset_hidden(ids)
            episode += done.long()
            rgbd = camera_frame()
            if done.any():
                ids = done.nonzero().flatten()
                policy.reset_state(rgbd, measured_q(), env_ids=ids, cmd_cur=state[:, 2 * layout.nj:3 * layout.nj])
            if (step + 1) % 100 == 0:
                print(f"collected {step+1}/{args.steps} steps", flush=True)
    return {**{k: torch.stack(v) for k, v in records.items()}, "is_val": is_val, "objects": split_ids}


def make_pairs(cache, validation, device):
    """Current-goal and one/three-step live pairs, excluding temporal pairs across physical resets."""
    cols = cache["is_val"] == validation
    z = unit_vec(cache["z"][:, cols].to(device=device, dtype=torch.float32))
    g = unit_vec(cache["g"][:, cols].to(device=device, dtype=torch.float32))
    rot = cache["R"][:, cols].to(device)
    goal = cache["G"][:, cols].to(device)
    episode = cache["episode"][:, cols].to(device)
    goal_pairs = (z.flatten(0, 1), g.flatten(0, 1), (goal @ rot.transpose(-2, -1)).flatten(0, 1))
    temporal = []
    for lag in (1, 3):
        valid = episode[lag:] == episode[:-lag]
        temporal.append((z[:-lag][valid], z[lag:][valid], (rot[lag:] @ rot[:-lag].transpose(-2, -1))[valid]))
    motion_pairs = tuple(torch.cat(items) for items in zip(*temporal))
    if not len(motion_pairs[0]):
        raise ValueError("No valid temporal pairs. Collect longer trajectories.")
    return goal_pairs, motion_pairs


@torch.no_grad()
def evaluate(probe, goal_pairs, motion_pairs):
    metrics = {}
    for name, (left, right, target) in (("goal", goal_pairs), ("motion", motion_pairs)):
        errors = []
        for i in range(0, len(left), 2048):
            pred = rot6d_to_matrix(probe(left[i:i + 2048], right[i:i + 2048]))
            errors.append(torch.rad2deg(geodesic_error_matrix(pred, target[i:i + 2048])))
        err = torch.cat(errors).cpu()
        metrics[name + "_mean_deg"] = float(err.mean())
        metrics[name + "_p90_deg"] = float(torch.quantile(err, 0.9))
        metrics[name + "_count"] = len(err)
        if name == "goal":
            eye = torch.eye(3, device=target.device)
            angle = torch.rad2deg(geodesic_error_matrix(target, eye)).cpu()
            for lo, hi in ((0, 45), (45, 110), (110, 180)):
                subset = (angle >= lo) & (angle < hi)
                metrics[f"goal_{lo}_{hi}_count"] = int(subset.sum())
                metrics[f"goal_{lo}_{hi}_mean_deg"] = float(err[subset].mean()) if subset.any() else None
    return metrics


def fit(args, policy, cache):
    probe = policy.actor.rel_readout
    if probe is None:
        raise ValueError("This checkpoint has no explicit relative rotation readout.")
    train_goal, train_motion = make_pairs(cache, False, args.device)
    val_goal, val_motion = make_pairs(cache, True, args.device)
    probe.requires_grad_(True)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=1e-4)
    history = [dict(epoch=0, **evaluate(probe, val_goal, val_motion))]
    best = history[0]
    best_state = copy.deepcopy(probe.state_dict())

    def score(row):
        return row["goal_mean_deg"] + row["motion_mean_deg"]

    for epoch in range(1, args.epochs + 1):
        probe.train()
        order = torch.randperm(len(train_goal[0]), device=args.device)
        for goal_idx in order.split(args.batch_size):
            temporal_idx = torch.randint(len(train_motion[0]), (max(1, len(goal_idx) // 2),), device=args.device)
            left, right, target = (
                torch.cat((a[goal_idx], b[temporal_idx])) for a, b in zip(train_goal, train_motion)
            )
            pred6 = probe(left, right)
            loss = F.mse_loss(pred6, matrix_to_rot6d(target)) + F.mse_loss(rot6d_to_matrix(pred6), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
        probe.eval()
        row = dict(epoch=epoch, **evaluate(probe, val_goal, val_motion))
        history.append(row)
        if score(row) < score(best):
            best = row
            best_state = copy.deepcopy(probe.state_dict())
        print(json.dumps(row, allow_nan=False), flush=True)
    probe.load_state_dict(best_state)
    probe.requires_grad_(False)
    probe.eval()
    return history, best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cache", type=Path, help="Reuse saved live_pairs.pt from this exact deployment checkpoint.")
    ap.add_argument("--worlds", type=int, default=96)
    ap.add_argument("--steps", type=int, default=280)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--seed", type=int, default=734)
    ap.add_argument("--min-goal-deg", type=float, default=25.0)
    ap.add_argument("--max-goal-deg", type=float, default=150.0)
    ap.add_argument("--full-so3-prob", type=float, default=0.15)
    ap.add_argument("--tol-rad", type=float, default=0.25)
    ap.add_argument("--timeout-s", type=float, default=8.0)
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = ap.parse_args()
    if args.steps < 4 or args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        ap.error("Need --steps >= 4, positive --epochs, --batch-size and --lr.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("actor_live_readout.pt", "fit.json", "live_pairs.pt"):
        if (args.out / name).exists():
            raise FileExistsError(f"Choose a fresh output directory. Existing file: {args.out / name}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    digest = hashlib.sha256(args.ckpt.read_bytes()).hexdigest()
    policy, ckpt = MultiObjImageGoalInference.from_checkpoint(args.ckpt, num_envs=args.worlds, device=args.device)
    if args.cache:
        cache = torch.load(args.cache, map_location="cpu", weights_only=True)
        if cache.get("source_sha256") != digest:
            raise ValueError("Cached visual features came from another checkpoint.")
    else:
        cache = collect(args, policy, ckpt)
        cache["source_sha256"] = digest
        cache["rollout_config"] = {k: v for k, v in vars(args).items() if k not in ("ckpt", "out", "cache")}
        torch.save(cache, args.out / "live_pairs.pt")
    history, best = fit(args, policy, cache)
    # Carry over every other deployed parameter, including encoder, normalization and command map.
    state = ckpt["actor"]["state_dict"]
    for key, val in policy.actor.rel_readout.state_dict().items():
        state["rel_readout." + key] = val.detach().cpu()
    ckpt["live_readout_fit"] = {"source_sha256": digest, "epoch": best["epoch"]}
    torch.save(ckpt, args.out / "actor_live_readout.pt")
    result = dict(source=str(args.ckpt.resolve()), source_sha256=digest, best_epoch=best["epoch"],
                  train_worlds=int((~cache["is_val"]).sum()), validation_worlds=int(cache["is_val"].sum()),
                  rollout_config=cache.get("rollout_config"), learning_rate=args.lr, batch_size=args.batch_size,
                  selection="min held-out goal_mean_deg + motion_mean_deg, including epoch 0", history=history)
    (args.out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"best": best, "baseline": history[0]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
