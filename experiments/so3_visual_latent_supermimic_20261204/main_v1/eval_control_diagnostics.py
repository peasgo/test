"""Paired four-step action ranking and opposite-goal closed loops for the visual latent baseline."""
import argparse
from collections import deque
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch
import warp as wp

from latent import LatentModel, Observation, VisualActor
from train_revo3 import angle_cosine

ROOT = Path(__file__).resolve().parents[3]
LEGACY = ROOT / "experiments/so3_rgb_supermimic"
sys.path[:0] = [str(LEGACY), str(LEGACY / "multiobj")]
import so3_rgb_task as task
from eval_wm_action_pairs import contact_counts, matching_worlds
from in_hand_rotation_mjlab.world_model import record
from multiobj.multiobj_env import _resolve_mj_id
from train_so3_rgb_supermimic import build_arg_parser
from upstream_env import context_full
import mujoco


def error_deg(orientation, goal):
    return angle_cosine(task.rot6d_to_matrix, orientation, goal).acos().rad2deg()


def fingerprint(env, layout):
    data = env.sim.data
    actuator = env.scene["robot"].actuators[0]
    geom = _resolve_mj_id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    fields = dict(qpos=data.qpos[:], qvel=data.qvel[:], solver=data.qacc_warmstart[:],
                  ctrl=data.ctrl[:], target=layout.term._target, prev_target=layout.term._prev_target,
                  ctx=context_full(env)[0], hand_contacts=contact_counts(env, SimpleNamespace(coll_gid=geom)),
                  episode_step=env.episode_length_buf)
    for name in ("_history", "_ticks", "lag_substeps", "_reset_pos", "current", "_goal", "_clock", "_tick_now"):
        value = getattr(actuator, name, None)
        if isinstance(value, torch.Tensor) and value.shape[:1] == (env.num_envs,):
            fields[{"_history": "delay_ring", "_reset_pos": "reset_pos"}.get(name, name)] = value
    for name in ("_ema_action", "_processed_actions"):
        if hasattr(layout.term, name):
            fields[name] = getattr(layout.term, name)
    return {k: v.reshape(env.num_envs, -1).detach().cpu().clone() for k, v in fields.items()}


def signed_angle(rotation, initial, axis):
    relative = task.matrix_to_quat(rotation @ initial.transpose(-1, -2))
    relative = torch.where(relative[:, :1] < 0, -relative, relative)
    xyz = relative[:, 1:]
    norm = xyz.norm(dim=1)
    return (2 * torch.atan2(norm, relative[:, 0]) * (axis * xyz).sum(1) / norm.clamp_min(1.e-8)).rad2deg()


def obs_history(env, state, neutral, sl, history, index, noise):
    rgb = task.read_d405_rgb_float(env, out_hw=(96, 128), depth_mask_max_m=0.25)
    proprio = task.proprio_from_raw(state[:, sl.jq], state[:, sl.cmd], neutral, noise_std=noise)
    history.append((rgb.clamp(0, 1).mul(255).round().to(torch.uint8), proprio,
                    torch.full((env.num_envs,), index == 0, device=state.device, dtype=torch.bool)))
    items = [history[0]] * (4 - len(history)) + list(history)
    return tuple(torch.stack(tensors, dim=1) for tensors in zip(*items))


def step(vec, env, layout, recorder, action):
    recorder.clear()
    _, _, done, _ = vec.step(action)
    done = done.flatten().bool()
    raw = record.read_state(env, layout)
    if done.any():
        ids = done.nonzero().flatten()
        if recorder.ids is None or not torch.isin(ids, recorder.ids).all():
            raise ValueError("Missing terminal simulator state")
        raw[recorder.ids] = recorder.rows
    return task.state_quat_to_rot6d(raw, nj=layout.nj), done


@torch.inference_mode()
def run_arm(opts, seed, mode, sign, directory, model, actor, reference=None):
    n = opts.envs
    torch.manual_seed(seed)
    simargs = build_arg_parser().parse_args([
        "train", "--envs", str(n), "--seed", str(seed), "--img-height", "96", "--img-width", "128",
        "--episode-seconds", "6", "--self-contact-weight", "0", "--d405-pos-jitter-mm", "0",
        "--d405-rot-jitter-deg", "0"])
    directory.mkdir()
    with ExitStack() as stack:
        stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))))
        env, vec, layout, rec, *_ = task.build_so3_rgb_env(simargs, directory, stack, device="cuda:0")
        env.episode_length_buf.zero_()
        neutral = env.scene["robot"].data.default_joint_pos[0, layout.term.target_ids]
        state = task.state_quat_to_rot6d(record.read_state(env, layout), nj=layout.nj)
        device = state.device
        sl = task.state_slices_rot6d(layout.nj)
        history = deque(maxlen=4)
        alive = torch.ones(n, device=device, dtype=torch.bool)
        warmup = 4 if mode == "rank_rollin" else 0
        for t in range(warmup):
            obs_history(env, state, neutral, sl, history, t, simargs.obs_noise)
            state, done = step(vec, env, layout, rec, torch.zeros_like(state[:, sl.jq]))
            alive &= ~done
        history_inputs = obs_history(env, state, neutral, sl, history, warmup, simargs.obs_noise)
        fp = fingerprint(env, layout)
        # In the settled-contact probe, feed the same saved observation to both arms.
        # This fixes the model input without modifying either simulator's physical state.
        if reference is not None:
            history_inputs = tuple(value.to(device) for value in reference["history"])
        # An exact per-world check on every pixel of the four input frames.
        rgb_digest = [list(hashlib.sha256(x.tobytes()).digest()) for x in history_inputs[0].cpu().numpy()]
        fp.update(rgb_sha256=torch.tensor(rgb_digest), proprio=history_inputs[1].flatten(1).cpu(),
                  reset=history_inputs[2].cpu())
        initial = task.rot6d_to_matrix(state[:, sl.or6])
        ids = torch.arange(n, device=device)
        generator = torch.Generator(device=device).manual_seed(seed + 101)
        if mode.startswith("rank"):
            axis = torch.nn.functional.normalize(torch.randn(n, 3, generator=generator, device=device), dim=1)
            theta = (25 + 30 * torch.rand(n, 1, generator=generator, device=device)).deg2rad()
        else:
            axis = torch.eye(3, device=device)[(ids + seed) % 3]
            theta = math.radians(30) * sign
        goal = task.matrix_to_rot6d(task.so3_exp(axis * theta) @ initial)
        if reference is not None:
            goal = reference["goal"].to(device)
        shared = None
        if mode == "rank_rollin" and sign == 1:
            shared = {"history": tuple(v.cpu() for v in history_inputs), "goal": goal.cpu()}
        start_error = error_deg(state[:, sl.or6], goal)
        first_action = actor(Observation(*history_inputs, goal))
        values = dict(survived_prefix=alive.clone(), start_error=start_error, first_action=first_action, axis=axis)
        if mode.startswith("rank"):
            # Every eighth environment repeats an identical action in both arms.
            null = ids % 8 == 0
            perturb = 0.18 * torch.randn(first_action.shape, generator=generator, device=device)
            perturb[null] = 0
            action = (first_action + sign * perturb).clamp(-1, 1)
            latent = model.encoder(*history_inputs)[:, -1]
            for _ in range(4):
                latent, _ = model.step(latent, action)
                state, done = step(vec, env, layout, rec, action)
                alive &= ~done
            values.update(live=alive, null=null, goal=goal, action=action,
                          sim_error=error_deg(state[:, sl.or6], goal),
                          model_error=error_deg(model.physical(latent)[:, sl.or6], goal))
        else:
            best_error = start_error.clone()
            last_error = start_error.clone()
            last_signed = torch.zeros_like(start_error)
            hit = torch.zeros_like(alive)
            drop = torch.zeros_like(alive)
            hold = torch.zeros_like(ids)
            action = first_action
            for t in range(1, math.ceil(6 / env.step_dt) + 3):
                state, done = step(vec, env, layout, rec, action)
                bad = done & ~env.reset_time_outs.flatten().bool()
                err = error_deg(state[:, sl.or6], goal)
                hold = torch.where((err <= math.degrees(0.25)) & ~bad, hold + 1, 0)
                hit |= alive & (hold >= 2)
                drop |= alive & bad
                best_error = torch.where(alive & ~bad, torch.minimum(best_error, err), best_error)
                last_error = torch.where(alive, err, last_error)
                last_signed = torch.where(alive, signed_angle(task.rot6d_to_matrix(state[:, sl.or6]), initial, axis), last_signed)
                alive &= ~(done | hit)
                if not alive.any():
                    break
                inputs = obs_history(env, state, neutral, sl, history, t, simargs.obs_noise)
                action = actor(Observation(*inputs, goal))
            if alive.any():
                raise RuntimeError("Incomplete evaluation episodes")
            values.update(hit=hit, drop=drop, signed=last_signed, final_error=last_error, best_error=best_error)
        return fp, {k: v.cpu().numpy().copy() for k, v in values.items()}, shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2041, 2042])
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one GPU")
    args.out.mkdir(parents=True, exist_ok=False)
    wp.set_device("cuda:0")
    train = Path(__file__).resolve().parent.parent / "runs/single_gpu_main_v1/train"
    checkpoint = torch.load(train / "latest.pt", map_location="cuda:0", weights_only=True)
    model = LatentModel(42, 21, 78).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    rank_actor, _ = VisualActor.from_file(train / "actor_01200.pt", "cuda:0")
    for name, value in rank_actor.encoder.state_dict().items():
        assert torch.equal(model.encoder.state_dict()[name], value)
    for name, value in rank_actor.action_head.state_dict().items():
        assert torch.equal(checkpoint["policy"]["actor." + name], value)
    goal_actor, _ = VisualActor.from_file(train / "actor_00400.pt", "cuda:0")
    for seed in args.seeds:
        for mode, actor in [("rank", rank_actor), ("rank_rollin", rank_actor), ("goal", goal_actor)]:
            fp_pos, pos, shared = run_arm(args, seed, mode, 1, args.out / f"{seed}_{mode}_1", model, actor)
            fp_neg, neg, _ = run_arm(args, seed, mode, -1, args.out / f"{seed}_{mode}_-1", model, actor, shared)
            matched, mismatch = matching_worlds(fp_pos, fp_neg)
            exact = torch.stack([torch.eq(value, fp_neg[k]).all(1) for k, value in fp_pos.items()]).all(0)
            if mode != "rank_rollin":
                matched &= exact
            data = dict(matched=matched.numpy(), exact_start=exact.numpy(), contact=fp_pos["hand_contacts"].sum(-1).numpy() > 0)
            for label, arm in [("plus", pos), ("minus", neg)]:
                data.update({label + "_" + k: v for k, v in arm.items()})
            np.savez_compressed(args.out / f"{mode}_{seed}.npz", **data)
            (args.out / f"match_{mode}_{seed}.json").write_text(json.dumps(mismatch, indent=2))
            print(f"PAIRED {seed} {mode} matches={int(matched.sum())}/{args.envs} {mismatch}", flush=True)


if __name__ == "__main__":
    main()
