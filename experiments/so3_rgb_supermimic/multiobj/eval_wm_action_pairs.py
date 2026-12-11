"""Compare predicted and simulated goal progress for actions forked from matched contact states."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch

from eval_multiobj_wm_horizon import load_physics
from in_hand_rotation_mjlab.world_model import record
from multiobj.multiobj_env import build_multiobj_rgb_env
from multiobj.train_multiobj_supermimic import build_arg_parser
from pure_yaw_dr import PURE_YAW_DR_DEFAULTS
from so3_rgb_task import matrix_to_quat, rot6d_to_matrix, state_quat_to_rot6d, state_slices_rot6d
from so3_task import geodesic_error, sample_so3_goals


def make_actions(args, nj, dt):
    """Fixed open-loop control roll-in, then equal and opposite perturbations of one finger."""
    generator = torch.Generator().manual_seed(args.seed + 817)
    length = args.rollin + max(args.horizons)
    if args.replay:
        data = torch.load(args.replay, map_location="cpu", weights_only=True)
        if data["action"].shape[0] < length or data["action"].shape[-1] != nj:
            raise ValueError("Replay actions do not match the requested roll-in and joint dimensions")
        # Choose within-episode action sequences. Preserve the grouped evaluator's world order.
        good = ~data["done"].unfold(0, length, 1).any(-1)
        base = torch.empty(length, args.worlds, nj)
        for e in range(args.worlds):
            source = e % data["action"].shape[1]
            valid = good[:, source].nonzero().flatten()
            if not len(valid):
                raise ValueError(f"Replay world {source} has no continuous {length}-step sequence")
            start = int(valid[torch.randint(len(valid), (1,), generator=generator)])
            base[:, e] = data["action"][start:start + length, source]
        source = "recorded policy action sequences"
    else:
        phase = 2 * math.pi * torch.rand(args.worlds, nj, generator=generator)
        freq = 0.6 + 0.8 * torch.rand(args.worlds, 1, generator=generator)
        t = torch.arange(length)[:, None, None] * dt
        base = 0.32 * torch.sin(2 * math.pi * t * freq + phase)
        source = "smooth exploratory actions"
    groups = [range(0, 5), range(5, 9), range(9, 13), range(13, 17), range(17, 21)]
    if nj != 21:
        raise ValueError("This diagnostic uses the 21-joint Revo3 U21 finger order")
    choices = torch.randint(len(groups), (args.worlds,), generator=generator)
    delta = torch.zeros_like(base[args.rollin:])
    for i, joints in enumerate(groups):
        # A coherent change to the chosen finger's flexion joints. Leave base abduction alone.
        flex = list(joints)[-3:]
        delta[:args.pulse_steps, :, flex] = (choices == i)[None, :, None] * args.amplitude
    rollin = base[:args.rollin].to(args.device)
    continuation = base[args.rollin:]
    return rollin, [(continuation + s * delta).clamp(-1, 1).to(args.device) for s in (1, -1)], source


def contact_counts(env, randomizer):
    """Per-world hand geom counts for contacts on the object at the branch point."""
    data = env.sim.data
    n = int(data.nacon[0].item())
    pairs = data.contact.geom[:n].long()
    world = data.contact.worldid[:n].long()
    a, b = pairs.T
    other = torch.where(a == randomizer.coll_gid, b, a)
    hand = env.scene["robot"].indexing.geom_ids.long()
    valid = ((a == randomizer.coll_gid) | (b == randomizer.coll_gid)) & torch.isin(other, hand)
    valid &= data.contact.dist[:n] <= 1.e-4
    ngeom = env.sim.mj_model.ngeom
    return torch.bincount(world[valid] * ngeom + other[valid], minlength=env.num_envs * ngeom).view(env.num_envs, ngeom)


def branch_fingerprint(env, layout, randomizer, full_ctx):
    actuator = env.scene["robot"].actuators[0]
    buf = {
        "qpos": env.sim.data.qpos[:], "qvel": env.sim.data.qvel[:],
        "solver": env.sim.data.qacc_warmstart[:], "ctrl": env.sim.data.ctrl[:],
        "target": layout.term._target, "prev_target": layout.term._prev_target,
        "delay_ring": actuator._history, "ticks": actuator._ticks,
        "reset_pos": actuator._reset_pos, "lag": actuator.lag_substeps,
        "ctx": full_ctx, "obj_xi": randomizer.obj_xi,
        "object_id": randomizer.obj_idx, "material": randomizer.mat_idx,
        "hand_contacts": contact_counts(env, randomizer),
        "episode_step": env.episode_length_buf,
    }
    for name in ("_ema_action", "_processed_actions"):
        if hasattr(layout.term, name):
            buf[name] = getattr(layout.term, name)
    return {key: value.detach().reshape(env.num_envs, -1).cpu().clone() for key, value in buf.items()}


def matching_worlds(first, second):
    # Separately bound MuJoCo solver warmth, physical state, and randomized parameters.
    tolerance = {"qpos": (1e-5, 0.), "qvel": (1e-3, 1e-5), "solver": (0.05, 1e-4),
                 "ctrl": (1e-5, 0.), "delay_ring": (1e-5, 0.), "reset_pos": (1e-5, 0.),
                 "target": (1e-5, 0.), "prev_target": (1e-5, 0.),
                 "_processed_actions": (1e-5, 0.), "_ema_action": (1e-5, 0.)}
    if first.keys() != second.keys():
        raise ValueError("Branches have different simulator state fields")
    ok = torch.ones(len(first["qpos"]), dtype=torch.bool)
    unmatched = {}
    for key, a in first.items():
        b = second[key]
        atol, rtol = tolerance.get(key, (0., 0.))
        same = torch.isclose(a, b, rtol=rtol, atol=atol).all(dim=1)
        unmatched[key] = int((~same).sum())
        ok &= same
    return ok, unmatched


def capture_step(capture, observed, rec, nj, alive, done, timed_out, cube_fell):
    """Recover the physical terminal state before converting to the model representation."""
    terminal = alive & done
    if terminal.any():
        required = terminal.nonzero().flatten()
        if (rec.ids is None or rec.rows is None or rec.rows.shape != (rec.ids.numel(), observed.shape[-1])
                or not torch.isin(required, rec.ids).all()):
            raise RuntimeError("Missing pre-reset state for a live branch terminal transition")
        observed = observed.clone()
        observed[rec.ids] = rec.rows
    next_state = state_quat_to_rot6d(observed, nj=nj)
    capture["next_state"].append(next_state.masked_fill(~alive[:, None], 0.).cpu())
    for key, mask in (("step_valid", alive), ("alive", alive & ~done), ("drop", terminal & ~timed_out),
                      ("time_out", terminal & timed_out), ("cube_fell", terminal & cube_fell)):
        capture[key].append(mask.cpu().clone())


@torch.inference_mode()
def run_branch(args, env_args, rollin, actions, model, cmap, ckpt, goal=None, capture=None):
    from upstream_env import context_full

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    with ExitStack() as stack:
        env, vec, layout, rec, _, _, _, objects, _ = build_multiobj_rgb_env(
            env_args, args.out.parent / "sim", stack, device=device, split=args.split,
            grouped_per_env=True, enable_camera=False,
        )
        if layout.nj != model.nj or not math.isclose(env.step_dt, model.dt, abs_tol=1e-7):
            raise ValueError("Simulator control dimensions/time step differ from the model")
        env.episode_length_buf.zero_()
        survived = torch.ones(args.worlds, dtype=torch.bool, device=device)
        for action in rollin:
            rec.clear()
            _, _, done, _ = vec.step(action)
            survived &= ~done.bool()
        full_ctx, names = context_full(env)
        fingerprint = branch_fingerprint(env, layout, objects, full_ctx)
        columns = [names.index(name) for name in ckpt["cnames"]]
        raw = torch.cat((full_ctx[:, columns], objects.obj_xi), dim=-1)
        ctx = (raw - ckpt["c_mu"].to(device)) / ckpt["c_sd"].to(device)
        bias = torch.zeros(args.worlds, layout.nj, device=device)
        for i, joint in enumerate(layout.term.target_ids.tolist()):
            name = f"encoder_bias[{joint}]"
            if name in ckpt["cnames"]:
                bias[:, i] = raw[:, ckpt["cnames"].index(name)]
        state = record.read_state(env, layout)
        quat = slice(3 * layout.nj + 3, 3 * layout.nj + 7)
        if goal is None:
            goal = sample_so3_goals(state[:, quat], math.pi, math.radians(55.), device=device,
                                    generator=torch.Generator(device=device).manual_seed(args.seed + 101))
        goal = goal.to(device)
        err0 = geodesic_error(state[:, quat], goal)
        pred = state_quat_to_rot6d(state, nj=layout.nj)
        if capture is not None:
            capture.update(start_state=pred.cpu().clone(), ctx=raw.cpu().clone(),
                           encoder_bias=bias.cpu().clone(), context_full_names=list(names),
                           target_ids=layout.term.target_ids.tolist(),
                           pool_names=[o.name for o in objects.pool])
            for key in ("next_state", "step_valid", "alive", "drop", "time_out", "cube_fell"):
                capture[key] = []
        alive = torch.ones_like(survived)
        fallen = torch.zeros_like(survived)
        terminated = torch.zeros_like(survived)
        timeout = torch.zeros_like(survived)
        survival = torch.ones_like(err0)
        endpoints = {}
        if "cube_fell" not in env.termination_manager.active_terms:
            raise ValueError("Physical fall termination is absent in this simulator configuration")
        for h, action in enumerate(actions, start=1):
            pred, term_logit = model.step(pred, action, ctx, cmap, bias=bias)
            survival *= 1. - term_logit.sigmoid()
            rec.clear()
            _, _, done, _ = vec.step(action)
            done = done.bool()
            timed_out = env.reset_time_outs.bool()
            cube_fell = env.termination_manager.get_term("cube_fell").bool()
            if capture is not None:
                capture_step(capture, record.read_state(env, layout), rec, layout.nj,
                             alive, done, timed_out, cube_fell)
            fallen |= alive & done & cube_fell
            terminated |= alive & done & ~timed_out
            timeout |= alive & done & timed_out
            alive &= ~done
            if h in args.horizons:
                true_q = record.read_state(env, layout)[:, quat]
                predicted_q = matrix_to_quat(rot6d_to_matrix(pred[:, model.sl.or6]))
                endpoints[h] = {
                    "live": alive.cpu().clone(), "fall": fallen.cpu().clone(),
                    "term": terminated.cpu().clone(), "timeout": timeout.cpu().clone(),
                    "true": (err0 - geodesic_error(true_q, goal)).rad2deg().cpu(),
                    "pred": (err0 - geodesic_error(predicted_q, goal)).rad2deg().cpu(),
                    "risk": (1. - survival).cpu(),
                }
        return fingerprint, survived.cpu(), endpoints, goal.cpu()


def save_branch_data(path, captures, fingerprints, valid, actions, goal, model, ckpt, args, report):
    """Keep only matched, contacted worlds that reached the branch point in both simulations."""
    a, b = captures
    for key in ("ctx", "encoder_bias"):
        if not torch.equal(a[key][valid], b[key][valid]):
            raise ValueError(f"Accepted branch starts disagree in {key}")
    for key in ("target_ids", "context_full_names", "pool_names"):
        if a[key] != b[key]:
            raise ValueError(f"Branches use different {key}")
    sl = state_slices_rot6d(model.nj)
    state_fields = {"joint_pos": sl.jq, "joint_vel": sl.jv, "joint_target": sl.cmd,
                    "object_pos": sl.oq, "object_rot6d": sl.or6, "object_linvel": sl.ov, "object_angvel": sl.ow}
    obj_columns = ["bbox_x", "bbox_y", "bbox_z", "mass", "Ixx_x1e4", "Iyy_x1e4", "Izz_x1e4",
                   "friction", "sphericity", "flatness", "elongation", "volume_cbrt"]
    data = {
        "meta": {
            "schema_version": 1, "checkpoint": str(args.wm.resolve()), "update": ckpt.get("update"),
            "seed": args.seed, "split": args.split, "dt_seconds": model.dt, "joint_count": model.nj,
            "state_dim": sl.dim, "state_frame": "hand base", "goal_format": "wxyz in hand base",
            "state_columns": {name: [s.start, s.stop] for name, s in state_fields.items()},
            "context_names": list(ckpt["cnames"]),
            "context_columns": list(ckpt["cnames"]) + obj_columns, "context_normalized": False,
            "context_full_columns": a["context_full_names"], "target_ids": a["target_ids"],
            "object_pool_names": a["pool_names"], "branches": ["positive_finger_pulse", "negative_finger_pulse"],
            "step_axes": ["branch", "accepted_world", "step"],
            "step_valid": "alive before action, including terminal transition",
            "alive": "alive after action", "drop": "non-timeout termination",
            "time_out": "timeout termination", "cube_fell": "physical cube_fell term at termination",
            "next_state": "true state including pre-reset terminal, zero after first terminal",
            "action": "normalized delta joint command, proposed only where step_valid is false",
            "evaluation": report,
        },
        "world_ids": valid.nonzero().flatten(), "goal": goal[valid], "ctx": a["ctx"][valid],
        "encoder_bias": a["encoder_bias"][valid],
        "object_id": fingerprints[0]["object_id"][valid].flatten(),
        "material_id": fingerprints[0]["material"][valid].flatten(), "obj_xi": fingerprints[0]["obj_xi"][valid],
        "start_state": torch.stack([branch["start_state"][valid] for branch in captures]),
        "action": torch.stack([commands.cpu().transpose(0, 1)[valid] for commands in actions]),
        "start_fingerprint": {k: torch.stack([fp[k][valid] for fp in fingerprints]) for k in fingerprints[0]},
    }
    for key in ("next_state", "step_valid", "alive", "drop", "time_out", "cube_fell"):
        data[key] = torch.stack([torch.stack(branch[key], dim=1)[valid] for branch in captures])
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / "branches.pt"
        torch.save(data, staged)
        os.replace(staged, path)


def evaluate_pairs(a, b, matched, margin_deg):
    alive = matched & a["live"] & b["live"]
    actual = a["true"] - b["true"]
    estimated = a["pred"] - b["pred"]
    directional = alive & (actual.abs() >= margin_deg)
    ended_a, ended_b = a["term"], b["term"]
    unequal = matched & (ended_a != ended_b) & ~a["timeout"] & ~b["timeout"]
    pa, pb = a["risk"], b["risk"]
    def mean(x, mask):
        return x[mask].double().mean().item() if mask.any() else None
    return {
        "matched_starts": int(matched.sum()), "both_survive": int(alive.sum()),
        "progress_margin_deg": margin_deg, "distinguishable_pairs": int(directional.sum()),
        "pairwise_progress_sign_agreement": mean(estimated.sign() == actual.sign(), directional),
        "progress_difference_mae_deg": mean((actual - estimated).abs(), alive),
        "actual_absolute_progress_difference_deg": mean(actual.abs(), alive),
        "predicted_absolute_progress_difference_deg": mean(estimated.abs(), alive),
        "a_physical_falls": int((matched & a["fall"]).sum()), "b_physical_falls": int((matched & b["fall"]).sum()),
        "a_non_timeout_terminations": int((matched & ended_a).sum()), "b_non_timeout_terminations": int((matched & ended_b).sum()),
        "a_timeouts": int((matched & a["timeout"]).sum()), "b_timeouts": int((matched & b["timeout"]).sum()),
        "unequal_non_timeout_outcomes": int(unequal.sum()),
        "correctly_ranked_termination_risk_fraction": mean((pa - pb).sign() == (ended_a.int() - ended_b.int()), unequal),
    }


def main():
    import warp as wp
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wm", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--replay", type=Path, help="Optional action sequences recorded by eval_multiobj_wm_horizon.")
    ap.add_argument("--save-branches", type=Path, help="Save paired simulator transitions for accepted contact starts.")
    ap.add_argument("--worlds", type=int, default=96)
    ap.add_argument("--rollin", type=int, default=12)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--pulse-steps", type=int, default=4)
    ap.add_argument("--amplitude", type=float, default=0.40)
    ap.add_argument("--margin-deg", type=float, default=1.)
    ap.add_argument("--split", choices=["train", "ood", "all"], default="train")
    ap.add_argument("--seed", type=int, default=12046)
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = ap.parse_args()
    if args.save_branches and args.save_branches.resolve() in {p.resolve() for p in (args.out, args.wm, args.replay) if p}:
        ap.error("--save-branches requires a separate output path")
    if min(args.worlds, args.rollin, args.pulse_steps, *args.horizons) < 1 or not 0 < args.amplitude <= 1 or args.margin_deg <= 0:
        ap.error("Positive world count, horizons, roll-in, pulse length and margin required; amplitude is in (0, 1].")
    wp.config.kernel_cache_dir = os.environ.get("WARP_CACHE_PATH", "/tmp/warp_cache")
    wp.set_device(args.device)
    model, cmap, ckpt = load_physics(args.wm, args.device)
    env_args = build_arg_parser().parse_args([])
    for key, value in PURE_YAW_DR_DEFAULTS.items():
        setattr(env_args, key, value)
    env_args.envs, env_args.seed = args.worlds, args.seed
    env_args.zero_bias_start_scale = 1.0
    env_args.delta_max_rad = float(ckpt["meta"]["delta_max"][0])
    env_args.episode_seconds = max(20., (args.rollin + max(args.horizons) + 2) * model.dt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rollin, actions, source = make_actions(args, model.nj, model.dt)
    captures = [{}, {}] if args.save_branches else [None, None]
    one, alive1, ep1, goal = run_branch(args, env_args, rollin, actions[0], model, cmap, ckpt, capture=captures[0])
    two, alive2, ep2, _ = run_branch(args, env_args, rollin, actions[1], model, cmap, ckpt, goal=goal, capture=captures[1])
    match, failures = matching_worlds(one, two)
    in_contact = one["hand_contacts"].sum(-1) > 0
    valid = match & alive1 & alive2 & in_contact
    report = {
        "world_model": str(args.wm), "update": ckpt.get("update"), "seed": args.seed,
        "worlds": args.worlds, "split": args.split, "rollin_steps": args.rollin,
        "action_source": source, "replay": str(args.replay) if args.replay else None,
        "pulse_steps": args.pulse_steps, "amplitude": args.amplitude,
        "starts_matching": int(match.sum()), "rollin_surviving_both": int((alive1 & alive2).sum()),
        "hand_contact_branch_a": int(in_contact.sum()), "accepted_starts": int(valid.sum()),
        "mismatched_fields": failures, "per_object_accepted_starts": {
            str(int(obj)): int((valid & (one["object_id"].flatten() == obj)).sum())
            for obj in one["object_id"].unique()
        },
        "horizons": {str(h): evaluate_pairs(ep1[h], ep2[h], valid, args.margin_deg) for h in sorted(set(args.horizons))},
    }
    result = json.dumps(report, indent=2, allow_nan=False)
    args.out.write_text(result + "\n")
    print(result)
    if not valid.any():
        raise SystemExit("No verified matched contact starts; action ranking is unmeasured.")
    if args.save_branches:
        save_branch_data(args.save_branches, captures, (one, two), valid, actions, goal, model, ckpt, args, report)


if __name__ == "__main__":
    main()
