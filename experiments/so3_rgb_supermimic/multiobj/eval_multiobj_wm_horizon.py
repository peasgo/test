"""Evaluate free-running physics predictions against recorded simulator actions."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from eval_multiobj_supermimic import evaluate_checkpoint
from in_hand_rotation_mjlab.world_model.model import CommandMap
from so3_rgb_task import (
    SO3WorldModel, matrix_to_quat, rot6d_to_matrix, state_quat_to_rot6d,
)
from so3_task import geodesic_error


class TransitionRecorder:
    """Capture pre-reset context and the evaluator's recovered terminal states."""

    def __init__(self, context_names):
        self.context_names = list(context_names)
        self.columns = None
        self.target_ids = None
        self.context = None
        self.refresh_context = True
        self.rows = {k: [] for k in ("state", "action", "goal", "ctx", "next_state", "done", "drop")}

    def before_step(self, env, layout, randomizer, state, action, goal):
        if self.refresh_context:
            from upstream_env import context_full

            env_ctx, names = context_full(env)
            if self.columns is None:
                self.target_ids = layout.term.target_ids.tolist()
                missing = set(self.context_names).difference(names)
                if missing:
                    raise ValueError(f"Evaluation environment lacks WM context columns {sorted(missing)}")
                self.columns = [names.index(name) for name in self.context_names]
            self.context = torch.cat((env_ctx[:, self.columns], randomizer.obj_xi), dim=-1)
        self.rows["ctx"].append(self.context)
        self.rows["state"].append(state_quat_to_rot6d(state, nj=layout.nj))
        self.rows["action"].append(action.clone())
        self.rows["goal"].append(goal.clone())

    def after_step(self, terminal_state, done, timed_out):
        nj = self.rows["action"][-1].shape[-1]
        self.rows["next_state"].append(state_quat_to_rot6d(terminal_state, nj=nj))
        self.rows["done"].append(done.clone())
        self.rows["drop"].append(done & ~timed_out)
        self.refresh_context = bool(done.any().item())

    def finish(self):
        return {key: torch.stack(values).cpu() for key, values in self.rows.items()}


def load_physics(checkpoint, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload["wm"]
    meta = payload["meta"]

    def widths(prefix):
        # Sequential MLPs contain both Linear and LayerNorm weights.
        keys = [key for key, value in state.items()
                if key.startswith(prefix + ".") and key.endswith(".weight") and value.ndim == 2]
        keys.sort(key=lambda key: int(key.split(".")[1]))
        return tuple(state[key].shape[0] for key in keys[:-1])

    use_film = "in_proj.0.weight" in state
    if use_film:
        blocks = sum(key.startswith("res_norms.") and key.endswith(".weight") for key in state)
        hidden = (state["in_proj.0.weight"].shape[0],) * blocks
    else:
        hidden = widths("net")
    model = SO3WorldModel(
        nj=meta["nj"], dc=payload["c_mu"].numel(), hidden=hidden,
        term_hidden=widths("term_net"), dt=meta["step_dt"], film_cond=use_film,
    )
    if 'wm_contact_angular_residual' in payload:
        from multiobj.s9_contact_angular_residual import ContactAngularResidual
        model.contact_angular_residual = ContactAngularResidual(model.in_dim, model.sl, model.dt,
                                                               payload['c_mu'], payload['c_sd'],
                                                               payload['wm_contact_angular_residual'])
    model.to(device).eval()
    model.load_state_dict(state)
    return model, CommandMap(meta).to(device), payload


def average_ranks(values):
    order = torch.argsort(values)
    _, counts = torch.unique_consecutive(values[order], return_counts=True)
    ends = counts.cumsum(0).double()
    tied = ends - (counts.double() - 1.0) / 2.0
    out = torch.empty_like(values, dtype=torch.float64)
    out[order] = torch.repeat_interleave(tied, counts)
    return out


def summarize(chunks, sign_min_deg):
    if not chunks:
        return {"n_windows": 0}
    values = torch.cat(chunks, dim=0).double()
    finite = torch.isfinite(values).all(dim=-1)
    result = {"n_windows": len(values), "n_nonfinite": int((~finite).sum())}
    values = values[finite]
    if not len(values):
        return result
    angle, pos, real_progress, model_progress, risk, drop = values.T
    moving = real_progress.abs() >= sign_min_deg
    ranked = torch.stack((average_ranks(real_progress), average_ranks(model_progress)))
    result.update(
        rot_mean_deg=angle.mean().item(), rot_p90_deg=angle.quantile(0.9).item(),
        pos_mean_mm=pos.mean().item(), true_progress_mean_deg=real_progress.mean().item(),
        predicted_progress_mean_deg=model_progress.mean().item(),
        progress_mae_deg=(model_progress - real_progress).abs().mean().item(),
        sign_min_deg=sign_min_deg, n_directional=int(moving.sum()),
        progress_sign_agreement=(model_progress[moving].sign() == real_progress[moving].sign()).double().mean().item()
        if moving.any() else None,
        replay_progress_spearman=torch.corrcoef(ranked)[0, 1].item()
        if ranked.shape[1] > 1 and (ranked.std(dim=1) > 0).all() else None,
        endpoint_drops=int(drop.sum()),
        endpoint_drop_brier=(risk - drop).square().mean().item(),
    )
    positive = drop.bool()
    npos = int(positive.sum())
    nneg = len(risk) - npos
    result["endpoint_drop_auc"] = (
        (average_ranks(risk)[positive].sum().item() - npos * (npos + 1) / 2.0) / (npos * nneg)
        if npos and nneg else None
    )
    return result


@torch.inference_mode()
def score(replay, model, cmap, payload, *, horizons, stride, batch_size, sign_min_deg, device):
    names = replay["context_names"]
    expected = list(payload["cnames"])
    ctx_idx = [names.index(name) for name in expected] + list(range(len(names), replay["ctx"].shape[-1]))
    bias_cols = [(expected.index(f"encoder_bias[{j}]"), i) for i, j in enumerate(replay["target_ids"])
                 if f"encoder_bias[{j}]" in expected]
    mu, sd = payload["c_mu"].to(device), payload["c_sd"].to(device)
    sl = model.sl
    T, N = replay["action"].shape[:2]
    end = max(horizons)
    if T < end:
        raise ValueError(f"Replay has {T} steps. The largest requested horizon is {end}.")
    times = torch.arange(0, T - end + 1, stride).repeat_interleave(N)
    envs = torch.arange(N).repeat(len(times) // N)
    chunks = {h: [] for h in horizons}
    for b in range(0, len(times), batch_size):
        t, e = times[b:b + batch_size], envs[b:b + batch_size]
        s = replay["state"][t, e].to(device)
        raw_ctx = replay["ctx"][t, e][:, ctx_idx].to(device)
        ctx = (raw_ctx - mu) / sd
        bias = torch.zeros_like(s[:, sl.jq])
        if bias_cols:
            cols, joints = zip(*bias_cols)
            bias[:, list(joints)] = raw_ctx[:, list(cols)]
        goal = replay["goal"][t, e].to(device)
        initial_error = geodesic_error(matrix_to_quat(rot6d_to_matrix(s[:, sl.or6])), goal)
        active = torch.ones(len(t), dtype=torch.bool, device=device)
        for h in range(1, end + 1):
            j = t + h - 1
            action = replay["action"][j, e].to(device)
            s, term_logit = model.step(s, action, ctx, cmap, bias=bias)
            actual_goal = replay["goal"][j, e].to(device)
            active &= (actual_goal * goal).sum(-1).abs() >= 1.0 - 1e-6
            done, drop = replay["done"][j, e].to(device), replay["drop"][j, e].to(device)
            if h in chunks:
                keep = active & (~done | drop)
                true = replay["next_state"][j, e].to(device)
                q_true = matrix_to_quat(rot6d_to_matrix(true[:, sl.or6]))
                q_pred = matrix_to_quat(rot6d_to_matrix(s[:, sl.or6]))
                values = torch.stack((
                    geodesic_error(q_true, q_pred).rad2deg(),
                    (true[:, sl.oq] - s[:, sl.oq]).norm(dim=-1) * 1000.0,
                    (initial_error - geodesic_error(q_true, goal)).rad2deg(),
                    (initial_error - geodesic_error(q_pred, goal)).rad2deg(),
                    term_logit.sigmoid(), drop.float(),
                ), dim=-1)
                chunks[h].append(values[keep].cpu())
            active &= ~done
    return {str(h): summarize(chunks[h], sign_min_deg) for h in horizons}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wm", type=Path, required=True)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--actor", type=Path, help="Collect fresh trajectories with this visual policy.")
    inputs.add_argument("--replay", type=Path, help="Use a replay file previously saved by this program.")
    ap.add_argument("--save-replay", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda:0", "cpu"), default="cpu")
    ap.add_argument("--split", choices=("train", "ood", "all"), default="ood")
    ap.add_argument("--worlds", type=int, default=24)
    ap.add_argument("--seconds", type=float, default=12.)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--min-goal-deg", type=float, default=45.)
    ap.add_argument("--max-goal-deg", type=float, default=180.)
    ap.add_argument("--full-so3-prob", type=float, default=.15)
    ap.add_argument("--horizons", type=int, nargs="+", default=(1, 4, 8, 16))
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--sign-min-deg", type=float, default=1.)
    ap.add_argument("--skip-admit", action="store_true")
    args = ap.parse_args()
    if min(*args.horizons, args.stride, args.batch_size, args.worlds) <= 0 or args.sign_min_deg <= 0:
        ap.error("Horizons, stride, batch size, worlds and the direction threshold must be positive.")
    if args.replay and args.save_replay:
        ap.error("--save-replay requires fresh collection with --actor.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, cmap, payload = load_physics(args.wm, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.replay:
        replay = torch.load(args.replay, map_location="cpu", weights_only=True)
    else:
        observer = TransitionRecorder(payload["cnames"])
        policy_result = evaluate_checkpoint(
            args.actor, split=args.split, worlds=args.worlds, seconds=args.seconds,
            seed=args.seed, min_goal_deg=args.min_goal_deg, max_goal_deg=args.max_goal_deg,
            full_so3_prob=args.full_so3_prob, device=args.device, out_dir=args.out.parent,
            transition_observer=observer, skip_admit=args.skip_admit,
        )
        replay = observer.finish()
        replay.update(context_names=observer.context_names, target_ids=observer.target_ids,
                      policy_evaluation=policy_result, seed=args.seed)
        if args.save_replay:
            args.save_replay.parent.mkdir(parents=True, exist_ok=True)
            torch.save(replay, args.save_replay)
    result = {
        "world_model": str(args.wm), "model_update": payload.get("update"),
        "replay": str(args.replay or args.save_replay or ""), "seed": replay["seed"],
        "policy_evaluation": replay["policy_evaluation"], "anchor_stride": args.stride,
        "sampling": "Recorded policy actions, fixed initial goal, no resets within windows. "
                    "Non-timeout terminal endpoints count. Rank compares progress across replay windows.",
        "horizons": score(replay, model, cmap, payload, horizons=sorted(set(args.horizons)),
                          stride=args.stride, batch_size=args.batch_size,
                          sign_min_deg=args.sign_min_deg, device=args.device),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
