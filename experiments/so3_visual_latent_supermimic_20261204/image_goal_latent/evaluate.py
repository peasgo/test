"""Paired closed-loop evaluation with opposite image goals on identical multiobject starts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import io
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np
import torch
import warp as wp

# Spawned workers inherit the legacy task path inserted by task_adapter.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_policies import match_initial_conditions

from train import Interaction, build_arg_parser, geodesic_error, pack_image, read_d405_rgbd_4ch, record, unpack_image
from so3_task import axis_angle_quat, quat_conj, quat_mul
from task_adapter import add_environment_profile_args, apply_environment_profile
from task_adapter import GOAL_TOL_RAD, HOLD_STEPS, label as physical_label, matrix_to_quat, matrix_to_rot6d, quat_to_matrix, reset_frame_packet, rot6d_to_matrix, rotation_components


AXIS_LABELS = ("x+", "x-", "y+", "y-", "z+", "z-")


def digests(tensor):
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in tensor.contiguous().cpu().numpy()]


@torch.no_grad()
def rollout(args, cfg, policy, seed, sign):
    torch.manual_seed(seed)
    cfg.seed = seed
    with ExitStack() as stack:
        device = getattr(args, "device", "cuda:0")
        if device == "cuda:0":
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))))
        sim = Interaction(cfg, args.out / f"seed_{seed}_{sign}", stack, policy, None, device=device)
        n = cfg.envs
        device = sim.device
        rng = torch.Generator(device=device).manual_seed(seed + 907)
        axes = torch.nn.functional.normalize(torch.randn(n,3,device=device,generator=rng), dim=1)
        angles = (args.min_goal_deg + (args.max_goal_deg-args.min_goal_deg)*torch.rand(n,device=device,generator=rng)).deg2rad()
        goals = torch.stack([quat_mul(axis_angle_quat(axes, s * angles), sim.initial_q) for s in (1,-1)])
        goal_axis = sign * axes
        dominant = axes.abs().argmax(dim=-1, keepdim=True)
        shown_axis = 2 * dominant.squeeze(-1) + (goal_axis.gather(-1, dominant).squeeze(-1) < 0).long()
        shown_goal = goals[0 if sign == 1 else 1]
        model = sim.env.sim.model
        goal_images = torch.stack([pack_image(sim.renderer.render_goal_rgbd(
            sim.objects.obj_idx, sim.objects.mat_idx, g, model.cam_pos[:,sim.camera], model.cam_quat[:,sim.camera],
            object_rgba=model.geom_rgba[:,sim.objects.vis_gid])) for g in goals])
        optics = args.deployed if args.oracle_direction else policy
        goal_feature = optics.encode_goal(unpack_image(goal_images[0 if sign == 1 else 1]))
        start = sim.raw.clone()
        start_inverse = quat_conj(start[:,66:70])
        object_ids = sim.objects.obj_idx.clone()
        materials = sim.objects.mat_idx.clone()
        initial_errors = torch.stack([geodesic_error(sim.initial_q, g) for g in goals])
        best = initial_errors.clone()
        final = initial_errors.clone()
        max_turn = initial_errors.new_zeros(n)
        max_toward = torch.zeros_like(max_turn)
        max_away = torch.zeros_like(max_turn)
        across_at_best = torch.zeros_like(max_turn)
        hit = torch.zeros_like(best, dtype=torch.bool)
        ever_within = torch.zeros_like(hit)
        hold = torch.zeros_like(best, dtype=torch.int)
        alive = torch.ones(n, device=device, dtype=torch.bool)
        early_end = torch.zeros_like(alive)
        drop_before_hit = torch.zeros_like(alive)
        first_step = torch.zeros(n,device=device,dtype=torch.int)
        shown_index = 0 if sign == 1 else 1
        first_hit_tick = torch.zeros_like(first_step)
        best_tick = torch.zeros_like(first_step)
        dt = sim.env.step_dt
        calibration=[]
        optical_rows=[]
        dynamics_rows=[]
        extra_goals=[]
        if args.angle_calibration:
            calibration_rng=torch.Generator(device=device).manual_seed(seed+3209)
        camera_source=args.s9_reference or args.record_s9_context
        if camera_source:
            from pose_observation import CubePoseCamera, PoseHistory
            from so3_task import goal_obs_from_pose_packet
            from task_adapter import relative_quat
            from in_hand_rotation_mjlab.world_model.policy import Actor
            from upstream_env import JOINTS
            saved=torch.load(camera_source,map_location="cpu",weights_only=True)
            if tuple(saved["joint_names"])!=tuple(JOINTS) or saved["obs_dim"]!=465 or saved["delta_max_rad"]!=.07:
                raise ValueError("Unexpected S9 hand or motor contract")
            if args.s9_reference:
                native_actor=Actor.from_checkpoint(saved).to(device).eval()
            camera=CubePoseCamera(sim.env,sim.layout,saved["cube_pose_camera"],seed+931,disabled=False)
            packets=PoseHistory(sim.robot.data.joint_pos,int(saved["cube_pose_history_frames"]))
            packet=camera.observe()
            if args.s9_reset_frame or args.record_s9_context:
                packet=reset_frame_packet(packet,sim.initial_q)
            if args.s9_reset_frame:
                shown_goal=relative_quat(sim.initial_q,shown_goal)
            packets.push(packet)
            native_obs=sim.vec.get_observations()
        for t in range(1, round(cfg.episode_seconds / dt) + 2):
            if t == 1 or not args.hold_first_frame:
                image = pack_image(read_d405_rgbd_4ch(sim.env, sim.layout, sim.camera, out_hw=(96,128)))
            prop = torch.cat((sim.robot.data.joint_pos_biased[:,sim.jids], sim.robot.data.joint_vel[:,sim.jids], sim.previous), -1)
            frame = unpack_image(image)
            if args.oracle_direction:
                # Diagnostic intervention: replace only the image-pair direction readout.
                reference,sim.hidden = optics.step(frame, prop, goal_feature, sim.hidden)
                if t == 1:
                    visual_direction=optics.actor.comparator(sim.hidden,goal_feature)
                    torch.testing.assert_close(policy.actor.motor_pre(sim.hidden,visual_direction).tanh(),reference,
                                               rtol=1e-4,atol=2e-5)
                current = start[:,66:70] if t == 1 else terminal[:,66:70]
                correction = matrix_to_rot6d(quat_to_matrix(shown_goal) @ quat_to_matrix(current).mT)
                action = policy.actor.motor_pre(sim.hidden, correction).tanh()
            elif args.s9_reference:
                if args.s9_visual_target and (t==1 or args.s9_visual_target=="updated"):
                    # Diagnostic only. The native controller retains its measured joint/pose
                    # history. Substitute a target inferred from the same two visual inputs.
                    _,sim.hidden=policy.step(frame,prop,goal_feature,sim.hidden)
                    correction=rot6d_to_matrix(policy.actor.comparator(sim.hidden,goal_feature))
                    current=start[:,66:70] if t==1 else terminal[:,66:70]
                    measured=quat_to_matrix(relative_quat(sim.initial_q,current))
                    native_goal=matrix_to_quat(correction @ measured)
                target=goal_obs_from_pose_packet(packets.history[:,-1],native_goal if args.s9_visual_target else shown_goal)
                action=native_actor(torch.cat((native_obs["actor"],packets.observation(),target),-1)).clamp(-1,1)
            elif args.dense_context:
                # Cache exactly the public inputs of the recurrent layer for sequence calibration.
                features=policy.encoder.encode_image(frame)
                sim.hidden=policy.encoder.fuse(features,prop,sim.hidden)
                action,_=policy.actor(sim.hidden,goal_feature)
            else:
                action, sim.hidden = policy.step(frame, prop, goal_feature, sim.hidden)
            if args.optical_trace and (t-1)%4==0:
                current = start[:,66:70] if t==1 else terminal[:,66:70]
                correction = matrix_to_rot6d(quat_to_matrix(shown_goal) @ quat_to_matrix(current).mT)
                ids=alive.nonzero().flatten()
                optical_rows.append(dict(z=sim.hidden[ids].cpu(),goal=goal_feature[ids].cpu(),
                                         correction=correction[ids].cpu(),stream=ids.cpu(),
                                         tick=torch.full((len(ids),),t-1)))
            if args.record_s9_context and (args.dense_context or t<=3 or t%4==0):
                current=start[:,66:70] if t==1 else terminal[:,66:70]
                row={name:tensor[alive].cpu() for name,tensor in (
                    ("latent",sim.hidden),("goal_feature",goal_feature),("proprio",native_obs["actor"]),
                    ("packets",packets.observation()),("current_relative",relative_quat(sim.initial_q,current)),
                    ("goal_relative",relative_quat(sim.initial_q,shown_goal)))}
                if args.dense_context:
                    row.update(visual=features[alive].cpu(),public_proprio=prop[alive].cpu(),
                               state=physical_label(start if t==1 else terminal,sim.initial_q)[alive].cpu(),
                               stream=alive.nonzero().flatten().cpu(),tick=torch.full((len(row["latent"]),),t-1))
                calibration.append(row)
                if args.angle_calibration and t in (1,5,13,25,49):
                    ids=alive.nonzero().flatten()
                    # The active actor keeps its original target. These extra open-palm
                    # goal images label relative rotations during data collection only.
                    for lo,hi in ((0.,18.),(18.,60.)):
                        axes=torch.randn(len(ids),3,device=device,generator=calibration_rng)
                        angle=lo+(hi-lo)*torch.rand(len(ids),device=device,generator=calibration_rng)
                        correction=axis_angle_quat(axes,angle.deg2rad())
                        new_image=sim.render_goal(ids,quat_mul(correction,current[ids]))
                        extra_goals.append(dict(stream=ids.cpu(),tick=torch.full((len(ids),),t-1),
                            goal_feature=policy.encode_goal(unpack_image(new_image)).cpu(),
                            correction=matrix_to_rot6d(quat_to_matrix(correction)).cpu()))
            if args.zero:
                action.zero_()
            if t == 1:
                initial_image = digests(image)
                initial_prop = prop.clone()
                first_action = action.clone()
            if args.dynamics_trace:
                ids=alive.nonzero().flatten()
                before=physical_label(start if t==1 else terminal,sim.initial_q)
                dynamics_rows.append(dict(stream=ids.cpu(),tick=torch.full((len(ids),),t-1),
                                          z=sim.hidden[ids].cpu(),action=action[ids].cpu(),state=before[ids].cpu()))
            sim.rec.clear()
            native_obs, _, done, _ = sim.vec.step(action)
            done = done.flatten().bool()
            if camera_source:
                packet=camera.observe(done)
                if args.s9_reset_frame or args.record_s9_context:
                    packet=reset_frame_packet(packet,sim.initial_q)
                packets.push(packet,done)
            terminal = record.read_state(sim.env, sim.layout)
            if done.any():
                if sim.rec.ids is None or not torch.isin(done.nonzero().flatten(),sim.rec.ids).all():
                    raise RuntimeError("Missing terminal states")
                terminal[sim.rec.ids] = sim.rec.rows
            drop = done & ~sim.env.reset_time_outs.flatten().bool()
            if args.dynamics_trace:
                dynamics_rows[-1].update(target=physical_label(terminal,sim.initial_q)[ids].cpu(),
                                         done=done[ids].cpu(),drop=drop[ids].cpu())
            if args.dense_context:
                # The sensor row and its pre-reset endpoint describe the same executed transition.
                calibration[-1].update(action=action[alive].cpu(),terminal=physical_label(terminal,sim.initial_q)[alive].cpu(),
                                       done=done[alive].cpu(),drop=drop[alive].cpu())
            err = torch.stack([geodesic_error(terminal[:,66:70], g) for g in goals])
            valid = alive & ~drop
            turned=geodesic_error(start[:,66:70],terminal[:,66:70])
            max_turn=torch.where(valid,torch.maximum(max_turn,turned),max_turn)
            toward, across = rotation_components(terminal[:,66:70],start_inverse,goal_axis)
            max_toward = torch.where(valid,torch.maximum(max_toward,toward),max_toward)
            max_away = torch.where(valid,torch.maximum(max_away,-toward),max_away)
            within = valid & (err < GOAL_TOL_RAD)
            ever_within |= within
            hold = torch.where(within, hold + 1, 0)
            first_hit_tick=torch.where((hold[shown_index]>=HOLD_STEPS) & ~hit[shown_index],t,first_hit_tick)
            improved = valid & (err[shown_index] < best[shown_index])
            best_tick=torch.where(improved,t,best_tick)
            across_at_best=torch.where(improved,across,across_at_best)
            hit |= hold >= HOLD_STEPS
            best = torch.where(valid, torch.minimum(best,err), best)
            final = torch.where(alive, err, final)
            early_end |= alive & drop
            drop_before_hit |= alive & drop & ~hit[0 if sign == 1 else 1]
            first_step = torch.where(alive, t, first_step)
            alive &= ~done
            sim.previous = action
            if not alive.any():
                break
        if alive.any():
            raise RuntimeError("Incomplete first episodes")
        if optical_rows:
            data={key:torch.cat([row[key] for row in optical_rows]) for key in optical_rows[0]}
            torch.save(dict(policy_sha256=args.policy_digest,seed=seed,sign=sign,data=data),
                       args.out/f"optical_{seed}_{sign}.pt")
        if dynamics_rows:
            data={key:torch.cat([row[key] for row in dynamics_rows]) for key in dynamics_rows[0]}
            goal_relative=quat_mul(shown_goal, quat_conj(sim.initial_q))
            torch.save(dict(policy_sha256=args.policy_digest,seed=seed,sign=sign,data=data,
                            goal_relative=goal_relative.cpu(), goal_feature=goal_feature.cpu()),
                       args.out/f"dynamics_{seed}_{sign}.pt")
        if calibration:
            sample={key:torch.cat([row[key] for row in calibration]) for key in calibration[0]}
            shard=dict(policy_sha256=args.policy_digest,seed=seed,sign=sign,data=sample)
            if args.dense_context:
                shard.update(base_p=sim.layout.base_p.cpu(),base_q=sim.layout.base_q.cpu(),initial_info=sim.info.cpu())
            if extra_goals:
                shard["calibrated_goals"]={key:torch.cat([row[key] for row in extra_goals]) for key in extra_goals[0]}
            torch.save(shard,args.out/f"motor_context_{seed}_{sign}.pt")
        return dict(start=start.cpu().numpy(), prop=initial_prop.cpu().numpy(), images=initial_image,
                    goal_hash=[digests(g) for g in goal_images], goals=goals.cpu().numpy(), object=object_ids.cpu().numpy(),
                    material=materials.cpu().numpy(), first=first_action.cpu().numpy(), drop=early_end.cpu().numpy(),
                    drop_before_hit=drop_before_hit.cpu().numpy(),
                    goal_image_delta=(unpack_image(goal_images[0])-unpack_image(goal_images[1])).abs().mean((1,2,3)).cpu().numpy(),
                    hit=hit.cpu().numpy().T, ever_within=ever_within.cpu().numpy().T,
                    best_error_deg=best.rad2deg().cpu().numpy().T,
                    best=(initial_errors-best).rad2deg().cpu().numpy().T,
                    progress=(initial_errors-final).rad2deg().cpu().numpy().T, steps=first_step.cpu().numpy(),
                    first_hit_tick=first_hit_tick.cpu().numpy(),best_tick=best_tick.cpu().numpy(),
                    max_turn_deg=max_turn.rad2deg().cpu().numpy(),
                    max_toward_deg=max_toward.rad2deg().cpu().numpy(),max_away_deg=max_away.rad2deg().cpu().numpy(),
                    across_at_best_deg=across_at_best.rad2deg().cpu().numpy(),
                    shown_axis=shown_axis.cpu().numpy(),
                    initial_error_deg=initial_errors[shown_index].rad2deg().cpu().numpy())


def summarize(rows):
    rng = np.random.default_rng(32)
    seeds = np.array([r["seed"] for r in rows])
    def estimate(key):
        x = np.array([r[key] for r in rows])
        boot = sum(rng.choice(x[seeds==s], (5000,(seeds==s).sum())).sum(1) for s in np.unique(seeds))/len(x)
        return dict(mean=float(x.mean()), ci95=np.quantile(boot,[.025,.975]).tolist())
    return dict(pairs=len(rows), episodes=2*len(rows), objects=len({r["object"] for r in rows}),
                hits=sum(r["own_hits"] for r in rows), opposite_image_hits=sum(r["wrong_hits"] for r in rows),
                drops=sum(r["drops"] for r in rows), drops_before_hit=sum(r["drops_before_hit"] for r in rows),
                both_hit=sum(r["own_hits"]==2 for r in rows),
                own_minus_wrong_hit_pp=estimate("paired_hit_pp"),
                own_minus_wrong_best_deg=estimate("paired_best"), own_minus_wrong_final_deg=estimate("paired_final"),
                own_best_progress_deg=estimate("own_best"), own_final_progress_deg=estimate("own_final"),
                first_action_delta=estimate("first_delta"), goal_image_delta=estimate("image_delta"))


def load_rollout_policy(args):
    if args.device == "cuda:0":
        torch.cuda.set_device(0)
    wp.set_device(args.device)
    policy_bytes = args.policy.read_bytes()
    if hashlib.sha256(policy_bytes).hexdigest() != args.policy_digest:
        raise ValueError("The policy changed after evaluation started")
    policy = torch.jit.load(io.BytesIO(policy_bytes), map_location=args.device).eval()
    if args.oracle_direction:
        from transfer_policy import initialize
        from relative_motor import restore_motor

        bundle = torch.load(args.oracle_models, weights_only=True, map_location="cpu")
        args.deployed = policy
        policy = initialize(Path(bundle["vision_source"]))
        policy.encoder.load_state_dict(bundle["encoder"])
        restore_motor(policy, bundle)
        policy = policy.to(args.device).eval()
    return policy


def rollout_pair(args, cfg, seed, policy=None):
    if policy is None:
        policy = load_rollout_policy(args)
    return seed, rollout(args, cfg, policy, seed, 1), rollout(args, cfg, policy, seed, -1)


def seed_results(args, cfg):
    workers = min(args.seed_workers, len(args.seeds))
    if workers == 1:
        policy = load_rollout_policy(args)
        for seed in args.seeds:
            yield rollout_pair(args, cfg, seed, policy)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        pending = [pool.submit(rollout_pair, args, cfg, seed) for seed in args.seeds]
        for result in pending:
            yield result.result()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    add_environment_profile_args(ap)
    ap.add_argument("--policy",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    ap.add_argument("--seed-workers", type=int, default=1,
                    help="Evaluate independent CPU seeds in separate processes.")
    ap.add_argument("--envs",type=int,default=96)
    ap.add_argument("--min-goal-deg",type=float,default=25.)
    ap.add_argument("--max-goal-deg",type=float,default=55.)
    ap.add_argument("--object-split",choices=("train","ood","unseen"),default="train",
                    help="Use matching grasp and goal scenes for this multiobject geometry split.")
    ap.add_argument("--seeds",type=int,nargs="+",required=True)
    ap.add_argument("--zero",action="store_true")
    ap.add_argument("--oracle-models",type=Path,
                    help="Diagnostic only: model bundle matching --policy, for injecting true rotation at the comparison head.")
    ap.add_argument("--s9-reference",type=Path,
                    help="Score the native S9 controller with its original simulated pose packets and numerical goal.")
    ap.add_argument("--s9-reset-frame",action="store_true",
                    help="Express native current and target orientations relative to each grasp's initial object orientation.")
    ap.add_argument("--s9-visual-target",choices=("once","updated"),
                    help="Diagnostic native-controller test. Infer the target at reset, or update it from each image pair.")
    ap.add_argument("--record-s9-context",type=Path,
                    help="Save training-only sensor-history labels for a visual rollout, with native camera settings from this checkpoint.")
    ap.add_argument("--dense-context",action="store_true",
                    help="Save each consecutive visual feature and public joint observation for GRU supervision.")
    ap.add_argument("--angle-calibration",action="store_true",
                    help="Render extra measured near and moderate goal offsets without changing the executed policy.")
    ap.add_argument("--optical-trace",action="store_true",
                    help="Record post-decision visual latents and measured rotation labels every fourth tick.")
    ap.add_argument("--dynamics-trace",action="store_true",
                    help="Record executed actions, public latents and post-decision state labels at each real tick.")
    ap.add_argument("--hold-first-frame", action="store_true",
                    help="Repeat the actual first camera frame while proprioception and recurrent memory advance.")
    args=ap.parse_args()
    if args.seed_workers < 1 or (args.seed_workers > 1 and args.device != "cpu"):
        ap.error("Use a positive seed worker count and CPU for parallel seeds")
    if len(set(args.seeds)) != len(args.seeds):
        ap.error("Each evaluation seed must be distinct")
    if (args.optical_trace or args.dynamics_trace) and (args.s9_reference or args.oracle_models or args.hold_first_frame or args.zero):
        ap.error("Optical calibration requires the ordinary visual closed loop")
    if not 0 <= args.min_goal_deg < args.max_goal_deg <= 180:
        ap.error("Goal angle range must be within [0,180]")
    if args.s9_reference and (args.oracle_models or args.zero or args.hold_first_frame):
        ap.error("Evaluate the native S9 controller separately")
    if args.s9_reset_frame and not args.s9_reference:
        ap.error("The frame intervention requires a native S9 reference")
    if args.s9_visual_target and not args.s9_reset_frame:
        ap.error("The native visual-target intervention requires --s9-reset-frame")
    if args.record_s9_context and (args.s9_reference or args.oracle_models or args.zero or args.hold_first_frame):
        ap.error("Collect motor calibration only on a live image-conditioned visual rollout")
    if args.dense_context and not args.record_s9_context:
        ap.error("Dense recurrent samples require --record-s9-context")
    if args.angle_calibration and not args.dense_context:
        ap.error("Angle calibration requires dense visual context indices")
    if args.oracle_models and (args.zero or args.hold_first_frame):
        ap.error("Run the direction intervention on its own")
    if args.device == "cuda:0" and torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU")
    args.out.mkdir(parents=True,exist_ok=False)
    cfg=build_arg_parser().parse_args([])
    apply_environment_profile(cfg, args)
    cfg.envs,cfg.img_height,cfg.img_width,cfg.episode_seconds=args.envs,96,128,6.
    cfg.object_split=args.object_split
    args.oracle_direction = args.oracle_models is not None
    args.policy_digest=hashlib.sha256(args.policy.read_bytes()).hexdigest()
    rows=[]
    attempted=[]
    matching=[]
    for seed, a, b in seed_results(args, cfg):
        for goal_index, arm in enumerate((a,b)):
            for i in range(len(arm["object"])):
                initial_error = float(arm["initial_error_deg"][i])
                attempted.append(dict(object=int(arm["object"][i]), initial_error=initial_error,
                                      goal_axis=int(arm["shown_axis"][i]),
                                      hit=bool(arm["hit"][i,goal_index]),
                                      ever_within=bool(arm["ever_within"][i,goal_index]),
                                      drop=bool(arm["drop_before_hit"][i]),
                                      peak_toward_deg=float(arm["max_toward_deg"][i]),
                                      peak_away_deg=float(arm["max_away_deg"][i]),
                                      across_at_best_deg=float(arm["across_at_best_deg"][i]),
                                      enough_turn=float(arm["max_turn_deg"][i]) >=
                                      initial_error - math.degrees(GOAL_TOL_RAD)))
        physical,optical=match_initial_conditions(a,b)
        matched=physical&optical
        matching.append(dict(seed=seed,physical=int(physical.sum()),optical=int(optical.sum()),
                             retained=int(matched.sum()),unmatched_physical=np.flatnonzero(~physical).tolist()))
        if not matched.any():
            raise RuntimeError("No matched physical and optical inputs between paired arms")
        for i in np.flatnonzero(matched).tolist():
            own=int(a["hit"][i,0])+int(b["hit"][i,1])
            wrong=int(a["hit"][i,1])+int(b["hit"][i,0])
            row=dict(seed=seed,env=i,object=int(a["object"][i]),material=int(a["material"][i]),own_hits=own,wrong_hits=wrong,
                     plus_hit=int(a["hit"][i,0]),minus_hit=int(b["hit"][i,1]),drops=int(a["drop"][i])+int(b["drop"][i]),
                     drops_before_hit=int(a["drop_before_hit"][i])+int(b["drop_before_hit"][i]),
                     paired_hit_pp=50*(own-wrong),first_delta=float(abs(a["first"][i]-b["first"][i]).mean()),
                     image_delta=float(a["goal_image_delta"][i]),start_hash=hashlib.sha256(a["start"][i].tobytes()).hexdigest(),
                     image_hash=a["images"][i],goal_hashes=[g[i] for g in a["goal_hash"]])
            for key,field in (("best","best"),("final","progress")):
                own=.5*float(a[field][i,0]+b[field][i,1])
                wrong=.5*float(a[field][i,1]+b[field][i,0])
                row[f"own_{key}"]=own
                row[f"paired_{key}"]=own-wrong
            row["initial_error_deg"]=float(a["initial_error_deg"][i])
            for arm,trace,index in (("plus",a,0),("minus",b,1)):
                row[arm+"_first_hit_tick"]=int(trace["first_hit_tick"][i])
                row[arm+"_best_tick"]=int(trace["best_tick"][i])
                row[arm+"_physical_ticks"]=int(trace["steps"][i])
                row[arm+"_final_progress_deg"]=float(trace["progress"][i,index])
                row[arm+"_max_turn_deg"]=float(trace["max_turn_deg"][i])
                row[arm+"_peak_toward_deg"]=float(trace["max_toward_deg"][i])
                row[arm+"_peak_away_deg"]=float(trace["max_away_deg"][i])
                row[arm+"_across_at_best_deg"]=float(trace["across_at_best_deg"][i])
                row[arm+"_goal_axis"]=AXIS_LABELS[trace["shown_axis"][i]]
                row[arm+"_best_error_deg"]=float(trace["best_error_deg"][i,index])
                row[arm+"_ever_within"]=bool(trace["ever_within"][i,index])
            rows.append(row)
    acting_path=args.s9_reference or args.policy
    acting_digest = hashlib.sha256(acting_path.read_bytes()).hexdigest() if args.s9_reference else args.policy_digest
    report=dict(policy=str(acting_path.resolve()), policy_sha256=acting_digest,
                compute_backend=args.device,
                native_visual_target=args.s9_visual_target,
                target_readout_sha256=args.policy_digest if args.s9_visual_target else None,
                native_s9_pose_packets=bool(args.s9_reference),
                native_s9_reset_frame=args.s9_reset_frame,
                zero=args.zero,hold_first_frame=args.hold_first_frame,oracle_direction=args.oracle_direction,seeds=args.seeds,
                goal_range_deg=[args.min_goal_deg,args.max_goal_deg],object_split=args.object_split,
                object_name=args.object_name,nominal_dynamics=args.nominal_dynamics,
                episode_seconds=cfg.episode_seconds,goal_tol_rad=GOAL_TOL_RAD,hold_steps=HOLD_STEPS,
                attempted_pairs=args.envs*len(args.seeds),matching=matching,**summarize(rows))
    def counts(episodes):
        return dict(episodes=len(episodes),hits=sum(item["hit"] for item in episodes),
                    drops_before_hit=sum(item["drop"] for item in episodes),
                    enough_turn_magnitude=sum(item["enough_turn"] for item in episodes),
                    entered_tolerance=sum(item["ever_within"] for item in episodes),
                    entered_without_holding=sum(item["ever_within"] and not item["hit"] for item in episodes),
                    enough_turn_without_entering=sum(item["enough_turn"] and not item["ever_within"] for item in episodes),
                    fell_short_of_turn_without_entering=sum(not item["enough_turn"] and not item["ever_within"]
                                                            for item in episodes))
    report["all_attempted"] = counts(attempted)
    report["by_object_all_attempted"] = {str(i):counts([x for x in attempted if x["object"]==i])
                                         for i in sorted({x["object"] for x in attempted})}
    report["by_dominant_axis_all_attempted"] = {
        name:counts([x for x in attempted if x["goal_axis"]==i]) for i,name in enumerate(AXIS_LABELS)}
    signed = {}
    for i, name in enumerate(AXIS_LABELS):
        group = [x for x in attempted if x["goal_axis"] == i]
        if group:
            signed[name] = {key: float(np.mean([x[key] for x in group])) for key in
                            ("peak_toward_deg", "peak_away_deg", "across_at_best_deg")}
    report["mean_rotation_components_by_dominant_axis_deg"] = signed
    cutpoints = (0.,25.,35.,45.,55.001,181.)
    report["by_start_angle_all_attempted"] = [
        dict(min_deg=low,max_deg=high,**counts([x for x in attempted if low<=x["initial_error"]<high]))
        for low,high in zip(cutpoints,cutpoints[1:])]
    (args.out/"trials.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    (args.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
