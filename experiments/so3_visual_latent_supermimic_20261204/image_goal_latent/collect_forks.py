"""Collect paired action continuations from matched contact starts for latent world-model training."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import torch
import warp as wp

from train import Interaction, build_arg_parser, label, pack_image, read_d405_rgbd_4ch, record, unpack_image
from task_adapter import LEGACY
sys.path.insert(0,str(LEGACY/"multiobj"))
from eval_wm_action_pairs import branch_fingerprint, matching_worlds
from upstream_env import context_full
from so3_task import quat_conj, quat_mul
from learning import pulse_direction
from fork_loss import finger_flexion_delta


@torch.no_grad()
def continue_arm(cfg, env, policy, goal, initial, active, intervention, center, horizon, pulse_command=None,
                 action_sequence=None):
    active = active.clone()
    if action_sequence is not None and (pulse_command is not None or action_sequence.shape != (
            len(center), horizon, center.shape[-1])):
        raise ValueError("Fixed action sequences must provide every command and cannot use a pulse callback")
    action=intervention if pulse_command is None else pulse_command(center,0)
    executed=[]
    states,valid,drop=[],[],[]
    observations, next_proprio, observed_valid = [], [], []
    recorded_observation = None
    observation_prefix = getattr(cfg, "record_branch_observation_prefix", horizon)
    contacts = [] if getattr(cfg, "record_branch_contacts", False) else None
    geometry = [] if getattr(cfg, "record_contact_geometry", False) else None
    impulses = [] if getattr(cfg, "record_contact_impulse", False) else None
    impulse_prefix = getattr(cfg, "record_contact_impulse_steps", 4)
    commands = [] if getattr(cfg, "record_branch_commands", False) else None
    term = env.layout.term if commands is not None and env.layout is not None else None
    ema = getattr(term, "_ema_action", None)
    filtered = [] if ema is not None else None
    if filtered is not None:
        initial_filter = ema.cpu().clone()
        lower, upper = term._joint_limits(slice(None))
        initial_bounds = lower.cpu().clone(), upper.cpu().clone()
    if contacts is not None:
        start_contact = env.contacts.read().cpu()
    if geometry is not None:
        start_geometry = env.contacts.geometry(env.layout).cpu()
    raw_start = record.read_state(env.env,env.layout)
    pre=label(raw_start,initial)
    for tick in range(horizon):
        if action_sequence is not None:
            action = action_sequence[:, tick]
        elif cfg.center_recovery:
            action = intervention if tick < cfg.pulse_steps else center
        elif cfg.pulse_steps and tick:
            if recorded_observation is None:
                frame=pack_image(read_d405_rgbd_4ch(env.env,env.layout,env.camera,out_hw=(96,128)))
                proprio=torch.cat((env.robot.data.joint_pos_biased[:,env.jids],
                                   env.robot.data.joint_vel[:,env.jids],action),-1)
            else:
                frame,proprio=recorded_observation
            feedback,env.hidden=policy.step(unpack_image(frame),proprio,goal,env.hidden)
            if tick >= cfg.pulse_steps:
                action=feedback
            else:
                action=intervention if pulse_command is None else pulse_command(feedback,tick)
        if cfg.pulse_steps or action_sequence is not None:
            executed.append(action.cpu())
        env.rec.clear()
        if impulses is not None and tick < impulse_prefix:
            with env.contacts.angular_impulse(env.layout) as impulse:
                _,_,done,_ = env.vec.step(action)
            impulses.append((impulse * active[:, None, None]).cpu())
        else:
            _,_,done,_=env.vec.step(action)
        done=done.flatten().bool()
        raw=record.read_state(env.env,env.layout)
        if done.any():
            if env.rec.ids is None or not torch.isin(done.nonzero().flatten(),env.rec.ids).all():
                raise RuntimeError("Missing pre-reset terminal")
            raw[env.rec.ids]=env.rec.rows
        states.append(label(raw,initial).cpu())
        valid.append(active.cpu().clone())
        drop.append((active & done & ~env.env.reset_time_outs.flatten().bool()).cpu())
        active &= ~done
        if contacts is not None:
            contacts.append((env.contacts.read() & active[:, None]).cpu())
        if geometry is not None:
            features = env.contacts.geometry(env.layout)
            geometry.append((features * active[:, None, None]).cpu())
        if commands is not None:
            commands.append(raw[:, 42:63].cpu().clone())
        if filtered is not None:
            normalized = term._ema_action if term._ema_enabled else action.clamp(-1., 1.)
            filtered.append(normalized.cpu().clone())
        if cfg.record_branch_observations:
            frame = pack_image(read_d405_rgbd_4ch(env.env, env.layout, env.camera, out_hw=(96,128)))
            proprio = torch.cat((env.robot.data.joint_pos_biased[:,env.jids],
                                  env.robot.data.joint_vel[:,env.jids], action), dim=-1)
            # The recorded sensor pair is the observation that drives the next feedback action.
            recorded_observation = frame, proprio
            if tick < observation_prefix:
                observations.append(frame.cpu())
                next_proprio.append(proprio.cpu())
            observed_valid.append(active.cpu().clone())
    data=dict(state=pre.cpu(),target=torch.stack(states,1),valid=torch.stack(valid,1),
              drop=torch.stack(drop,1),action=torch.stack(executed,1) if executed else intervention.cpu())
    if cfg.record_branch_observations:
        data.update(next_image=torch.stack(observations,1),next_prop=torch.stack(next_proprio,1),
                    observed_valid=torch.stack(observed_valid,1))
    if contacts is not None:
        data.update(start_contact=start_contact, next_contact=torch.stack(contacts, 1))
    if geometry is not None:
        data.update(start_contact_geometry=start_geometry, next_contact_geometry=torch.stack(geometry, 1))
    if impulses is not None:
        data["contact_angular_impulse"] = torch.stack(impulses, 1)
    if commands is not None:
        data.update(start_command=raw_start[:, 42:63].cpu(), next_command=torch.stack(commands, 1))
    if filtered is not None:
        data.update(start_command_filter=initial_filter, next_command_filter=torch.stack(filtered, 1),
                    command_limit_lo=initial_bounds[0], command_limit_hi=initial_bounds[1])
    return data


@torch.no_grad()
def run_arm(cfg, out, policy, seed, sign, rollin, horizon, shared):
    torch.manual_seed(seed)
    cfg.seed=seed
    with ExitStack() as stack:
        stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream("cuda:0"))))
        env=Interaction(cfg,out,stack,policy,None)
        goal=policy.encode_goal(unpack_image(env.goal_image))
        initial=env.initial_q.clone()
        active=torch.ones(cfg.envs,device=env.device,dtype=torch.bool)
        frames,props,commands=[],[],[]
        last_obs=None
        response=cfg.response_guide
        reference_hidden=torch.zeros_like(env.hidden)
        for k in range(rollin+1):
            frame=pack_image(read_d405_rgbd_4ch(env.env,env.layout,env.camera,out_hw=(96,128)))
            prop=torch.cat((env.robot.data.joint_pos_biased[:,env.jids],env.robot.data.joint_vel[:,env.jids],env.previous),-1)
            previous_hidden=env.hidden
            action,env.hidden=policy.step(unpack_image(frame),prop,goal,previous_hidden)
            if response is not None and shared is None:
                reference_hidden=response.encoder(unpack_image(frame),prop,reference_hidden)
            if sign==1:
                frames.append(frame.cpu())
                props.append(prop.cpu())
            if k<rollin:
                exec_action=action if shared is None else shared["prefix"][k]
                commands.append(exec_action)
                last_obs,_,done,_=env.vec.step(exec_action)
                active &= ~done.flatten().bool()
                env.previous=exec_action
        fp=branch_fingerprint(env.env,env.layout,env.objects,context_full(env.env)[0])
        fp["initial_q"]=initial.cpu()
        if cfg.mean_pixel_tolerance and sign == -1:
            fork_image=frame.cpu()
        if cfg.gradient_world is not None or cfg.center_recovery:
            if not cfg.mean_pixel_tolerance:
                fp["image"]=frame.flatten(1).cpu()
            fp["goal_image"]=env.goal_image.flatten(1).cpu()
            fp["goal_q"]=env.relative_goal.cpu().clone()
            if cfg.gradient_world is not None and shared is not None:
                memory_match=torch.isclose(env.hidden,shared["initial_memory"],atol=1e-5,rtol=1e-5).all(1)
        if sign==1 and cfg.record_proprio_history:
            native=(last_obs if last_obs is not None else env.vec.get_observations())["actor"].detach().cpu().clone()
            if native.shape!=(cfg.envs,420):
                raise ValueError(f"Unexpected joint-history shape {native.shape}")
        if shared is None:
            rng=torch.Generator(device=env.device).manual_seed(seed+588)
            delta=torch.randn(action.shape,device=env.device,generator=rng)
            amplitude=.20+.35*torch.rand((cfg.envs,1),device=env.device,generator=rng)
            delta*=amplitude
            # Include coherent fingertip pulses as well as all-joint local action alternatives.
            ids=torch.arange(cfg.envs,device=env.device)
            finger=torch.randint(5,(cfg.envs,),device=env.device,generator=rng)
            coherent=finger_flexion_delta(finger,amplitude+.24)
            delta=torch.where((ids%3==0)[:,None],coherent,delta)
            center=action.clone()
            if response is not None:
                optical_direction=policy.actor.comparator(env.hidden,goal)
                proposal=response.exploratory_action(reference_hidden,action,optical_direction)
                center,delta=(proposal+action)/2,(proposal-action)/2
            if cfg.goal_action_fraction:
                inverse=quat_conj(env.relative_goal)
                opposite_image=env.render_goal(ids,quat_mul(inverse,initial))
                opposite_feature=policy.encode_goal(unpack_image(opposite_image))
                opposite_action,_=policy.step(unpack_image(frame),prop,opposite_feature,previous_hidden)
                use_goal=torch.rand((cfg.envs,1),device=env.device,generator=rng)<cfg.goal_action_fraction
                center=torch.where(use_goal,(action+opposite_action)/2,center)
                delta=torch.where(use_goal,(action-opposite_action)/2,delta)
            shared=dict(center=center,delta=delta,prefix=commands)
            if cfg.center_recovery:
                # Keep both pulses equally far from the same deployable action.
                room = (1-center.abs()).clamp_min(0)
                shared["delta"] = delta.clamp(-room, room)
            if cfg.gradient_world is not None:
                shared["initial_memory"]=env.hidden.detach().clone()
                shared["delta"], shared["predicted_gain_deg"] = pulse_direction(
                    policy.actor, cfg.gradient_world, env.hidden, goal, center,
                    horizon, cfg.pulse_steps, cfg.amplitude)
        intervention=(shared["center"]+sign*shared["delta"]).clamp(-1,1)
        data=continue_arm(cfg,env,policy,goal,initial,active,intervention,shared["center"],horizon)
        if cfg.gradient_world is not None and sign == -1:
            data["memory_match"]=memory_match.cpu()
        if cfg.mean_pixel_tolerance and sign == -1:
            data["fork_image"] = fork_image
        if sign==1:
            data.update(image=torch.stack(frames,1),prop=torch.stack(props,1),physical_goal=env.relative_goal.cpu())
            if cfg.center_recovery:
                data["goal_image"]=env.goal_image.cpu()
            if cfg.record_proprio_history:
                data["native_proprio"]=native
        return fp,data,shared


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--policy",type=Path,required=True)
    ap.add_argument("--envs",type=int,default=192)
    ap.add_argument("--rollins",type=int,nargs="+",default=[0,4,8])
    ap.add_argument("--horizon",type=int,default=16)
    ap.add_argument("--goal-action-fraction",type=float,default=0.)
    ap.add_argument("--record-proprio-history",action="store_true")
    ap.add_argument("--record-branch-observations", action="store_true",
                    help="Record both arms' measured RGB-D and joint observations after every action for Stage 2.")
    ap.add_argument("--pulse-steps",type=int,default=0,
                    help="Hold the intervention for this many ticks, then continue each branch with live visual feedback.")
    ap.add_argument("--response-exploration",type=Path,
                    help="Compare a visually directed perturbation from fitted rotation responses against the nominal action.")
    ap.add_argument("--seeds",type=int,nargs="+",required=True)
    ap.add_argument("--gradient-model",type=Path,
                    help="Choose the two pulses using the visual policy and its frozen latent world.")
    ap.add_argument("--amplitude",type=float,default=.15)
    ap.add_argument("--center-recovery",action="store_true",
                    help="Resume the same nominal action on both branches after a random exploration pulse.")
    ap.add_argument("--mean-pixel-tolerance",type=float,default=0.,
                    help="For common-recovery data only, maximum per-channel mean absolute difference in byte levels.")
    args=ap.parse_args()
    if args.pulse_steps < 0 or args.pulse_steps > args.horizon:
        ap.error("Pulse length must fit within the recorded horizon")
    if sum(bool(x) for x in (args.response_exploration, args.goal_action_fraction, args.gradient_model)) > 1:
        ap.error("Choose one source of paired perturbations")
    if args.gradient_model and not (0 < args.pulse_steps <= args.horizon and 0 < args.amplitude <= 1):
        ap.error("Gradient probe requires positive pulse length and amplitude in (0,1]")
    if args.center_recovery and (not 0 < args.pulse_steps < args.horizon or args.gradient_model or
                                 args.response_exploration or args.goal_action_fraction):
        ap.error("Common recovery requires random action pulses shorter than the measured horizon")
    if not 0 <= args.mean_pixel_tolerance <= 1 or (args.mean_pixel_tolerance and not args.center_recovery):
        ap.error("Sub-byte mean rendering tolerance is available only for common-recovery data")
    if not 0 <= args.goal_action_fraction <= 1:
        ap.error("Goal-action fraction must be in [0,1]")
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Use one GPU")
    torch.cuda.set_device(0)
    wp.set_device("cuda:0")
    args.out.mkdir(parents=True,exist_ok=True)
    cfg=build_arg_parser().parse_args([])
    cfg.envs,cfg.img_height,cfg.img_width,cfg.episode_seconds=args.envs,96,128,6.
    cfg.goal_action_fraction=args.goal_action_fraction
    cfg.record_proprio_history=args.record_proprio_history
    cfg.record_branch_observations=args.record_branch_observations
    cfg.pulse_steps=args.pulse_steps
    cfg.amplitude=args.amplitude
    cfg.center_recovery=args.center_recovery
    cfg.mean_pixel_tolerance=args.mean_pixel_tolerance
    cfg.response_guide=None
    if args.response_exploration:
        from fit_local_rotation import ResponseSupervision
        cfg.response_guide=ResponseSupervision(args.response_exploration,"cuda:0")
    policy=torch.jit.load(str(args.policy),map_location="cuda:0").eval()
    cfg.gradient_world=None
    if args.gradient_model:
        from learning import LatentWorld
        saved=torch.load(args.gradient_model, map_location="cpu", weights_only=True)
        for name in ("actor", "encoder"):
            exported=getattr(policy,name).state_dict()
            if saved[name].keys() != exported.keys() or any(
                    not torch.equal(v,exported[k].cpu()) for k,v in saved[name].items()):
                raise ValueError("Gradient model and exported policy differ")
        cfg.gradient_world=LatentWorld.from_weights(saved["world"]).cuda().eval().requires_grad_(False)
        for parameter in policy.parameters():
            parameter.requires_grad_(False)
    for i,seed in enumerate(args.seeds):
        output=args.out/f"forks_{seed}.pt"
        if output.exists():
            raise FileExistsError(output)
        rollin=args.rollins[i%len(args.rollins)]
        one,plus,shared=run_arm(cfg,args.out/f"{seed}_plus",policy,seed,1,rollin,args.horizon,None)
        two,minus,_=run_arm(cfg,args.out/f"{seed}_minus",policy,seed,-1,rollin,args.horizon,shared)
        match,unmatched=matching_worlds(one,two)
        if args.mean_pixel_tolerance:
            error=(plus["image"][:,-1].float()-minus["fork_image"].float()).abs().mean((-1,-2)).amax(-1)
            match &= error <= args.mean_pixel_tolerance
            unmatched["image_over_tolerance"] = int((error > args.mean_pixel_tolerance).sum())
            unmatched["image_not_exact"] = int((error > 0).sum())
        if args.gradient_model:
            match &= minus["memory_match"]
            unmatched["memory"]=int((~minus["memory_match"]).sum())
        good=match & plus["valid"][:,0] & minus["valid"][:,0] & (one["hand_contacts"].sum(1)>0)
        n=int(good.sum())
        if not n:
            print("NO_MATCH",seed,rollin,unmatched,flush=True)
            continue
        batch=dict(image=plus["image"][good],prop=plus["prop"][good],state=plus["state"][good],
                   physical_goal=plus["physical_goal"][good])
        if "native_proprio" in plus:
            batch["native_proprio"]=plus["native_proprio"][good]
        if args.center_recovery:
            batch["goal_image"]=plus["goal_image"][good]
        for k in ("action","target","valid","drop"):
            batch[k]=torch.stack((plus[k][good],minus[k][good]),1)
        if args.record_branch_observations:
            for k in ("next_image","next_prop","observed_valid"):
                batch[k]=torch.stack((plus[k][good],minus[k][good]),1)
        meta=dict(seed=seed,rollin=rollin,horizon=args.horizon,attempted=args.envs,accepted=n,
                  behavior=str(args.policy),goal_action_fraction=args.goal_action_fraction,pulse_steps=args.pulse_steps,unmatched=unmatched)
        if args.response_exploration:
            meta["response_exploration"]=str(args.response_exploration.resolve())
        if args.center_recovery:
            meta["center_recovery"]=True
            meta["mean_pixel_tolerance"]=args.mean_pixel_tolerance
        if args.gradient_model:
            meta.update(gradient_model=str(args.gradient_model.resolve()),amplitude=args.amplitude)
            batch["predicted_gain_deg"]=shared["predicted_gain_deg"].cpu()[good]
        temp=output.with_suffix(".tmp")
        torch.save(dict(meta=meta,batch=batch),temp)
        temp.replace(output)
        print("FORKS",json.dumps(meta),flush=True)


if __name__=="__main__":
    main()
