"""Collect late paired Stage 1 trajectories from one restored simulation and one visual policy."""
import argparse
from contextlib import ExitStack
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import uuid

import numpy as np
import torch
import warp as wp

def capture_simulator(sim):
    root=Path(__file__).resolve().parents[3]
    source=root/"dexterity/third_party/Dex-Supermimic/src/dex_supermimic/rl/dex_supermimic/snapshot.py"
    spec=importlib.util.spec_from_file_location("public_fork_snapshot",source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    roots=[sim.vec,sim.layout,sim.layout.term,sim.rec,sim.objects,*sim.robot.actuators]
    if sim.extrinsics is not None:
        roots.append(sim.extrinsics)
    snap=module.WarpTaskSnapshot(SimpleNamespace(env=sim.env,reader=[vars(x) for x in roots]))
    encoder_bias = sim.robot.data.encoder_bias.clone()
    generators={}
    for _,contents,_ in snap.entries:
        for v in contents.values() if isinstance(contents,dict) else contents:
            if id(v) in generators:
                continue
            if isinstance(v,torch.Generator):
                generators[id(v)]=(v,v.get_state().clone())
            elif isinstance(v,np.random.Generator):
                generators[id(v)]=(v,copy.deepcopy(v.bit_generator.state))
            elif isinstance(v,random.Random):
                generators[id(v)]=(v,v.getstate())
    def restore():
        snap.restore()
        # Episode resets randomize the public joint sensor offset.
        sim.robot.data.encoder_bias.copy_(encoder_bias)
        for generator,state in generators.values():
            if isinstance(generator,torch.Generator):
                generator.set_state(state)
            elif isinstance(generator,np.random.Generator):
                generator.bit_generator.state=copy.deepcopy(state)
            else:
                generator.setstate(state)
    return restore


def frame_and_prop(sim):
    from learning import pack_image
    from multiobj.multiobj_env import read_d405_rgbd_4ch
    frame=pack_image(read_d405_rgbd_4ch(sim.env,sim.layout,sim.camera,out_hw=(96,128)))
    prop=torch.cat((sim.robot.data.joint_pos_biased[:,sim.jids],
                    sim.robot.data.joint_vel[:,sim.jids],sim.previous),-1)
    return frame,prop


def match_action_budget(first, second):
    """Scale two feasible perturbations down to the same per-grasp Euclidean norm."""
    first_norm = first.norm(dim=-1, keepdim=True)
    second_norm = second.norm(dim=-1, keepdim=True)
    budget = torch.minimum(first_norm, second_norm)
    return first * (budget / first_norm.clamp_min(1e-12)), second * (budget / second_norm.clamp_min(1e-12))


def match_probe_budgets(directions, room, amplitude=.20):
    """Share a symmetric, feasible action budget across directions at each grasp."""
    size = amplitude * math.sqrt(room.size(-1))
    normalized = torch.nn.functional.normalize(directions, dim=-1) * size
    offsets = normalized.clamp(-room, room)
    sizes = offsets.norm(dim=-1, keepdim=True)
    budget = sizes.amin(dim=0, keepdim=True)
    return offsets * (budget / sizes.clamp_min(1e-12))


def reversed_pulse_pair(center, delta, nominal, steps):
    """Swap the two pulse halves while retaining the same commands after the intervention."""
    if not 2 <= steps < nominal.size(1) or steps % 2:
        raise ValueError("A reversed pulse needs two equal halves and a shared continuation")
    positive = (center + delta).clamp(-1., 1.)[:, None].expand(-1, steps // 2, -1)
    negative = (center - delta).clamp(-1., 1.)[:, None].expand_as(positive)
    tail = nominal[:, steps:]
    return torch.cat((positive, negative, tail), dim=1), torch.cat((negative, positive, tail), dim=1)


def matched_gait_offsets(basis, axis, phase, permutation):
    """Compare signed finger cycles to an exact joint permutation of each cycle."""
    positive = torch.stack((phase.sin(), phase.cos()), dim=-1)
    signs = phase.new_tensor([-1., 1.] if axis == 0 else [1., -1.])
    waves = torch.stack((positive, positive * signs))
    offsets = waves @ basis[axis]
    offsets = offsets / offsets.abs().amax(dim=(-1, -2), keepdim=True).amax(dim=0, keepdim=True).clamp_min(1.)
    index = permutation[None, :, None, :].expand_as(offsets)
    return offsets, offsets.gather(-1, index)


def sustained_exploration_offsets(anchor, dt, horizon, rng, frequency_range=(.65, 1.35)):
    """Generate three finger cycles and three random orthogonal cycles for each grasp."""
    from fork_loss import finger_gait_basis

    n, width = anchor.shape
    factory = dict(device=anchor.device, dtype=anchor.dtype, generator=rng)
    grasp_patterns = finger_gait_basis(anchor.device)[None].expand(n, -1, -1, -1)
    orthogonal, _ = torch.linalg.qr(torch.randn(n, width, 6, **factory), mode="reduced")
    random_patterns = orthogonal.transpose(1, 2).reshape(n, 3, 2, width)
    patterns = torch.cat((grasp_patterns, random_patterns), dim=1)
    phase = 2 * math.pi * torch.rand(n, 6, 1, **factory)
    low, high = frequency_range
    frequency = low + (high - low) * torch.rand(n, 6, 1, **factory)
    phase = phase + 2 * math.pi * frequency * dt * torch.arange(horizon, device=anchor.device)
    waves = torch.stack((phase.sin(), phase.cos()), dim=-1)
    offsets = waves @ patterns
    return offsets / offsets.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(1e-6)


def matched_sustained_command_indices(earlier, later):
    """Pair the same grasp lane and waveform before comparing either physical response."""
    def indexes(batch):
        if not batch:
            return {}
        torch.testing.assert_close(batch["action"], batch["replicate_action"], rtol=0., atol=0.)
        rows = list(zip(batch["snapshot_stream"].tolist(), batch["perturbation"].tolist(), strict=True))
        if len(set(rows)) != len(rows):
            raise ValueError("A paired sustained archive repeats a grasp lane and waveform")
        return {key: index for index, key in enumerate(rows)}

    first, second = indexes(earlier), indexes(later)
    matched = sorted(first.keys() & second.keys())
    first_ids, second_ids = ([index[key] for key in matched] for index in (first, second))
    if matched:
        torch.testing.assert_close(earlier["action"][first_ids], later["action"][second_ids], rtol=0., atol=0.)
        torch.testing.assert_close(earlier["object_id"][first_ids], later["object_id"][second_ids], rtol=0., atol=0.)
    return first_ids, second_ids


def load_committed_sustained_pair(path, late):
    seed = late["meta"]["seed"]
    marker = json.loads((path.parent / str(seed) / "paired_rollin.json").read_text())
    early = torch.load(path.parent / "earlier" / path.name, weights_only=True, mmap=True, map_location="cpu")
    earlier, later = early["meta"], late["meta"]
    ages = marker["earlier_age"], marker["later_age"]
    if (marker["seed"] != seed or not 0 <= ages[0] < ages[1]
            or (earlier["rollin"], later["rollin"]) != ages
            or earlier.get("policy_sha256") != later.get("policy_sha256")
            or any(meta["seed"] != seed or meta["horizon"] != 20
                   or meta.get("exploration_anchor") != "zero_increment"
                   or meta.get("shared_rollin_id") != marker["shared_rollin_id"] for meta in (earlier, later))):
        raise ValueError(f"Unmatched paired sustained archive at {path}")
    return early, marker


def grip_tail(commands):
    """Taper the last increment, then hold the resulting encoder-frame target."""
    cutoff = 12
    if commands.shape[1:] != (20, 21):
        raise ValueError("The grip contrast holds the final eight steps of a 20-step command")
    tail = torch.zeros_like(commands[:, cutoff:])
    last = commands[:, cutoff - 1].clamp(-.12, .12)
    tail[:, 0] = .5 * last
    tail[:, 1] = .25 * last
    # The action controller integrates each increment. Zero continues the same joint target.
    return torch.cat((commands[:, :cutoff], tail), dim=1)


def alternating_release(commands, strength):
    """Reduce flexion on two alternating finger groups while retaining the thumb command."""
    from fork_loss import finger_flexion_delta

    result = commands.clone()
    split = commands.size(1) // 2
    magnitude = commands.new_full((len(commands), 1), strength)
    for begin, end, digits in ((0, split, (1, 2)), (split, commands.size(1), (3, 4))):
        offsets = [finger_flexion_delta(torch.full((len(commands),), digit, device=commands.device), magnitude)
                   for digit in digits]
        result[:, begin:end] = (commands[:, begin:end] - sum(offsets)[:, None]).clamp(-1., 1.)
    return result


def command_calibration(term):
    """Describe the runtime's static command rule without adding simulator inputs to the policy."""
    def constants(value):
        return None if value is None else torch.as_tensor(value).detach().cpu().flatten().tolist()

    return dict(frame=type(term).__name__, ema_alpha=constants(term._ema_alpha),
                delta_min=constants(term._delta_min), delta_max=constants(term._delta_max),
                lead=constants(term._max_lead), clip_to_joint_limits=bool(term.cfg.clip_to_joint_limits))


def repeatability(first,second,steps=None):
    from task_adapter import geodesic_error,matrix_to_quat,rot6d_to_matrix
    # A/A agreement measures nominal contact divergence after restoring the exact fork.
    live=(first["valid"] & second["valid"])[:, :steps]
    q1=matrix_to_quat(rot6d_to_matrix(first["target"][:, :steps, -6:]))
    q2=matrix_to_quat(rot6d_to_matrix(second["target"][:, :steps, -6:]))
    spin=geodesic_error(q1,q2).rad2deg().masked_fill(~live,0).amax(1)
    error=(first["target"][:, :steps]-second["target"][:, :steps]).abs()
    pos=1000*error[...,42:45].norm(dim=-1).masked_fill(~live,0).amax(1)
    joints=error[...,:21].amax(-1).masked_fill(~live,0).amax(1).rad2deg()
    equal=torch.ones(len(live),dtype=torch.bool)
    for key in ("valid","observed_valid","drop"):
        equal&=(first[key][:, :steps]==second[key][:, :steps]).all(1)
    observed=(first["observed_valid"] & second["observed_valid"])[:, :steps]
    frames=observed[:, :first["next_image"].size(1)]
    pixels=(first["next_image"][:, :steps].float()-second["next_image"][:, :steps].float()).abs().mean((-2,-1)).amax(-1)
    optical=pixels.masked_fill(~frames,0).amax(1)
    ok=equal & (spin<=.5) & (pos<=.5) & (joints<=.5) & (optical<=.5)
    report=dict(max_turn_deg=float(spin.max()),max_position_mm=float(pos.max()),
                max_joint_deg=float(joints.max()),max_channel_mean_byte=float(optical.max()),
                identical_terminal_flags=int(equal.sum()),repeatable=int(ok.sum()))
    if "next_contact" in first:
        contact_matches = (first["next_contact"][:, :steps] == second["next_contact"][:, :steps]).all(dim=-1)
        report.update(contact_frames=int(observed.sum()),
                      identical_contact_frames=int((observed & contact_matches).sum()))
    return ok,report


class RewardGradient:
    def __init__(self,path,device,cfg,with_critic=False):
        from learning import LatentWorld, critic_network, hidden_widths
        from task_adapter import TaskReward
        from transfer_policy import configure_direct_actor,initialize
        saved=torch.load(path,map_location="cpu",weights_only=True)
        if not saved.get("direct_latent_actor"):
            raise ValueError("Use the matching direct actor's model weights")
        settings=json.loads((path.parent/"settings.json").read_text())
        policy=initialize(Path(saved["vision_source"]), latent_dim=saved["encoder"]["memory.weight_hh"].size(1))
        self.head=configure_direct_actor(policy,saved).to(device).eval().requires_grad_(False)
        self.world=LatentWorld.from_weights(saved["world"]).to(device).eval().requires_grad_(False)
        for key,value in settings["task_reward"].items():
            setattr(cfg,key,value)
        cfg.w_pre_tanh,cfg.w_time_pen=settings["pre_tanh"],settings["time_cost"]
        anchors=[torch.tensor(settings["reward_geometry"][k],device=device) for k in ("q_default","base_p","base_q")]
        self.reward=TaskReward(*anchors,settings["dt"],cfg)
        self.gamma=settings["gamma"]
        self.boot_grad_ratio=settings.get("boot_grad_ratio", .3)
        self.critic = None
        if with_critic:
            hidden = hidden_widths(saved["target_critic"])
            self.critic = critic_network(policy.encoder.memory.input_size - 63, latent_dim=self.world.latent_dim,
                                         hidden=hidden).to(device).eval()
            self.critic.load_state_dict(saved["target_critic"])
            self.critic.requires_grad_(False)
        self.encoder=saved["encoder"]
        self.actor=saved["actor"]
        self.digest=hashlib.sha256(path.read_bytes()).hexdigest()

    def validate(self,policy):
        for module,expected in ((policy.encoder,self.encoder),(policy.actor,self.actor)):
            current=module.state_dict()
            if current.keys()!=expected.keys() or any(not torch.equal(current[k].cpu(),v) for k,v in expected.items()):
                raise ValueError("The probe world model and deployed actor do not share the same encoder and motor")

    def direction(self,z,first,goal,center,prop,horizon,pulse,actor=None,rotation_only=False):
        from learning import clamped_critic_return, imagine
        from task_adapter import geodesic_error,matrix_to_quat,reward_state,rot6d_to_matrix
        start=self.world.decode(z)[0]
        reset=self.world.decode(first)[0]
        target=matrix_to_quat(rot6d_to_matrix(self.head(z,goal)) @ rot6d_to_matrix(start[:,-6:]))
        hold=z.new_zeros(len(z))
        info=torch.cat((reset[:,:21],self.reward.task.world_pos(reward_state(reset)),target,hold[:,None]),-1)
        batch=dict(goal_q=target,hold=hold,info=info,prop=prop[:,None])
        with torch.enable_grad():
            delta=torch.zeros_like(center,requires_grad=True)
            step=0
            def commands(state,goal_feature):
                nonlocal step
                perturbed=step<pulse
                step+=1
                if not perturbed and actor is not None:
                    return actor(state,goal_feature)
                action=(center+delta if perturbed else center).clamp(-.9999,.9999)
                return action,action.atanh()
            if rotation_only:
                latent = z
                for _ in range(horizon):
                    latent = self.world.step(latent, commands(latent, goal)[0])
                rotation = matrix_to_quat(rot6d_to_matrix(self.world.decode(latent)[0][:, -6:]))
                returns = -geodesic_error(rotation, target)
            else:
                returns, last, survival, _ = imagine(commands,self.world,z,goal,batch,self.reward,horizon,self.gamma)
                if self.critic is not None:
                    returns, _ = clamped_critic_return(returns, last, goal, survival, self.critic, horizon,
                                                        self.gamma, self.boot_grad_ratio)
            return torch.autograd.grad(returns.sum(),delta)[0]


@torch.no_grad()
def collect(args,policy,digest,seed,age,gradient=None,comparison_gradients=()):
    from collect_forks import Interaction,branch_fingerprint,build_arg_parser,context_full,continue_arm
    from collect_forks import matching_worlds,record,unpack_image
    from fork_loss import finger_flexion_delta, finger_gait_basis, headroom_gait, opposed_finger_delta, pitch_gait_pulse
    from task_adapter import apply_environment_profile, geodesic_error, label as physical_label
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cfg=build_arg_parser().parse_args([])
    apply_environment_profile(cfg, args)
    cfg.envs,cfg.seed,cfg.img_height,cfg.img_width,cfg.episode_seconds=args.envs,seed,96,128,6.
    cfg.pulse_steps,cfg.center_recovery,cfg.record_branch_observations=args.pulse_steps,not args.feedback_recovery,True
    if args.audit_candidates:
        cfg.record_branch_observation_prefix=min(20,args.horizon)
    if args.matched_gait_mix:
        cfg.record_branch_observation_prefix = min(args.pulse_steps, args.horizon)
    if args.matched_release_probe:
        cfg.pulse_steps += args.release_prefix_steps
    cfg.record_branch_contacts = args.record_branch_contacts
    cfg.record_contact_geometry = args.record_contact_geometry
    cfg.record_contact_impulse = args.record_contact_impulse
    cfg.record_contact_impulse_steps = min(
        args.horizon, args.pulse_steps if args.matched_pulse_order or args.sustained_exploration else 4)
    cfg.contact_conditioned = args.record_branch_contacts or args.record_contact_geometry
    cfg.record_branch_commands = args.record_branch_commands
    cfg.paired_goals = args.record_opposite_goal
    if args.episode_goal_range is not None:
        cfg.episode_goal_range_deg=args.episode_goal_range
        if args.episode_goal_range[0]<=math.degrees(cfg.goal_tol_rad):
            raise ValueError("Episode goals must start outside the task success tolerance")
    if args.local_goal is not None and args.local_goal[0]<=math.degrees(cfg.goal_tol_rad):
        raise ValueError("Locally assigned goals must start outside the task success tolerance")
    folder=args.out/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    dest=args.out/f"forks_{seed}.pt"
    checked=folder/"check.json"
    identity=dict(seed=seed,rollin=age,horizon=args.horizon,pulse_steps=args.pulse_steps,
                  device=args.device,policy_sha256=digest)
    if cfg.object_name is not None:
        identity["object_name"] = cfg.object_name
    if cfg.nominal_dynamics:
        identity["nominal_dynamics"] = True
    if args.audit_candidates:
        identity["audit_candidates"] = "feedback_pulse_with_nominal"
        identity["recorded_observation_prefix"] = cfg.record_branch_observation_prefix
        if args.fixed_audit_pulse:
            identity["fixed_audit_pulse"] = True
        if args.compare_audit_pulses:
            identity["compare_audit_pulses"] = True
        if args.replicate_candidate_audit:
            identity["candidate_repetitions"] = 2
    if args.matched_gait_mix:
        identity["matched_gait_mix"] = args.matched_gait_mix
        identity["candidate_replay"] = "recorded_normalized_actions"
        if args.gait_release_strength:
            identity.update(gait_release_strength=args.gait_release_strength,
                            gait_release_steps=args.release_prefix_steps)
        if args.gait_amplitude_boost:
            identity.update(gait_amplitude_boost=args.gait_amplitude_boost,
                            gait_release_steps=args.release_prefix_steps)
    if args.sustained_exploration:
        anchor_name = "zero_increment" if args.exploration_center == "zero" else "half_previous_public_command"
        identity.update(sustained_exploration=args.sustained_exploration,
                        exploration_anchor=anchor_name,
                        candidate_replay="recorded_normalized_actions")
    if args.grip_tail:
        identity["grip_tail"] = "encoder_frame_target_lock_after_12"
    if args.early_exploration_amplitude:
        identity["early_exploration_amplitude"] = args.early_exploration_amplitude
    if args.zero_exploration_anchor:
        identity["zero_exploration_anchor"] = "zero_increment"
    if args.low_exploration_frequency:
        identity["low_exploration_frequency"] = [.30, .65]
    if args.fingertip_twist:
        identity["fingertip_twist"] = "static_fk_arc_with_radial_return"
    if args.fingertip_preload:
        identity["fingertip_preload"] = {"radius_m": .036, "tangent_delays": [0, 6], "target_l2": 1.5}
    if gradient is not None:
        identity["gradient_models_sha256"]=gradient.digest
    if args.matched_stage3_probe:
        identity["matched_stage3_probe"] = True
    if args.matched_pulse_order:
        identity["matched_pulse_order"] = True
        identity["shared_open_loop_continuation"] = True
    if comparison_gradients:
        identity["comparison_model_sha256"] = [model.digest for model in comparison_gradients]
    if args.feedback_recovery:
        identity["feedback_recovery"]=True
    if args.record_branch_contacts:
        identity["record_branch_contacts"] = True
    if args.record_contact_geometry:
        identity["record_contact_geometry"] = "counts_lever_normal_wrench_hand_frame"
    if args.record_contact_impulse:
        identity["contact_impulse_steps"] = cfg.record_contact_impulse_steps
    if args.record_branch_commands:
        identity["record_branch_commands"] = True
    if args.record_opposite_goal:
        identity["record_opposite_goal"] = True
    if args.paired_goal_rollouts:
        identity["paired_goal_rollouts"] = True
    if args.local_goal is not None:
        identity["local_goal_deg"]=args.local_goal
    if args.local_goal_axis is not None:
        identity["local_goal_axis"]=args.local_goal_axis
    if args.episode_goal_range is not None:
        identity["episode_goal_range_deg"]=args.episode_goal_range
        identity["episode_goal_sampler"]="bounded"
    if args.record_goal_progress_steps:
        identity["record_goal_progress_steps"]=args.record_goal_progress_steps
    if args.pulse_scale!=1.:
        identity["pulse_scale"]=args.pulse_scale
    if args.matched_pulse_scale is not None:
        identity["matched_pulse_scale"]=args.matched_pulse_scale
    if args.finger_pulses:
        identity["finger_pulses"]=True
    if args.matched_finger_sweep:
        identity["matched_finger_sweep"]=True
    if args.matched_opposed_fingers:
        identity["matched_opposed_fingers"] = True
    if args.matched_release_probe:
        identity.update(matched_release_probe=True, release_prefix_steps=args.release_prefix_steps,
                        release_strength=args.release_strength)
    if args.pitch_pulses:
        identity["pitch_pulses"]=True
    if args.pitch_feedback:
        identity["pitch_feedback"]=True
    earlier_dir = args.out / "earlier"
    pair_manifest = folder / "paired_rollin.json"
    if args.earlier_age is not None:
        identity.update(paired_earlier_age=args.earlier_age, paired_later_age=age)

    def write_check(path, report):
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        temp.replace(path)

    if checked.exists() or dest.exists():
        old=(json.loads(checked.read_text()) if checked.exists() else
             torch.load(dest,mmap=True,map_location="cpu",weights_only=True)["meta"])
        if (any(old.get(k)!=v for k,v in identity.items()) or old.get("directions",1)!=args.directions
                or (gradient is None and old.get("gradient_models_sha256") is not None)
                or old.get("matched_stage3_probe",False) != args.matched_stage3_probe
                or old.get("matched_pulse_order",False) != args.matched_pulse_order
                or bool(old.get("comparison_model_sha256")) != bool(comparison_gradients)
                or old.get("feedback_recovery",False)!=args.feedback_recovery
                or old.get("record_branch_contacts",False)!=args.record_branch_contacts
                or old.get("record_branch_commands",False)!=args.record_branch_commands
                or bool(old.get("record_contact_geometry"))!=args.record_contact_geometry
                or bool(old.get("contact_impulse_steps"))!=args.record_contact_impulse
                or old.get("record_opposite_goal",False)!=args.record_opposite_goal
                or old.get("paired_goal_rollouts",False)!=args.paired_goal_rollouts
                or old.get("local_goal_deg")!=args.local_goal
                or old.get("local_goal_axis")!=args.local_goal_axis
                or old.get("episode_goal_range_deg")!=args.episode_goal_range
                or old.get("record_goal_progress_steps",0)!=args.record_goal_progress_steps
                or old.get("pulse_scale",1.)!=args.pulse_scale
                or old.get("matched_pulse_scale")!=args.matched_pulse_scale
                or old.get("finger_pulses",False)!=args.finger_pulses
                or old.get("matched_finger_sweep",False)!=args.matched_finger_sweep
                or old.get("matched_opposed_fingers",False) != args.matched_opposed_fingers
                or old.get("matched_gait_mix", 0.) != args.matched_gait_mix
                or old.get("gait_release_strength", 0.) != args.gait_release_strength
                or old.get("gait_amplitude_boost", 0.) != args.gait_amplitude_boost
                or old.get("sustained_exploration", 0.) != args.sustained_exploration
                or bool(old.get("grip_tail")) != args.grip_tail
                or old.get("early_exploration_amplitude", 0.) != args.early_exploration_amplitude
                or bool(old.get("zero_exploration_anchor")) != args.zero_exploration_anchor
                or bool(old.get("low_exploration_frequency")) != args.low_exploration_frequency
                or bool(old.get("fingertip_twist")) != args.fingertip_twist
                or bool(old.get("fingertip_preload")) != args.fingertip_preload
                or old.get("exploration_anchor") != identity.get("exploration_anchor")
                or old.get("matched_release_probe",False)!=args.matched_release_probe
                or old.get("pitch_pulses",False)!=args.pitch_pulses
                or old.get("pitch_feedback",False)!=args.pitch_feedback
                or bool(old.get("audit_candidates")) != args.audit_candidates
                or old.get("fixed_audit_pulse",False) != args.fixed_audit_pulse
                or old.get("compare_audit_pulses",False) != args.compare_audit_pulses
                or (old.get("candidate_repetitions",1)==2) != args.replicate_candidate_audit
                or old.get("distinct_envs",old["attempted"])!=args.envs):
            raise ValueError(f"Existing fork configuration differs at {folder}")
        if args.earlier_age is None and "shared_rollin_id" in old:
            raise ValueError(f"Existing paired forks require the same paired collection in {folder}")
        if args.earlier_age is None and (dest.exists() or old["accepted"]==0):
            write_check(checked, old)
            return
        early_checked = earlier_dir / str(seed) / "check.json"
        early_shard = earlier_dir / dest.name
        if args.earlier_age is not None and pair_manifest.is_file() and early_checked.is_file():
            commit = json.loads(pair_manifest.read_text())
            early = json.loads(early_checked.read_text())
            rollin_id = commit["shared_rollin_id"]
            if (checked.exists() and dest.is_file() and early_shard.is_file()
                    and rollin_id == old.get("shared_rollin_id") == early.get("shared_rollin_id")
                    and early["rollin"] == args.earlier_age):
                shards = [torch.load(path,mmap=True,map_location="cpu",weights_only=True)["meta"]
                          for path in (early_shard,dest)]
                if all(meta.get("shared_rollin_id") == rollin_id for meta in shards):
                    return
    with ExitStack() as stack:
        if args.device!="cpu":
            stack.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(args.device))))
        scratch=stack.enter_context(tempfile.TemporaryDirectory(prefix="sim-",dir=folder))
        sim=Interaction(cfg,Path(scratch),stack,policy,None,device=args.device)
        initial=sim.initial_q.clone()
        goal=policy.encode_goal(unpack_image(sim.goal_image))
        frames,props=[],[]
        live=torch.ones(args.envs,device=args.device,dtype=torch.bool)
        earlier = None

        def fingerprint(frame=None, prop=None):
            measured=branch_fingerprint(sim.env,sim.layout,sim.objects,context_full(sim.env)[0])
            if frame is None:
                frame,prop=frame_and_prop(sim)
            measured.update(image=frame.flatten(1).cpu().clone(),public_prop=prop.cpu().clone())
            return measured

        def save_start(action, prop, original):
            saved = dict(original=original, restore=capture_simulator(sim), hidden=sim.hidden.clone(),
                         previous=sim.previous.clone(), action=action.clone(), prop=prop.clone(),
                         live=live.clone(), frames=list(frames), props=list(props))
            if args.compare_audit_pulses:
                saved["physical_state"] = physical_label(record.read_state(sim.env, sim.layout), initial).cpu().clone()
            return saved

        for t in range(age+1):
            if args.record_goal_progress_steps and t==age-args.record_goal_progress_steps:
                earlier_q=record.read_state(sim.env,sim.layout)[:,66:70].clone()
            frame,prop=frame_and_prop(sim)
            frames.append(frame.cpu().clone())
            props.append(prop.cpu().clone())
            action,sim.hidden=policy.step(unpack_image(frame),prop,goal,sim.hidden)
            if t==0:
                first=sim.hidden.clone()
            if t==args.earlier_age:
                earlier=save_start(action,prop,fingerprint(frame,prop))
                earlier["episode_goal"] = (sim.goal_image.cpu().clone(), sim.relative_goal.cpu().clone())
                earlier["reset_reference"] = sim.info[:, :24].cpu().clone()
            if t<age:
                _,_,done,_=sim.vec.step(action)
                live&=~done.flatten().bool()
                sim.previous=action
        start_hidden=sim.hidden.clone()
        recorded_goal=sim.goal_image.cpu().clone()
        physical_goal=sim.relative_goal.cpu().clone()
        paired_goals = None
        if args.record_opposite_goal:
            other_goal_image = sim.other_goal_image.cpu().clone()
            other_physical_goal = sim.other_goal_q.cpu().clone()
        reset_reference=sim.info[:,:24].cpu().clone()
        if args.record_goal_progress_steps:
            current=record.read_state(sim.env,sim.layout)[:,66:70]
            prior_progress=(geodesic_error(earlier_q,sim.goal_q)-geodesic_error(current,sim.goal_q)).rad2deg().cpu()
        if args.local_goal is not None:
            from so3_task import axis_angle_quat,quat_mul
            from task_adapter import relative_quat
            from train import sample_goal_axes
            current=record.read_state(sim.env,sim.layout)[:,66:70]
            target_rng=torch.Generator(device=args.device).manual_seed(seed+4105)
            minimum,maximum=args.local_goal
            focus=(args.local_goal_axis[0]+"+",1.) if args.local_goal_axis else None
            axis=sample_goal_axes(len(current),args.device,target_rng,focus)
            if args.local_goal_axis and args.local_goal_axis[1]=="-":
                axis=-axis
            axis=torch.nn.functional.normalize(axis,dim=-1)
            angle=torch.rand(len(current),device=args.device,generator=target_rng)*(maximum-minimum)+minimum
            target=quat_mul(axis_angle_quat(axis,angle.deg2rad()),current)
            goal_image=sim.render_goal(torch.arange(len(current),device=args.device),target)
            goal=policy.encode_goal(unpack_image(goal_image))
            action=policy.actor(start_hidden,goal)[0]
            recorded_goal=goal_image.cpu()
            physical_goal=relative_quat(initial,target).cpu()
            if args.paired_goal_rollouts:
                inverse_target = quat_mul(axis_angle_quat(-axis, angle.deg2rad()), current)
                inverse_image = sim.render_goal(torch.arange(len(current), device=args.device), inverse_target)
                inverse_goal = policy.encode_goal(unpack_image(inverse_image))
                inverse_action = policy.actor(start_hidden, inverse_goal)[0]
                paired_goals = (
                    (goal, recorded_goal, physical_goal, action),
                    (inverse_goal, inverse_image.cpu(), relative_quat(initial, inverse_target).cpu(), inverse_action),
                )
        later=save_start(action,prop,fingerprint())
        starts_by_age=[(age, later, dest, checked)]
        shared_room = None
        if paired_goals is not None:
            shared_room = (1. - torch.maximum(action.abs(), inverse_action.abs())).clamp_min(0.)
        if earlier is not None:
            identity["shared_rollin_id"] = uuid.uuid4().hex
            earlier_check = earlier_dir / str(seed) / "check.json"
            earlier_check.parent.mkdir(parents=True,exist_ok=True)
            starts_by_age.append((args.earlier_age, earlier, earlier_dir / dest.name, earlier_check))
            # Both ages get the same signed action perturbation after enforcing both centers' limits.
            shared_room = (1-torch.maximum(earlier["action"].abs(),later["action"].abs())).clamp_min(0)
        paired_sustained = earlier is not None and bool(args.sustained_exploration)

        def collect_at_snapshot(at, identity, fixed_pulse, condition=0):
            center=at["action"]
            goal_features, goal_image, goal_label = goal, recorded_goal, physical_goal
            goal_image, goal_label = at.get("episode_goal", (goal_image, goal_label))
            reference = at.get("reset_reference", reset_reference)
            if paired_goals is not None:
                goal_features, goal_image, goal_label, center = paired_goals[condition]
            restore=at["restore"]
            original=at["original"]
            start_hidden=at["hidden"]
            live=at["live"]
            pulse_scales=(args.pulse_scale,) if args.matched_pulse_scale is None else (1.,args.matched_pulse_scale)
            rng=torch.Generator(device=args.device).manual_seed(seed+907)
            room=(1-center.abs()).clamp_min(0) if shared_room is None else shared_room
            if args.matched_stage3_probe:
                probe_models = ((gradient, False), (gradient, True))
                if comparison_gradients:
                    probe_models = [(model, False) for model in (gradient, *comparison_gradients)]
                vectors = [
                    model.direction(start_hidden, first, goal_features, center, at["prop"],
                                    args.horizon, args.pulse_steps, actor=policy.actor, rotation_only=angle_only)
                    for model, angle_only in probe_models
                ]
                if not comparison_gradients:
                    vectors.append(torch.randn(center.shape, device=center.device, generator=rng))
                vectors = torch.stack(vectors)
                if not torch.isfinite(vectors).all():
                    raise FloatingPointError("Nonfinite action gradient in the matched Stage 3 probe")
                matched_deltas = match_probe_budgets(vectors, room)
            elif gradient is not None:
                slope=gradient.direction(start_hidden,first,goal_features,center,at["prop"],args.horizon,args.pulse_steps,
                                         actor=policy.actor if args.feedback_recovery else None)
                finite=torch.isfinite(slope).all(1)
                slope=torch.where(finite[:,None],slope,0.)
                scale=slope.square().mean(1,keepdim=True).sqrt()
                guided=finite & (scale[:,0]>1.e-8)
                slope=slope/scale.clamp_min(1.e-8)
            alive = live.cpu()
            contact_start = alive & (original["hand_contacts"].sum(1) > 0)
            valid_start = alive if paired_sustained else contact_start
            starts={}
            def branch(name,command,pulse_command=None,sequence=None):
                restore()
                sim.hidden=start_hidden.clone()
                sim.previous=at["previous"].clone()
                same,differences=matching_worlds(original,fingerprint())
                starts[name]=dict(matched=int(same.sum()),differences={k:v for k,v in differences.items() if v})
                return same,continue_arm(cfg,sim,policy,goal_features,initial,live,command,center,args.horizon,
                                         pulse_command,action_sequence=sequence)
            def feedback_only(feedback,tick):
                return feedback

            nominal_driver = feedback_only if args.matched_release_probe or args.audit_candidates else None
            same1,nominal=branch("nominal",center,nominal_driver)
            if args.matched_gait_mix or args.sustained_exploration:
                same2, repeat = branch("repeat", center, sequence=nominal["action"].to(center.device))
            else:
                same2,repeat=branch("repeat",center,nominal_driver)
            checked_steps=min(20,args.horizon) if args.audit_candidates else None
            repeated,repeat_report=repeatability(nominal,repeat,checked_steps)
            gait_delay = args.release_prefix_steps if (args.gait_release_strength or args.gait_amplitude_boost) else 0
            if args.matched_release_probe or gait_delay:
                strength = args.release_strength if args.matched_release_probe else args.gait_release_strength
                policy_prefix = nominal["action"][:, :args.release_prefix_steps].to(center.device)
                release_prefix = alternating_release(policy_prefix, strength) if strength else policy_prefix
            if not args.audit_candidates:
                del nominal,repeat
            else:
                repeat_report["comparison_steps"] = checked_steps
            valid=valid_start & same1 & same2
            if not args.replicate_candidate_audit:
                valid &= repeated
            prefix,proprio=torch.stack(at["frames"],1),torch.stack(at["props"],1)
            samples=[]
            unique=torch.zeros_like(valid)
            equal_budget = args.matched_finger_sweep or args.matched_opposed_fingers
            if args.matched_gait_mix:
                gait_basis = finger_gait_basis(center.device)
            if args.sustained_exploration:
                anchor = .5 * at["previous"] if args.exploration_center == "previous" else torch.zeros_like(at["previous"])
                if args.low_exploration_frequency:
                    comparison_rng = torch.Generator(device=anchor.device).set_state(rng.get_state())
                    slower = sustained_exploration_offsets(anchor, sim.env.step_dt, args.horizon, comparison_rng,
                                                          frequency_range=(.30, .65))
                exploration = sustained_exploration_offsets(anchor, sim.env.step_dt, args.horizon, rng)
                offsets = args.sustained_exploration * (1. - anchor.abs())[:, None, None] * exploration
                if args.fingertip_twist or args.fingertip_preload:
                    from public_fingertip_twist import FingertipKinematics
                    from upstream_env import BASE

                    joint_names = [sim.robot.joint_names[index] for index in sim.jids.tolist()]
                    solver = FingertipKinematics(BASE / "left_robot.xml", joint_names)
                    q = at["prop"][:, :21]
                    term = sim.layout.term
                    delta_limit = torch.as_tensor(term._delta_max)
                    torch.testing.assert_close(delta_limit, -torch.as_tensor(term._delta_min))
                    limit = delta_limit.cpu().numpy()
                    if args.fingertip_preload:
                        preload_baseline, directed = solver.matched_preload_arcs(q, args.sustained_exploration, limit)
                    else:
                        offsets, directed = solver.matched_arcs(q, offsets, args.sustained_exploration, limit)
            for direction in range(args.directions):
                if args.sustained_exploration:
                    delta = None
                elif args.matched_gait_mix:
                    if direction % 2 == 0:
                        phase = 2 * math.pi * torch.rand((len(center), 1), device=center.device, generator=rng)
                        frequency = .65 + .7 * torch.rand((len(center), 1), device=center.device, generator=rng)
                        ticks = torch.arange(args.pulse_steps - gait_delay, device=center.device)
                        phase = phase + (2 * math.pi * sim.env.step_dt) * frequency * ticks
                        permutation = torch.rand(center.shape, device=center.device, generator=rng).argsort(dim=-1)
                        gait_pair = matched_gait_offsets(gait_basis, direction // 2, phase, permutation)
                    gait = gait_pair[0 if gait_delay else direction % 2]
                    delta = torch.zeros_like(center)
                elif args.matched_stage3_probe:
                    delta = matched_deltas[direction]
                elif args.matched_release_probe and direction:
                    delta = release_probe_delta
                elif equal_budget and direction % 2:
                    delta = random_delta
                else:
                    noise=torch.randn(center.shape,device=args.device,generator=rng)
                    magnitude=.20+.35*torch.rand((len(center),1),device=args.device,generator=rng)
                    delta=magnitude*noise
                    if args.finger_pulses:
                        # Keep the per-branch action budget symmetric around the current Actor command.
                        finger=torch.randint(5,(len(center),),device=args.device,generator=rng)
                        delta=finger_flexion_delta(finger,magnitude+.24)
                    delta=delta.clamp(-room,room)
                    if equal_budget:
                        index = torch.full((len(center),),direction//2,device=args.device,dtype=torch.long)
                        structured = opposed_finger_delta if args.matched_opposed_fingers else finger_flexion_delta
                        coordinated = structured(index,magnitude+.24).clamp(-room,room)
                        delta,random_delta=match_action_budget(coordinated,delta)
                    if args.matched_release_probe:
                        release_probe_delta = delta
                if args.pitch_pulses or args.pitch_feedback:
                    phase=2*math.pi*torch.rand(len(center),device=args.device,generator=rng)
                    gait_sign=2*torch.randint(2,(len(center),),device=args.device,generator=rng)-1
                if args.pitch_pulses:
                    delta=pitch_gait_pulse(phase,gait_sign,delta,room)
                if gradient is not None and direction==0 and not args.matched_stage3_probe:
                    delta=torch.where(guided[:,None],(.20*slope).clamp(-room,room),delta)
                suffix="" if args.directions==1 else f"_{direction}"
                if args.pitch_feedback:
                    frequency=.65+.70*torch.rand(len(center),device=args.device,generator=rng)
                    phase_step=2*math.pi*sim.env.step_dt*frequency
                for scale in pulse_scales:
                    scaled=delta*scale if scale!=1. else delta
                    tag=suffix if len(pulse_scales)==1 else f"{suffix}_scale{scale:g}"
                    if args.sustained_exploration:
                        commands = (anchor[:, None] + offsets[:, direction],
                                    anchor[:, None] - offsets[:, direction])
                        if args.fingertip_preload:
                            commands = preload_baseline[:, direction].unbind(dim=1)
                        positive, plus = branch("plus" + tag, center, sequence=commands[0])
                        negative, minus = branch("minus" + tag, center, sequence=commands[1])
                        same_plus, plus_again = branch("repeated_plus" + tag, center, sequence=commands[0])
                        same_minus, minus_again = branch("repeated_minus" + tag, center, sequence=commands[1])
                        for measured, command in zip((plus, minus, plus_again, minus_again), commands * 2, strict=True):
                            torch.testing.assert_close(measured["action"], command.cpu(), atol=0, rtol=0)
                        positive &= same_plus
                        negative &= same_minus
                        if (args.grip_tail or args.early_exploration_amplitude or args.zero_exploration_anchor
                                or args.low_exploration_frequency or args.fingertip_twist or args.fingertip_preload):
                            if args.grip_tail:
                                variant_name = "grip"
                                variant_commands = [grip_tail(path) for path in commands]
                            elif args.zero_exploration_anchor:
                                variant_name = "zero_anchor"
                                zero_offsets = args.sustained_exploration * exploration[:, direction]
                                variant_commands = (zero_offsets, -zero_offsets)
                            elif args.low_exploration_frequency:
                                variant_name = "low_frequency"
                                slow_offsets = args.sustained_exploration * slower[:, direction]
                                variant_commands = (slow_offsets, -slow_offsets)
                            elif args.fingertip_twist or args.fingertip_preload:
                                variant_name = "fingertip_preload" if args.fingertip_preload else "fingertip_twist"
                                variant_commands = directed[:, direction].unbind(dim=1)
                            else:
                                variant_name = "early_amplitude"
                                fraction = args.early_exploration_amplitude / args.sustained_exploration
                                variant_commands = [path.clone() for path in commands]
                                for path in variant_commands:
                                    path[:, :12] = torch.lerp(anchor[:, None], path[:, :12], fraction)
                            variant_arms = []
                            for side, path in zip(("plus", "minus"), variant_commands, strict=True):
                                good, new = branch(f"{variant_name}_{side}{tag}", center, sequence=path)
                                good_repeat, new_repeat = branch(f"repeated_{variant_name}_{side}{tag}", center,
                                                                sequence=path)
                                for measured in (new, new_repeat):
                                    torch.testing.assert_close(measured["action"], path.cpu(), atol=0, rtol=0)
                                variant_arms.append((good & good_repeat, new, new_repeat))
                            positive &= variant_arms[0][0]
                            negative &= variant_arms[1][0]
                    elif args.matched_gait_mix:
                        mix = args.matched_gait_mix
                        retained_prefix = (release_prefix if direction % 2 else policy_prefix) if gait_delay else None

                        def gait_feedback(feedback, tick, arm):
                            if tick < gait_delay:
                                return retained_prefix[:, tick]
                            phase_command = gait[arm, :, tick - gait_delay]
                            if args.gait_amplitude_boost:
                                strength = args.gait_amplitude_boost if direction % 2 else mix
                                return headroom_gait(feedback, phase_command, strength)
                            return (1. - mix) * feedback + mix * phase_command

                        positive, plus = branch("plus" + tag, center, lambda fb, tick: gait_feedback(fb, tick, 0))
                        negative, minus = branch("minus" + tag, center, lambda fb, tick: gait_feedback(fb, tick, 1))
                        same_plus, plus_again = branch("repeated_plus" + tag, center,
                                                       sequence=plus["action"].to(center.device))
                        same_minus, minus_again = branch("repeated_minus" + tag, center,
                                                         sequence=minus["action"].to(center.device))
                        positive &= same_plus
                        negative &= same_minus
                    elif args.matched_release_probe:
                        sequence = release_prefix if direction else policy_prefix

                        def delayed_probe(feedback,tick,sign):
                            if tick < args.release_prefix_steps:
                                return sequence[:, tick]
                            return center + sign * scaled

                        positive,plus=branch("plus"+tag,center,lambda feedback,tick:delayed_probe(feedback,tick,1))
                        negative,minus=branch("minus"+tag,center,lambda feedback,tick:delayed_probe(feedback,tick,-1))
                    elif args.pitch_feedback:
                        def pitch(feedback,tick,sign):
                            space=(1-feedback.abs()).clamp_min(0.)
                            pulse=pitch_gait_pulse(phase+tick*phase_step,gait_sign,scaled,space)
                            return feedback+sign*pulse
                        positive,plus=branch("plus"+tag,center,lambda feedback,tick:pitch(feedback,tick,1))
                        negative,minus=branch("minus"+tag,center,lambda feedback,tick:pitch(feedback,tick,-1))
                    elif args.audit_candidates:
                        if args.matched_pulse_order:
                            ordered_commands = reversed_pulse_pair(
                                center, scaled, nominal["action"].to(center.device), args.pulse_steps)
                        def probe(name, sign):
                            if args.matched_pulse_order:
                                return branch(name + tag, center, sequence=ordered_commands[0 if sign > 0. else 1])
                            if fixed_pulse:
                                return branch(name + tag, (center+sign*scaled).clamp(-1.,1.))
                            return branch(name + tag, center,
                                          lambda feedback,tick:(feedback+sign*scaled).clamp(-1.,1.))
                        positive,plus=probe("plus",1.)
                        negative,minus=probe("minus",-1.)
                        if args.replicate_candidate_audit:
                            same_plus,plus_again=probe("repeated_plus",1.)
                            same_minus,minus_again=probe("repeated_minus",-1.)
                            positive &= same_plus
                            negative &= same_minus
                    else:
                        positive,plus=branch("plus"+tag,center+scaled)
                        negative,minus=branch("minus"+tag,center-scaled)
                    accepted=valid & positive & negative
                    if not accepted.any():
                        continue
                    unique|=accepted
                    ids=accepted.nonzero().flatten()
                    start_state = at.get("physical_state", plus["state"])
                    batch=dict(image=prefix[ids],prop=proprio[ids],goal_image=goal_image[ids],
                               physical_goal=goal_label[ids],state=start_state[ids],
                               reset_reference=reference[ids],snapshot_stream=ids,
                               perturbation=torch.full_like(ids,direction))
                    if args.record_opposite_goal:
                        batch.update(other_goal_image=other_goal_image[ids],other_physical_goal=other_physical_goal[ids])
                    if paired_goals is not None:
                        _, other_image, other_label, _ = paired_goals[1 - condition]
                        batch.update(other_goal_image=other_image[ids], other_physical_goal=other_label[ids],
                                     goal_condition=torch.full_like(ids, condition))
                    if args.record_goal_progress_steps:
                        batch["prior_goal_progress_deg"]=prior_progress[ids]
                    if gradient is not None and not args.matched_stage3_probe:
                        batch["gradient_aligned"]=(guided.cpu()[ids] if direction==0 else torch.zeros_like(ids,dtype=torch.bool))
                    if len(pulse_scales)>1:
                        batch["pulse_scale"]=torch.full((len(ids),),scale)
                    for key in ("action","target","valid","drop","next_image","next_prop","observed_valid"):
                        batch[key]=torch.stack((plus[key][ids],minus[key][ids]),1)
                    if args.audit_candidates:
                        for key in ("action","target","valid","drop"):
                            batch["nominal_" + key]=nominal[key][ids]
                        if args.horizon <= 20:
                            for key in ("next_image","next_prop","observed_valid"):
                                batch["nominal_" + key]=nominal[key][ids]
                        for key in ("target","valid","drop"):
                            batch["repeat_" + key]=repeat[key][ids]
                            if args.replicate_candidate_audit:
                                batch["replicate_" + key]=torch.stack((plus_again[key][ids],minus_again[key][ids]),1)
                        if args.replicate_candidate_audit and (args.horizon <= 20 or args.matched_gait_mix):
                            batch["replicate_action"]=torch.stack((plus_again["action"][ids],minus_again["action"][ids]),1)
                            batch["repeat_action"]=repeat["action"][ids]
                        if args.matched_gait_mix:
                            batch["gait_budget"] = gait[:, ids].norm(dim=-1).transpose(0, 1).cpu() * mix
                            if args.earlier_age is not None:
                                batch["gait_offsets"] = gait[:, ids].transpose(0, 1).cpu() * mix
                        batch["nominal_prefix_repeatable"] = repeated[ids]
                        batch["object_id"] = original["object_id"][ids, 0]
                    if args.record_branch_contacts:
                        torch.testing.assert_close(plus["start_contact"][ids], minus["start_contact"][ids])
                        batch["start_contact"] = plus["start_contact"][ids]
                        batch["next_contact"] = torch.stack((plus["next_contact"][ids], minus["next_contact"][ids]), 1)
                        batch["object_id"] = original["object_id"][ids, 0]
                    if args.record_contact_geometry:
                        torch.testing.assert_close(plus["start_contact_geometry"][ids], minus["start_contact_geometry"][ids])
                        batch["start_contact_geometry"] = plus["start_contact_geometry"][ids]
                        batch["next_contact_geometry"] = torch.stack(
                            (plus["next_contact_geometry"][ids], minus["next_contact_geometry"][ids]), 1)
                        batch["object_id"] = original["object_id"][ids, 0]
                    if args.record_contact_impulse:
                        batch["contact_angular_impulse"] = torch.stack(
                            (plus["contact_angular_impulse"][ids], minus["contact_angular_impulse"][ids]), 1)
                        if args.matched_pulse_order or args.sustained_exploration:
                            batch["replicate_contact_angular_impulse"] = torch.stack(
                                (plus_again["contact_angular_impulse"][ids], minus_again["contact_angular_impulse"][ids]), 1)
                        if args.audit_candidates:
                            batch["nominal_contact_angular_impulse"] = nominal["contact_angular_impulse"][ids]
                    if args.record_branch_commands:
                        torch.testing.assert_close(plus["start_command"][ids],minus["start_command"][ids])
                        batch["start_command"] = plus["start_command"][ids]
                        batch["next_command"] = torch.stack((plus["next_command"][ids],minus["next_command"][ids]),1)
                        if "next_command_filter" in plus:
                            for key in ("start_command_filter", "command_limit_lo", "command_limit_hi"):
                                torch.testing.assert_close(plus[key][ids],minus[key][ids])
                                batch[key] = plus[key][ids]
                            batch["next_command_filter"] = torch.stack(
                                (plus["next_command_filter"][ids],minus["next_command_filter"][ids]),1)
                    if (args.grip_tail or args.early_exploration_amplitude or args.zero_exploration_anchor
                            or args.low_exploration_frequency or args.fingertip_twist or args.fingertip_preload):
                        for key in ("action", "target", "valid", "drop", "next_image", "next_prop",
                                    "observed_valid", "next_contact", "next_contact_geometry", "contact_angular_impulse"):
                            batch[f"{variant_name}_{key}"] = torch.stack([arm[1][key][ids] for arm in variant_arms], dim=1)
                            if key in ("action", "target", "valid", "drop", "contact_angular_impulse"):
                                batch[f"replicate_{variant_name}_{key}"] = torch.stack(
                                    [arm[2][key][ids] for arm in variant_arms], dim=1)
                        if args.zero_exploration_anchor:
                            for key in ("next_command", "next_command_filter"):
                                for name, sides in (("zero_anchor_", [arm[1] for arm in variant_arms]),
                                                    ("replicate_zero_anchor_", [arm[2] for arm in variant_arms]),
                                                    ("replicate_", [plus_again, minus_again])):
                                    batch[name + key] = torch.stack([arm[key][ids] for arm in sides], dim=1)
                        elif args.fingertip_twist or args.fingertip_preload:
                            torch.testing.assert_close(batch[f"{variant_name}_action"].norm(dim=-1),
                                                       batch["action"].norm(dim=-1))
                        elif not args.low_exploration_frequency:
                            identical = slice(0, 12) if args.grip_tail else slice(12, None)
                            torch.testing.assert_close(batch[f"{variant_name}_action"][:, :, identical],
                                                       batch["action"][:, :, identical], atol=0, rtol=0)
                    samples.append(batch)
            attempted_scales=args.directions*len(pulse_scales)
            metadata=dict(**identity,attempted=args.envs*attempted_scales,accepted=sum(len(s["state"]) for s in samples),
                          distinct_envs=args.envs,distinct_accepted_starts=int(unique.sum()),directions=args.directions,
                          active_contact_starts=int(contact_start.sum())*attempted_scales,behavior=str(args.policy.resolve()),
                          center_recovery=cfg.center_recovery,snapshot=True,starts=starts,repeatability=repeat_report,
                          feedback_uses_recorded_frames=bool(args.feedback_recovery))
            if samples and "next_command_filter" in samples[0]:
                metadata["command_calibration"] = command_calibration(sim.layout.term)
            if args.record_contact_geometry:
                metadata["contact_control_dt"] = sim.env.step_dt
            batch = samples[0] if samples else {}
            if len(samples) > 1:
                batch = {key:torch.cat([sample[key] for sample in samples]) for key in batch}
            return metadata, batch

        def publish(metadata, batch, dest, checked):
            if batch or args.earlier_age is not None:
                temp = dest.with_suffix(".tmp")
                torch.save(dict(meta=metadata,batch=batch),temp)
                temp.replace(dest)
            write_check(checked,metadata)
            print(json.dumps(metadata),flush=True)

        paired_batches = {}
        for fork_age, at, output, check in starts_by_age:
            fork_identity = dict(identity, rollin=fork_age)
            if not (args.compare_audit_pulses or args.paired_goal_rollouts):
                metadata, batch = collect_at_snapshot(at, fork_identity, args.fixed_audit_pulse)
            else:
                results = {}
                for mode in ((0, 1) if seed % 2 else (1, 0)):
                    if args.paired_goal_rollouts:
                        results[mode] = collect_at_snapshot(at, fork_identity, args.fixed_audit_pulse, mode)
                    else:
                        results[mode] = collect_at_snapshot(at, fork_identity, bool(mode))
                first_audit, second_audit = (results[mode][0] for mode in (0, 1))
                parts = []
                for mode in (0, 1):
                    rows = results[mode][1]
                    if rows:
                        if args.compare_audit_pulses:
                            rows["pulse_mode"] = torch.full_like(rows["perturbation"], mode)
                        parts.append(rows)
                batch = {key:torch.cat([part[key] for part in parts]) for key in parts[0]} if parts else {}
                metadata = dict(
                    first_audit, attempted=first_audit["attempted"]+second_audit["attempted"],
                    accepted=first_audit["accepted"]+second_audit["accepted"],
                    distinct_accepted_starts=len(batch["snapshot_stream"].unique()) if batch else 0,
                    active_contact_starts=first_audit["active_contact_starts"]+second_audit["active_contact_starts"])
                if args.paired_goal_rollouts:
                    metadata["goal_rollout_checks"] = {"first": first_audit, "opposite": second_audit}
                else:
                    metadata.update(pulse_modes={"feedback":0,"fixed":1},
                                    pulse_mode_checks={"feedback":first_audit,"fixed":second_audit})
            if paired_sustained:
                paired_batches[fork_age] = (metadata, batch, output, check)
            else:
                publish(metadata, batch, output, check)
        if earlier is not None:
            pair = dict(shared_rollin_id=identity["shared_rollin_id"], seed=seed,
                        earlier_age=args.earlier_age, later_age=age)
            if paired_sustained:
                earlier_rows, _ = matched_sustained_command_indices(
                    paired_batches[args.earlier_age][1], paired_batches[age][1])
                pair["matched_sustained_command_pairs"] = len(earlier_rows)
                for collected in paired_batches.values():
                    publish(*collected)
            write_check(pair_manifest, pair)


def main():
    from train import add_environment_profile_args

    ap=argparse.ArgumentParser(description=__doc__)
    add_environment_profile_args(ap)
    for key in ("policy","out"):
        ap.add_argument("--"+key,required=True,type=Path)
    ap.add_argument("--device",choices=("cuda:0","cpu"),default="cuda:0")
    ap.add_argument("--envs",type=int,default=24)
    ap.add_argument("--seeds",type=int,nargs="+",required=True)
    ap.add_argument("--ages",type=int,nargs="+",required=True)
    ap.add_argument("--earlier-age",type=int,
                    help="Fork twice from one continuous roll-in with matched commands and the original task goal.")
    ap.add_argument("--horizon",type=int,default=20)
    ap.add_argument("--pulse-steps",type=int,default=4)
    ap.add_argument("--pulse-scale",type=float,default=1.,
                    help="Scale the realized symmetric joint perturbation after matching joint limits.")
    ap.add_argument("--matched-pulse-scale",type=float,
                    help="Collect both the full-scale and this smaller perturbation from one saved snapshot.")
    ap.add_argument("--directions",type=int,default=1,help="Independent symmetric action directions from each restored start.")
    perturbation=ap.add_mutually_exclusive_group()
    perturbation.add_argument("--finger-pulses",action="store_true",
                              help="Perturb three flexion joints of one finger together instead of independent joints.")
    perturbation.add_argument("--matched-finger-sweep",action="store_true",
                              help="Compare each finger's flexion pulse with an equal-norm random pulse on the same grasp.")
    perturbation.add_argument("--matched-opposed-fingers",action="store_true",
                              help="Compare three opposing finger groups with equal-norm random pulses on the same grasp.")
    perturbation.add_argument("--matched-gait-mix", type=float, default=0.,
                              help="Compare three signed finger cycles to joint-permuted cycles at equal per-step budgets.")
    perturbation.add_argument("--sustained-exploration", type=float, default=0.,
                              help="Use six open-loop action pairs across all 20 steps at this headroom fraction.")
    variant = ap.add_mutually_exclusive_group()
    variant.add_argument("--grip-tail", action="store_true",
                         help="Compare sustained exploration with a matched 12-step prefix and an eight-step target hold.")
    variant.add_argument("--early-exploration-amplitude", type=float, default=0.,
                         help="Attenuate the first 12 steps while retaining the last eight original commands.")
    variant.add_argument("--zero-exploration-anchor", action="store_true",
                         help="Compare the same sustained waveform around zero incremental command.")
    variant.add_argument("--low-exploration-frequency", action="store_true",
                         help="Compare 0.30–0.65 Hz against 0.65–1.35 Hz with the same zero-centered waveform family.")
    variant.add_argument("--fingertip-twist", action="store_true",
                         help="Compare matched-energy zero-centered cycles with public-proprioceptive fingertip twists.")
    variant.add_argument("--fingertip-preload", action="store_true",
                         help="Compare distal circular motion against simultaneous or six-step shell preload.")
    ap.add_argument("--exploration-center", choices=("previous", "zero"), default="previous")
    ap.add_argument("--gait-release-strength", type=float, default=0.,
                    help="Compare the same signed cycles after a nominal versus an alternating finger-release prefix.")
    ap.add_argument("--gait-amplitude-boost", type=float, default=0.,
                    help="Compare two gains for the same bounded gait offset around the visual Actor command.")
    perturbation.add_argument("--matched-release-probe",action="store_true",
                              help="Measure the same pulse after nominal feedback and an alternating finger release.")
    ap.add_argument("--release-prefix-steps",type=int,default=8)
    ap.add_argument("--release-strength",type=float,default=.25)
    perturbation.add_argument("--pitch-pulses",action="store_true",
                              help="Use the multiobject pitch exploration pattern at the same achievable action norm.")
    perturbation.add_argument("--pitch-feedback",action="store_true",
                              help="Advance the pitch pattern while using fresh visual feedback during the pulse.")
    ap.add_argument("--gradient-models",type=Path,help="Use the first paired perturbation to test the current actor's imagined reward gradient.")
    perturbation.add_argument("--matched-stage3-probe", action="store_true",
                               help="Compare full Stage 3, rotation-only and random action directions.")
    perturbation.add_argument("--matched-pulse-order", action="store_true",
                               help="Swap two opposite pulse halves and replay identical commands afterward.")
    ap.add_argument("--comparison-gradient-models", type=Path, nargs=2, metavar=("FIRST", "SECOND"),
                    help="Use two additional full Stage 3 gradients for the matched three-direction probe.")
    ap.add_argument("--feedback-recovery",action="store_true",
                    help="After the pulse, execute the same visual actor separately on each branch's observed history.")
    ap.add_argument("--audit-candidates",action="store_true",
                    help="Save the nominal visual feedback rollout and photograph only the first 20 future ticks.")
    pulse = ap.add_mutually_exclusive_group()
    pulse.add_argument("--fixed-audit-pulse",action="store_true",
                       help="Hold the candidate command through the short pulse before returning to visual feedback.")
    pulse.add_argument("--compare-audit-pulses",action="store_true",
                       help="Measure fixed and feedback pulses from the same simulator restore point.")
    ap.add_argument("--replicate-candidate-audit",action="store_true",
                    help="Repeat all matched candidates to verify the selected action under contact variability.")
    ap.add_argument("--record-branch-contacts", action="store_true",
                    help="Record simulated finger and palm contact targets for Stage 2 only.")
    ap.add_argument("--record-contact-geometry", action="store_true",
                    help="Archive simulator contact geometry and wrenches as Stage 2 labels.")
    ap.add_argument("--record-contact-impulse", action="store_true",
                    help="Integrate the solved angular impulse over physics substeps for the first four commands.")
    ap.add_argument("--record-branch-commands", action="store_true",
                    help="Save integrated joint targets as training labels for actuator response analysis.")
    ap.add_argument("--record-opposite-goal", action="store_true",
                    help="Also archive the inverse task goal image and rotation as paired Stage 2 labels.")
    ap.add_argument("--paired-goal-rollouts", action="store_true",
                    help="Run both opposite local goal images from each restored physical grasp.")
    ap.add_argument("--episode-goal-range",type=float,nargs=2,metavar=("MIN_DEG","MAX_DEG"),
                    help="Sample the original visual command at episode reset from this rotation range.")
    ap.add_argument("--record-goal-progress-steps",type=int,default=0,
                    help="Save recent measured goal progress as a label at the fork. Use the original episode goal.")
    ap.add_argument("--local-goal",type=float,nargs=2,metavar=("MIN_DEG","MAX_DEG"),
                    help="At the snapshot, render a shared new goal in this range from the measured starting orientation.")
    ap.add_argument("--local-goal-axis",choices=("x+","x-","y+","y-","z+","z-"),
                    help="Choose the dominant local goal axis. Opposite signs use exact opposite rotations at the same seed.")
    args=ap.parse_args()
    if args.episode_goal_range is not None and not 0<args.episode_goal_range[0]<args.episode_goal_range[1]<=55:
        ap.error("Invalid episode goal range")
    if args.local_goal is not None and not 0<args.local_goal[0]<args.local_goal[1]<=55:
        ap.error("Invalid local goal range")
    if args.local_goal_axis is not None and args.local_goal is None:
        ap.error("Choosing a goal axis requires a local goal range")
    if args.record_opposite_goal and args.local_goal is not None:
        ap.error("Opposite goal pairs refer to the original episode goal")
    if args.paired_goal_rollouts and (
            args.local_goal is None or not args.audit_candidates or not args.replicate_candidate_audit
            or args.compare_audit_pulses or args.gradient_models is not None):
        ap.error("Paired goal rollouts require local goals and replicated candidate audits")
    if args.matched_stage3_probe and (not args.gradient_models or not args.fixed_audit_pulse
            or not args.replicate_candidate_audit or args.directions != 3 or args.horizon != 20):
        ap.error("The Stage 3 probe requires model weights, three fixed and repeated pulses, and a 20-step rollout")
    if args.comparison_gradient_models and not args.matched_stage3_probe:
        ap.error("Comparison gradient models require the matched Stage 3 probe")
    if args.matched_pulse_order and (
            not args.audit_candidates or not args.replicate_candidate_audit or args.compare_audit_pulses
            or args.gradient_models or args.paired_goal_rollouts or args.pulse_steps % 2
            or not 2 <= args.pulse_steps < args.horizon or args.horizon != 20):
        ap.error("The order probe needs even pulses, common 20-step commands and repeated candidate audits")
    if (not 0<=args.record_goal_progress_steps<=min(args.ages)
            or (args.record_goal_progress_steps and args.local_goal is not None)):
        ap.error("Recent goal progress needs a window within the roll-in and the original episode goal")
    if args.pitch_feedback and (not args.feedback_recovery or args.gradient_models is not None):
        ap.error("Pitch feedback exploration requires continuous visual feedback and its own action perturbation")
    if args.audit_candidates and (not args.feedback_recovery or args.matched_release_probe
            or args.pitch_feedback or args.matched_pulse_scale is not None):
        ap.error("Candidate audits compare symmetric feedback pulses and one nominal visual rollout")
    if args.replicate_candidate_audit and not args.audit_candidates:
        ap.error("Candidate replication requires the action selection audit")
    if args.fixed_audit_pulse and not args.audit_candidates:
        ap.error("Fixed retained commands require the candidate audit")
    if args.compare_audit_pulses and not args.audit_candidates:
        ap.error("Matched feedback and fixed pulses require the candidate audit")
    if args.record_contact_impulse and not args.record_contact_geometry:
        ap.error("Recording contact impulse requires grouped contact geometry")
    if args.matched_finger_sweep and (args.directions != 10 or args.gradient_models or args.matched_pulse_scale is not None):
        ap.error("The finger sweep uses ten directions, one digit and one equal-norm random pulse for each finger")
    if args.matched_opposed_fingers and (args.directions != 6 or args.gradient_models):
        ap.error("Opposing finger groups use six directions to alternate structured and equal-norm random pulses")
    if args.matched_gait_mix and (
            not 0 < args.matched_gait_mix <= 1 or args.directions != 6 or args.gradient_models
            or not args.replicate_candidate_audit or args.fixed_audit_pulse or args.compare_audit_pulses
            or args.paired_goal_rollouts):
        ap.error("Matched gait requires six replicated feedback directions and a mix in (0, 1]")
    if args.sustained_exploration and (
            not 0 < args.sustained_exploration <= 1 or args.horizon != 20 or args.pulse_steps != 20
            or args.directions != 6 or not args.replicate_candidate_audit or args.gradient_models
            or args.fixed_audit_pulse or args.compare_audit_pulses or args.paired_goal_rollouts
            or args.pulse_scale != 1.):
        ap.error("Sustained exploration needs six replicated full 20-step sequences")
    if args.sustained_exploration and args.earlier_age is not None and (
            args.exploration_center != "zero" or args.grip_tail or args.early_exploration_amplitude
            or args.zero_exploration_anchor or args.low_exploration_frequency or args.fingertip_twist
            or args.fingertip_preload or args.pitch_pulses):
        ap.error("Paired-age sustained exploration needs the same unmodified zero-centered sequences")
    if ((args.grip_tail or args.early_exploration_amplitude or args.zero_exploration_anchor
         or args.low_exploration_frequency or args.fingertip_twist or args.fingertip_preload) and not (
            args.sustained_exploration and args.record_branch_contacts and args.record_contact_geometry
            and args.record_contact_impulse)):
        ap.error("The exploration contrast needs sustained exploration and physical contact records")
    if args.zero_exploration_anchor and (not args.record_branch_commands or args.exploration_center != "previous"):
        ap.error("The zero-anchor comparison needs the previous-command baseline and measured actuator targets")
    if (args.low_exploration_frequency or args.fingertip_twist or args.fingertip_preload) and args.exploration_center != "zero":
        ap.error("This exploration comparison needs a zero-centered baseline")
    if args.early_exploration_amplitude and not 0 < args.early_exploration_amplitude < args.sustained_exploration:
        ap.error("The alternative amplitude must be positive and lower than sustained exploration")
    if args.gait_release_strength and (
            not args.matched_gait_mix or not 0 < args.gait_release_strength <= 1
            or not 2 <= args.release_prefix_steps < args.pulse_steps or args.release_prefix_steps % 2):
        ap.error("A gait release needs a positive strength and an even prefix shorter than the gait intervention")
    if args.gait_amplitude_boost and (
            args.gait_release_strength or not 0 < args.matched_gait_mix < args.gait_amplitude_boost <= 1
            or not 2 <= args.release_prefix_steps < args.pulse_steps or args.release_prefix_steps % 2):
        ap.error("A gait amplitude comparison needs two increasing gains and a shared nominal prefix")
    if args.matched_release_probe and (args.directions != 2 or not args.feedback_recovery or args.gradient_models
            or args.matched_pulse_scale is not None or args.earlier_age is not None
            or not 2<=args.release_prefix_steps<args.horizon-args.pulse_steps
            or args.release_prefix_steps % 2 or not 0.<args.release_strength<=1.):
        ap.error("Release probes need two prefixes, an even release window and a subsequent fixed pulse with feedback recovery")
    if args.earlier_age is not None and (not 0<=args.earlier_age<min(args.ages) or args.local_goal is not None
            or args.gradient_models or args.pitch_feedback or args.matched_pulse_scale is not None
            or args.record_goal_progress_steps):
        ap.error("Paired ages need increasing times, the original episode goal and matched fixed pulses")
    if min(args.ages)<0 or min(args.horizon,args.envs,args.pulse_steps,args.directions)<1 or args.pulse_steps>args.horizon:
        ap.error("Invalid physical rollout dimensions")
    if not 0.<args.pulse_scale<=1.:
        ap.error("The perturbation scale must be in (0, 1]")
    if args.matched_pulse_scale is not None and (not 0.<args.matched_pulse_scale<1. or args.pulse_scale!=1.):
        ap.error("Matched pulses require one full-size pulse and a strictly smaller companion")
    if args.device!="cpu" and torch.cuda.device_count()!=1:
        ap.error("Expose one designated GPU")
    torch.set_num_threads(1)
    wp.set_device(args.device)
    digest=hashlib.sha256(args.policy.read_bytes()).hexdigest()
    policy=torch.jit.load(str(args.policy),map_location=args.device).eval()
    for param in policy.parameters():
        param.requires_grad_(False)
    gradient=None
    comparison_gradients = ()
    if args.gradient_models:
        from collect_forks import build_arg_parser
        gradient=RewardGradient(args.gradient_models,args.device,build_arg_parser().parse_args([]),
                                with_critic=args.matched_stage3_probe)
        gradient.validate(policy)
        if args.comparison_gradient_models:
            comparison_gradients = tuple(
                RewardGradient(path, args.device, build_arg_parser().parse_args([]), with_critic=True)
                for path in args.comparison_gradient_models
            )
            for model in comparison_gradients:
                model.validate(policy)
    for i,seed in enumerate(args.seeds):
        collect(args,policy,digest,seed,args.ages[i%len(args.ages)],gradient,comparison_gradients)


if __name__=="__main__":
    main()
