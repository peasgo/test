"""Online three-stage training for the recurrent image-goal policy."""
import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import time

import torch
import warp as wp

from deploy import ImageGoalPolicy
from fork_loss import BlindFingerGaitExplorer, ForkReplay, fork_objective
from learning import (AXIS_NAMES, LatentTurnHead, LatentWorld, RelativeGoalHead, RecordedTurnReplay, SequenceReplay, paired_supervision, actor_update, critic_network, fit_critic, command_memory_loss,
                      hidden_widths, model_objective, masks, optimize, pack_image, unpack_image, reset_anchor_loss,
                      sensor_action_consistency, sequence_states, signed_dominant_axis)
from transfer_policy import export_policy
from task_adapter import add_environment_profile_args, apply_environment_profile
from task_adapter import TASK_FIELDS, ServoReward, TaskReward, build_arg_parser, geodesic_error, label, paired_value_labels, relative_quat
from in_hand_rotation_mjlab.world_model import record
from multiobj.multiobj_env import OpenPalmGoalEnv, build_multiobj_rgb_env, read_d405_rgbd_4ch
from so3_task import axis_angle_quat, quat_mul, quat_conj, quat_log, sample_so3_goals


def training_near_goals(update, duration, initial, fraction):
    normal=(fraction,18.,32.)
    if not duration:
        return normal
    remaining=max(0.,1.-update/duration)
    return tuple(base+(start-base)*remaining for start,base in zip(initial,normal))


def sample_goal_axes(count, device, generator=None, focus=None):
    axes = torch.randn(count, 3, device=device, generator=generator)
    if focus is not None:
        direction, fraction = focus
        chosen = torch.rand(count, device=device, generator=generator) < fraction
        selected = axes[chosen]
        dim = "xyz".index(direction[0])
        dominant = selected.abs().argmax(-1, keepdim=True)
        largest = selected.gather(-1, dominant).squeeze(-1).abs()
        selected.scatter_(-1, dominant, selected[:, dim:dim+1].clone())
        selected[:, dim] = largest if direction[1] == "+" else -largest
        axes[chosen] = selected
    return axes


def sample_bounded_goals(origin, limits, generator, focus=None, *, axis_angle_scales=None):
    minimum, maximum = limits
    axes = sample_goal_axes(len(origin), origin.device, generator, focus)
    span = maximum - minimum
    if axis_angle_scales is not None:
        primary = axes.abs().argmax(dim=1, keepdim=True)
        signed_axis = primary[:, 0] * 2 + (axes.gather(1, primary)[:, 0] < 0).long()
        span = span * axes.new_tensor(axis_angle_scales)[signed_axis]
    angles = minimum + span * torch.rand(len(origin), device=origin.device, generator=generator)
    return quat_mul(axis_angle_quat(axes, angles.deg2rad()), origin)


def sample_continuation_goals(previous_origin, current, generator):
    """Aim a new training goal along the direction just achieved in the same grasp."""
    axis = quat_log(relative_quat(previous_origin, current))
    angle = 25. + 30. * torch.rand(len(current), device=current.device, generator=generator)
    return quat_mul(axis_angle_quat(axis, angle.deg2rad()), current)


class Interaction:
    def __init__(self, cfg, out, resources, policy, replay, device="cuda:0"):
        self.cfg, self.policy, self.replay = cfg, policy, replay
        split=getattr(cfg,"object_split","train")
        self.env, self.vec, self.layout, self.rec, _, _, self.extrinsics, self.objects, self.camera = build_multiobj_rgb_env(
            cfg, out, resources, device=device, split=split, untextured_prob=cfg.untextured_prob)
        self.renderer = OpenPalmGoalEnv(cfg, out, resources, batch_worlds=min(cfg.envs, 16), device=device,split=split)
        self.env.episode_length_buf.zero_()
        self.raw = record.read_state(self.env, self.layout)
        n = cfg.envs
        self.device = self.raw.device
        self.robot = self.env.scene["robot"]
        self.jids = self.layout.term.target_ids
        self.neutral = self.robot.data.default_joint_pos[0, self.jids]
        self.reward = TaskReward(self.neutral, self.layout.base_p[0], self.layout.base_q[0], self.env.step_dt, cfg)
        self.contacts=None
        if getattr(cfg,"contact_conditioned",False):
            from contact_labels import HandContacts
            self.contacts=HandContacts(self.env,self.objects,[self.robot.joint_names[i] for i in self.jids.tolist()])
        self.servo_enabled = bool(getattr(cfg,"servo_reward_scale",0.))
        self.max_command_error=0.
        if self.servo_enabled:
            self.reward.servo=ServoReward(self.reward.task,self.layout.term,cfg,cfg.servo_reward_scale)
        self.hidden = self.raw.new_zeros(n, policy.encoder.memory.hidden_size)
        self.public_reset_latent = torch.zeros_like(self.hidden) if getattr(cfg,"public_reward_anchors",False) else None
        self.response_explorer=getattr(cfg,"response_explorer",None)
        self.behavior_policy=getattr(cfg,"behavior_policy",None)
        if self.behavior_policy is not None:
            self.behavior_memory=torch.zeros_like(self.hidden)
            self.behavior_envs=torch.zeros(n,dtype=torch.bool,device=self.device)
            self.behavior_generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 251)
            self.behavior_peak_turn = self.raw.new_zeros(n)
            self.behavior_outcomes = torch.zeros((2, 5), dtype=torch.long, device=self.device)
        if self.response_explorer is not None:
            self.exploration_memory=torch.zeros_like(self.hidden)
            self.guided=torch.zeros(n,dtype=torch.bool,device=self.device)
        self.previous = self.raw.new_zeros(n, 21)
        self.age = torch.zeros(n, dtype=torch.long, device=self.device)
        self.stall_count = self.age.clone()
        self.hold = self.raw.new_zeros(n)
        self.anchor_error = self.hold.clone()
        self.initial_q = self.raw.new_zeros(n, 4)
        self.goal_q = self.initial_q.clone()
        self.relative_goal = self.initial_q.clone()
        self.info = self.raw.new_zeros(n, 29)
        self.goal_image = torch.empty(n, 4, 96, 128, dtype=torch.uint8, device=self.device)
        self.paired_goals = getattr(cfg, "paired_goals", False)
        if self.paired_goals:
            self.other_goal_image = torch.empty_like(self.goal_image)
            self.other_goal_q = torch.empty_like(self.relative_goal)
        self.exploration = torch.zeros_like(self.previous)
        self.env_slots = torch.arange(n,device=self.device)
        self.episodes = torch.zeros_like(self.env_slots)
        self.clean = self.env_slots % 4 == 0
        self.full_episode = torch.zeros_like(self.clean)
        self.goal_generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 1)
        self.near_goal_axis = getattr(cfg, "near_goal_axis", None)
        self.near_axis_angle_scales = getattr(cfg, "near_axis_angle_scales", None)
        self.seen = set()
        self.totals = dict(stalls=0, drops=0, timeouts=0, hits=0)
        self.continuation_fraction = getattr(cfg, "continue_grasp_fraction", 0.)
        if self.continuation_fraction:
            self.continuation_generator = torch.Generator(device=self.device).manual_seed(cfg.seed + 211)
            self.physical_origin = self.initial_q.clone()
            self.physical_turned_45 = torch.zeros_like(self.clean)
            self.continuation_active = torch.zeros_like(self.clean)
            self.totals.update(continued_grasps=0, continuation_hits=0, physical_grasps_ended=0,
                               physical_grasps_turned_45deg=0)
        self.gait = None
        if getattr(cfg, "gait_explore_fraction", 0.):
            self.gait = BlindFingerGaitExplorer(n, self.env.step_dt, self.device, cfg.seed + 181,
                                               cfg.gait_explore_fraction, cfg.gait_explore_amplitude,
                                               headroom=getattr(cfg, "gait_explore_headroom", False),
                                               window=getattr(cfg, "gait_explore_window", None))
            self.totals.update(gait_action_steps=0, gait_episodes=0, gait_episodes_with_20deg_turn=0, gait_hits=0, gait_drops=0,
                               noise_episodes=0, noise_episodes_with_20deg_turn=0, noise_hits=0, noise_drops=0)
        self.new_episode(torch.arange(n, device=self.device))

    @torch.no_grad()
    def new_episode(self, ids, continuing=False):
        if getattr(self.cfg,"full_episode_fraction",0.):
            self.full_episode[ids]=torch.rand(len(ids),device=self.device)<self.cfg.full_episode_fraction
        if getattr(self.cfg,"rotate_clean",False):
            self.clean[ids] = (ids + ids // 24 + self.episodes[ids]) % 4 == 0
            self.episodes[ids] += 1
        if self.gait is not None:
            self.gait.reset(ids, ~self.clean[ids])
        if self.response_explorer is not None:
            self.exploration_memory[ids]=0.
            self.guided[ids]=(~self.clean[ids]) & (torch.rand(len(ids),device=self.device)<self.cfg.guided_fraction)
        if self.behavior_policy is not None:
            self.behavior_memory[ids]=0.
            self.behavior_peak_turn[ids] = 0.
            probability = torch.rand(len(ids), device=self.device, generator=self.behavior_generator)
            self.behavior_envs[ids] = (~self.clean[ids]) & (probability < self.cfg.behavior_fraction)
            if self.response_explorer is not None:
                self.guided[ids]&=~self.behavior_envs[ids]
        self.age[ids] = 0
        self.hidden[ids] = 0
        if not continuing:
            self.previous[ids] = 0
        self.exploration[ids] = 0
        self.stall_count[ids] = 0
        self.hold[ids] = 0
        q0 = self.raw[ids, 66:70]
        if self.continuation_fraction:
            self.continuation_active[ids] = continuing
            if not continuing:
                self.physical_origin[ids] = q0
                self.physical_turned_45[ids] = False
        command_reference=getattr(self.cfg,"actor_command_reference",False)
        origin=q0
        if command_reference:
            origin=torch.zeros_like(q0)
            origin[:,0]=1.
        if continuing:
            target = sample_continuation_goals(self.initial_q[ids], q0, self.continuation_generator)
        else:
            target = self.sample_episode_goals(origin)
        relative = target if command_reference else relative_quat(q0,target)
        if command_reference:
            target=quat_mul(relative,q0)
        self.initial_q[ids], self.goal_q[ids] = q0, target
        self.relative_goal[ids] = relative
        self.info[ids] = torch.cat((self.raw[ids, :21], self.reward.task.world_pos(self.raw[ids]),
                                    self.relative_goal[ids], self.hold[ids, None]), -1)
        self.anchor_error[ids] = geodesic_error(q0, target)
        obj = self.objects.obj_idx[ids]
        self.seen.update(obj.tolist())
        self.goal_image[ids] = self.render_goal(ids, target)
        if self.paired_goals:
            inverse = quat_conj(self.relative_goal[ids])
            self.other_goal_q[ids] = inverse
            self.other_goal_image[ids] = self.render_goal(ids, quat_mul(inverse, q0))

    def sample_episode_goals(self, origin):
        episode_limits = getattr(self.cfg, "episode_goal_range_deg", None)
        if episode_limits is None:
            target = sample_so3_goals(origin, math.radians(55), math.radians(25), device=self.device,
                                      full_so3_prob=0., generator=self.goal_generator)
        else:
            target = sample_bounded_goals(origin, episode_limits, self.goal_generator)
        fraction, minimum, maximum = getattr(
            self.cfg, "near_goal_distribution", (getattr(self.cfg, "near_goal_fraction", 0.), 18., 32.))
        if fraction:
            near = torch.rand(len(origin), device=self.device, generator=self.goal_generator) < fraction
            if near.any():
                target[near] = sample_bounded_goals(
                    origin[near], (minimum, maximum), self.goal_generator, self.near_goal_axis,
                    axis_angle_scales=getattr(self, "near_axis_angle_scales", None))
        if getattr(self.cfg, "wide_goal_fraction", 0.):
            wide = torch.rand(len(origin), device=self.device, generator=self.goal_generator) < self.cfg.wide_goal_fraction
            nw = int(wide.sum())
            if nw:
                axes = torch.randn(nw, 3, device=self.device, generator=self.goal_generator)
                angle = 55. + (self.cfg.wide_goal_max_deg - 55.) * torch.rand(nw, device=self.device, generator=self.goal_generator)
                target[wide] = quat_mul(axis_angle_quat(axes, angle.deg2rad()), origin[wide])
        return target

    def render_goal(self, ids, orientation):
        sim = self.env.sim.model
        image = self.renderer.render_goal_rgbd(self.objects.obj_idx[ids], self.objects.mat_idx[ids], orientation,
                                               sim.cam_pos[ids, self.camera], sim.cam_quat[ids, self.camera],
                                               object_rgba=sim.geom_rgba[ids, self.objects.vis_gid])
        return pack_image(image)

    def replay_goal_images(self, data, mask, orientation):
        image = self.renderer.render_goal_rgbd(
            data["goal_object"][mask],data["goal_material"][mask],orientation,
            data["goal_camera_pos"][mask],data["goal_camera_quat"][mask],object_rgba=data["goal_rgba"][mask])
        return pack_image(image)

    @torch.no_grad()
    def relabel_actor_goals(self, public_batch, candidates, rate, references=None, local_rate=0., axis_diagnostics=None):
        available = candidates["achieved_valid"]
        mask = available & (torch.rand(available.shape,device=available.device) < rate)
        if axis_diagnostics is not None:
            achieved = quat_log(relative_quat(candidates["start_quat"][mask], candidates["achieved_quat"][mask]))
            buckets = signed_dominant_axis(achieved)
            axis_diagnostics["actor_hindsight_eligible_count"] = available.sum()
            for axis, name in enumerate(AXIS_NAMES):
                axis_diagnostics[f"actor_hindsight_{name}_count"] = (buckets == axis).sum()
        local=torch.zeros_like(mask)
        if local_rate:
            local=(~mask) & (torch.rand(available.shape,device=available.device)<local_rate)
        selected=mask|local
        if selected.any():
            actual=candidates["achieved_quat"].clone()
            if local.any():
                n=int(local.sum())
                sampled=sample_goal_axes(n,self.device,focus=getattr(self,"near_goal_axis",None))
                axes=torch.nn.functional.normalize(sampled,dim=-1)
                angles=17.+9.*torch.rand(n,device=self.device)
                delta=axis_angle_quat(axes,angles.deg2rad())
                actual[local]=quat_mul(delta,candidates["start_quat"][local])
                references[1][local]=delta
            public_batch["other_goal_image"][selected] = self.replay_goal_images(candidates,selected,actual[selected])
            if references is not None and mask.any():
                from task_adapter import matrix_to_quat,rot6d_to_matrix
                references[1][mask] = matrix_to_quat(rot6d_to_matrix(candidates["achieved_rot6"][mask]))
        return mask.float().mean(),local

    @torch.no_grad()
    def relabel_achieved(self, batch):
        keep = batch["achieved_valid"] & (torch.rand_like(batch["hold"]) < self.cfg.hindsight_rate)
        near = (~keep) & (torch.rand_like(batch["hold"]) < self.cfg.local_goal_rate)
        selected=keep|near
        if selected.any():
            from task_adapter import matrix_to_quat, rot6d_to_matrix
            actual=batch["achieved_quat"].clone()
            relative=matrix_to_quat(rot6d_to_matrix(batch["achieved_rot6"]))
            n=int(near.sum())
            if n:
                axes=torch.randn(n,3,device=self.device)
                angles=(torch.rand(n,device=self.device)*32.).deg2rad()
                delta=axis_angle_quat(axes,angles)
                actual[near]=quat_mul(delta,batch["start_quat"][near])
                initial_relative=matrix_to_quat(rot6d_to_matrix(batch["state"][near,0,-6:]))
                relative[near]=quat_mul(delta,initial_relative)
            batch["other_goal_q"][selected] = relative[selected]
            batch["other_goal_image"][selected] = self.replay_goal_images(batch,selected,actual[selected])
        return keep.float().mean()

    @torch.no_grad()
    def collect(self, steps, actor_updates):
        # Encoder weights stay fixed throughout each collection block.
        goal_features = self.policy.encode_goal(unpack_image(self.goal_image))
        if self.behavior_policy is not None:
            behavior_goals=self.behavior_policy.encode_goal(unpack_image(self.goal_image))
        directed_sum = 0.
        clean_count = 0
        gait_steps = torch.zeros((), device=self.device, dtype=torch.long) if self.gait is not None else None
        for _ in range(steps):
            image = pack_image(read_d405_rgbd_4ch(self.env, self.layout, self.camera, out_hw=(96, 128)))
            q = self.robot.data.joint_pos_biased[:, self.jids]
            qd = self.robot.data.joint_vel[:, self.jids]
            prop = torch.cat((q, qd, self.previous), dim=-1)
            pre_observation_memory=self.hidden
            action, self.hidden = self.policy.step(unpack_image(image), prop, goal_features, self.hidden)
            if self.public_reset_latent is not None:
                self.public_reset_latent = torch.where(self.age[:,None]==0,self.hidden,self.public_reset_latent)
            rho = getattr(self.cfg,"explore_rho",0.)
            self.exploration.mul_(rho).add_(torch.randn_like(action), alpha=math.sqrt(1.-rho*rho))
            noise = self.exploration * (self.cfg.noise if actor_updates else self.cfg.warmup_noise)
            if self.response_explorer is not None:
                ids=self.guided.nonzero().flatten()
                if ids.numel():
                    anchor=self.response_explorer.encoder(unpack_image(image[ids]),prop[ids],self.exploration_memory[ids])
                    self.exploration_memory[ids]=anchor
                    relative=self.policy.actor.comparator(self.hidden[ids],goal_features[ids])
                    action[ids]=self.response_explorer.exploratory_action(anchor,action[ids],relative)
                    noise[ids]*=.4
            if self.behavior_policy is not None:
                ids=self.behavior_envs.nonzero().flatten()
                if ids.numel():
                    proposal,h=self.behavior_policy.step(unpack_image(image[ids]),prop[ids],behavior_goals[ids],
                                                         self.behavior_memory[ids])
                    self.behavior_memory[ids]=h
                    action[ids]=proposal
                    noise[ids] *= self.cfg.behavior_noise_scale
            if self.gait is not None:
                action = self.gait.actions(action, q - self.neutral, self.age)
                gait_steps += self.gait.at_age(self.age).sum()
                noise = torch.where(self.gait.active[:, None], 0., noise)
            action = (action + noise * (~self.clean[:, None])).clamp(-1, 1)
            goal_scene = {}
            if self.servo_enabled:
                from upstream_env import read_plant
                term=self.layout.term
                lower,upper=term._joint_limits(slice(None))
                bias=self.robot.data.encoder_bias[:,self.jids]
                if not term.cfg.clip_to_joint_limits:
                    lower,upper=torch.full_like(bias,-torch.inf),torch.full_like(bias,torch.inf)
                context=torch.cat((bias,lower.expand_as(bias),upper.expand_as(bias),read_plant(self.env)),1)
                command=self.raw[:,42:63]
                filtered=term._ema_action.clone()
                servo_row=torch.cat((command,filtered,context),1)
                expected_command,_=self.reward.servo.command(command,filtered,action,self.raw[:,:21],context)
            if (getattr(self.cfg,"hindsight_rate",0.) or getattr(self.cfg,"local_goal_rate",0.)
                    or getattr(self.cfg,"actor_hindsight_rate",0.) or getattr(self.cfg,"actor_local_goal_rate",0.)):
                model = self.env.sim.model
                goal_scene = dict(goal_object=self.objects.obj_idx.clone(), goal_material=self.objects.mat_idx.clone(),
                                  goal_camera_pos=model.cam_pos[:,self.camera].clone(),
                                  goal_camera_quat=model.cam_quat[:,self.camera].clone(),
                                  goal_rgba=model.geom_rgba[:,self.objects.vis_gid].clone())
            self.rec.clear()
            if self.contacts is not None:
                goal_scene["contact"]=self.contacts.read()
            if getattr(self.cfg, "measure_contact_impulse", False):
                with self.contacts.angular_impulse(self.layout) as impulse:
                    _, _, done, _ = self.vec.step(action)
                goal_scene["contact_angular_impulse"] = impulse
            else:
                _, _, done, _ = self.vec.step(action)
            done = done.flatten().bool()
            timeout = self.env.reset_time_outs.flatten().bool() & done
            drop = done & ~timeout
            post = record.read_state(self.env, self.layout)
            terminal = post.clone()
            if done.any():
                if self.rec.ids is None or not torch.isin(done.nonzero().flatten(), self.rec.ids).all():
                    raise RuntimeError("Missing pre-reset terminal state")
                terminal[self.rec.ids] = self.rec.rows
            before, after = label(self.raw, self.initial_q), label(terminal, self.initial_q)
            real_reward, next_hold, reached = self.reward(before, after, self.info, self.relative_goal, self.hold,
                                                         action, self.previous, action.clamp(-.9999, .9999).atanh(), drop.float())
            if self.servo_enabled:
                actual_command=terminal[:,42:63]
                self.max_command_error=max(self.max_command_error,float((actual_command-expected_command).abs().max()))
                real_reward+=self.reward.dt*self.reward.servo.rate(before,after,actual_command,context)
                goal_scene["servo"]=servo_row
            reached &= ~done
            err = geodesic_error(terminal[:, 66:70], self.goal_q)
            start_err = geodesic_error(self.raw[:, 66:70], self.goal_q)
            valid = self.clean & ~done
            directed_sum += float(((start_err - err) * valid).sum()) / self.env.step_dt
            clean_count += int(valid.sum())
            progress = self.anchor_error - err >= math.radians(self.cfg.stall_min_prog_deg)
            self.anchor_error = torch.where(progress, err, self.anchor_error)
            self.stall_count = torch.where(progress | reached, 0, self.stall_count + 1)
            drift = (self.reward.task.world_pos(terminal) - self.info[:, 21:24]).norm(dim=-1)
            stalled = ((self.stall_count >= self.cfg.stall_steps) | (drift > self.cfg.stall_max_pos_m)) & ~done & ~reached & ~self.full_episode
            if actor_updates == 0:
                stalled.zero_()
            boundary = done | stalled | reached
            if self.behavior_policy is not None:
                turn = geodesic_error(self.initial_q, terminal[:, 66:70]).masked_fill(drop, 0.)
                self.behavior_peak_turn = torch.maximum(self.behavior_peak_turn, turn)
                active = torch.stack((self.behavior_envs, ~self.behavior_envs & ~self.clean))
                events = torch.stack((boundary, boundary & (self.behavior_peak_turn >= math.radians(20.)),
                                      boundary & (self.behavior_peak_turn >= math.radians(45.)), reached, drop))
                self.behavior_outcomes += (active[:, None] & events[None]).sum(-1)
            continuing = torch.zeros_like(reached)
            if self.continuation_fraction:
                room = self.env.max_episode_length - self.env.episode_length_buf
                eligible = reached & (room >= self.cfg.continuation_window)
                continuing = eligible & (torch.rand(len(room), device=self.device, generator=self.continuation_generator)
                                         < self.continuation_fraction)
                displacement = geodesic_error(self.physical_origin, terminal[:, 66:70])
                self.physical_turned_45 |= (displacement >= math.radians(45.)) & ~drop
                finished = boundary & ~continuing
                self.totals["continued_grasps"] += int(continuing.sum())
                self.totals["continuation_hits"] += int((reached & self.continuation_active).sum())
                self.totals["physical_grasps_ended"] += int(finished.sum())
                self.totals["physical_grasps_turned_45deg"] += int((finished & self.physical_turned_45).sum())
            if self.gait is not None:
                turn = geodesic_error(self.initial_q, terminal[:, 66:70]) >= math.radians(20)
                self.gait.turn_seen |= turn & ~drop
                for name, group in (("gait", self.gait.active), ("noise", ~self.clean & ~self.gait.active)):
                    ended = boundary & group
                    self.totals[name + "_episodes"] += int(ended.sum())
                    self.totals[name + "_episodes_with_20deg_turn"] += int((ended & self.gait.turn_seen).sum())
                    self.totals[name + "_hits"] += int((reached & group).sum())
                    self.totals[name + "_drops"] += int((drop & group).sum())
            extra = dict(other_goal_image=self.other_goal_image, other_goal_q=self.other_goal_q) if self.paired_goals else {}
            if getattr(self.cfg,"actor_command_reference",False):
                extra.update(reward_reference=self.relative_goal,other_reward_reference=self.other_goal_q)
            if self.public_reset_latent is not None:
                extra["public_reset_latent"] = self.public_reset_latent
            if getattr(self.cfg,"independent_starts",0):
                extra["collected_memory"]=pre_observation_memory
            self.replay.add(**extra, **goal_scene, image=image, prop=prop, age=self.age, state=before, target=after, raw=self.raw,
                            raw_terminal=terminal, action=action, goal_image=self.goal_image, goal_q=self.relative_goal,
                            info=self.info, hold=self.hold, reward=real_reward, done=boundary, drop=drop, reached=reached)
            # An in-place goal switch closes replay at the same boundary without resetting the hand.
            manual = (stalled | (reached & ~continuing)).nonzero().flatten()
            if len(manual):
                self.env._reset_idx(manual)
                self.env.scene.write_data_to_sim()
                self.env.sim.forward()
                self.env.sim.sense()
                self.env.scene["d405_rgb"].reset()
                post = record.read_state(self.env, self.layout)
            self.totals["stalls"] += int(stalled.sum())
            self.totals["drops"] += int(drop.sum())
            self.totals["timeouts"] += int(timeout.sum())
            self.totals["hits"] += int(reached.sum())
            self.age += 1
            self.raw, self.hold, self.previous = post, next_hold, action
            if boundary.any():
                ids = boundary.nonzero().flatten()
                if self.continuation_fraction:
                    reset = ids[~continuing[ids]]
                    continued = ids[continuing[ids]]
                    if len(reset):
                        self.new_episode(reset)
                    if len(continued):
                        self.new_episode(continued, continuing=True)
                else:
                    self.new_episode(ids)
                goal_features[ids] = self.policy.encode_goal(unpack_image(self.goal_image[ids]))
                if self.behavior_policy is not None:
                    behavior_goals[ids]=self.behavior_policy.encode_goal(unpack_image(self.goal_image[ids]))
        if self.behavior_policy is not None:
            names = ("episodes", "episodes_with_20deg_turn", "episodes_with_45deg_turn", "hits", "drops")
            for name, counts in zip(("behavior", "online_exploration"), self.behavior_outcomes.tolist(), strict=True):
                self.totals.update({f"{name}_{key}": value for key, value in zip(names, counts, strict=True)})
        if gait_steps is not None:
            self.totals["gait_action_steps"] += int(gait_steps)
        return directed_sum, clean_count


def model_bundle(policy, world, goal_head, critic, target, args, update, command_head=None, reference_head=None,
                 latent_turn_head=None):
    return dict(vision_source=str(args.pretrained_vision.resolve()) if args.pretrained_vision else None,
                contact_conditioned=world.contact_conditioned,
                goal_head=goal_head.state_dict() if goal_head is not None else None,
                encoder=policy.encoder.state_dict(),world=world.state_dict(),actor=policy.actor.state_dict(),
                critic=critic.state_dict(),target_critic=target.state_dict(),update=update,
                command_head=command_head.state_dict() if command_head is not None else None,
                reference_head=reference_head.state_dict() if reference_head is not None else None,
                latent_turn_head=latent_turn_head.state_dict() if latent_turn_head is not None else None,
                direct_latent_actor=getattr(args,"direct_latent_actor",False),
                direct_goal_interaction=getattr(policy.actor,"goal_interaction",None) is not None,
                projected_visual_width=getattr(goal_head,"width",getattr(getattr(policy.actor,"comparator",None),"width",None)),
                relative_motor_mix=getattr(policy.actor,"mix",None))


def run(args):
    device = getattr(args, "device", "cuda:0")
    online_impulse_weight = getattr(args, "online_contact_impulse_weight", 0.)
    on_gpu = device == "cuda:0"
    if on_gpu:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one physical GPU")
        torch.cuda.set_device(0)
    replay_device = args.replay_device or ("cuda" if on_gpu else "cpu")
    if not on_gpu and replay_device != "cpu":
        raise ValueError("CPU training requires host replay storage")
    wp.set_device(device)
    torch.manual_seed(args.seed)
    cfg = build_arg_parser().parse_args([])
    apply_environment_profile(cfg, args)
    critic_replay_steps = getattr(args, "critic_replay_steps", None) or args.k
    critic_goal_horizon = getattr(args, "critic_achieved_goal_horizon", None) or args.achieved_goal_horizon
    separate_critic_window = critic_replay_steps != args.k or critic_goal_horizon != args.achieved_goal_horizon
    model_drop_fraction = getattr(args, "model_drop_fraction", 0.)
    model_turn_fraction = getattr(args, "model_turn_fraction", 0.)
    reward_fields = (*TASK_FIELDS, "term_drop_penalty")
    if args.servo_reward_scale:
        reward_fields+=("effort_weight","effort_budget","effort_peak_weight","effort_peak_budget")
    if args.reward_from:
        params = json.loads(args.reward_from.read_text())
        for field in reward_fields:
            setattr(cfg, field, params[field])
    if args.actor_lr is not None:
        cfg.actor_lr = args.actor_lr
    if args.critic_boot_grad_ratio is not None:
        cfg.critic_boot_grad_ratio = args.critic_boot_grad_ratio
    cfg.envs, cfg.seed, cfg.img_height, cfg.img_width = args.envs, args.seed, 96, 128
    cfg.episode_seconds = 6.
    cfg.rotate_clean = args.pretrained_vision is not None
    cfg.paired_goals, cfg.explore_rho = args.paired_goals, args.explore_rho
    cfg.hindsight_rate = args.hindsight_rate
    cfg.local_goal_rate = args.local_goal_rate
    cfg.actor_hindsight_rate = args.actor_hindsight_rate
    cfg.actor_local_goal_rate = args.actor_local_goal_rate
    cfg.actor_command_reference = args.actor_command_reference
    cfg.full_episode_fraction = args.full_episode_fraction
    cfg.continue_grasp_fraction = args.continue_grasp_fraction
    cfg.continuation_window = max(args.k, args.horizon)
    cfg.gait_explore_fraction = args.gait_explore_fraction
    cfg.gait_explore_amplitude = args.gait_explore_amplitude
    cfg.gait_explore_headroom = args.gait_explore_headroom
    cfg.gait_explore_window = args.gait_explore_window
    cfg.servo_reward_scale=args.servo_reward_scale
    cfg.contact_conditioned=args.contact_conditioned
    cfg.measure_contact_impulse = online_impulse_weight > 0.
    cfg.independent_starts=args.independent_starts
    cfg.public_reward_anchors=args.public_reward_anchors
    cfg.wide_goal_fraction,cfg.wide_goal_max_deg=args.wide_goal_fraction,args.wide_goal_max_deg
    cfg.near_goal_fraction=args.near_goal_fraction
    cfg.near_goal_axis=(args.near_axis,args.near_axis_fraction) if args.near_axis_fraction else None
    cfg.near_axis_angle_scales=getattr(args, "near_axis_angle_scales", None)
    if args.goal_curriculum_updates and args.goal_curriculum_near[1]<=math.degrees(cfg.goal_tol_rad):
        raise ValueError("The easiest training goal must start outside the success tolerance")
    if args.actor_local_goal_rate and math.degrees(cfg.goal_tol_rad)>=17.:
        raise ValueError("Local actor goals must start outside the success tolerance")
    cfg.near_goal_distribution=training_near_goals(
        0,args.goal_curriculum_updates,args.goal_curriculum_near,args.near_goal_fraction)
    if args.exploration is not None:
        cfg.noise = cfg.warmup_noise = args.exploration
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with ExitStack() as resources:
        if on_gpu:
            resources.enter_context(torch.cuda.stream(wp.stream_to_torch(wp.get_stream(device))))
        saved = torch.load(args.init_model, map_location="cpu", weights_only=True) if args.init_model else None
        latent_dim = args.latent_dim or 256
        if saved is not None:
            saved_dim = saved["encoder"]["memory.weight_hh"].size(1)
            if args.latent_dim is not None and args.latent_dim != saved_dim:
                raise ValueError("The requested latent width differs from the warm-start checkpoint")
            latent_dim = saved_dim
        if args.pretrained_vision is not None:
            from transfer_policy import initialize
            policy = initialize(args.pretrained_vision, latent_dim=latent_dim, temporal_gru=args.temporal_gru,
                                eager_vision=args.eager_vision).to(device)
        else:
            policy = ImageGoalPolicy().to(device)
        if saved is None:
            world = LatentWorld(args.contact_conditioned, latent_dim=latent_dim,
                                transition_hidden=args.transition_hidden or (384,),
                                decoder_hidden=args.decoder_hidden or (256,),
                                unbounded_residual=args.unbounded_residual).to(device)
        else:
            world = LatentWorld.from_weights(saved["world"], contact_conditioned=args.contact_conditioned).to(device)
        command_head=torch.nn.Linear(latent_dim,42).to(device) if args.command_memory_weight else None
        reference_head = None
        if args.fork_reference_weight:
            with torch.random.fork_rng(devices=[]):
                reference_head = torch.nn.Linear(latent_dim, policy.encoder.memory.input_size - 63).to(device)
        goal_head = (policy.actor.comparator if args.pretrained_vision else RelativeGoalHead().to(device)) if args.paired_goals else None
        saved_critic_hidden = hidden_widths(saved["critic"]) if saved is not None else (192,)
        critic_hidden = tuple(args.critic_hidden) if args.critic_hidden else saved_critic_hidden
        critic = critic_network(policy.encoder.memory.input_size - 63, latent_dim=latent_dim, hidden=critic_hidden).to(device)
        target = copy.deepcopy(critic).requires_grad_(False)
        if saved is not None:
            expected = str(args.pretrained_vision.resolve()) if args.pretrained_vision else None
            if saved.get("vision_source") != expected:
                raise ValueError("Warm start and requested visual backbone differ")
            policy.encoder.load_state_dict(saved["encoder"])
            if saved.get("direct_latent_actor") and not args.direct_latent_actor:
                raise ValueError("Resume a direct motor with --direct-latent-actor")
            if args.direct_latent_actor:
                from transfer_policy import configure_direct_actor
                goal_head = configure_direct_actor(policy,saved,args.actor_goal_interaction)
            elif saved.get("relative_motor_mix") is not None or saved.get("projected_visual_width") is not None:
                from relative_motor import restore_motor
                restore_motor(policy,saved)
                policy=policy.to(device)
                goal_head=policy.actor.comparator if args.paired_goals else None
            else:
                policy.actor.load_state_dict(saved["actor"])
            if goal_head is not None and not args.direct_latent_actor:
                goal_head.load_state_dict(saved["goal_head"])
            if command_head is not None and saved.get("command_head") is not None:
                command_head.load_state_dict(saved["command_head"])
            if reference_head is not None and saved.get("reference_head") is not None:
                reference_head.load_state_dict(saved["reference_head"])
            # A new reward changes value units. Fit the critic on newly scored real transitions.
            old_settings=args.init_model.parent / "settings.json"
            old_reward=json.loads(old_settings.read_text()).get("task_reward") if old_settings.is_file() else None
            same_reward=old_reward == {key:getattr(cfg,key) for key in reward_fields}
            same_motor = not args.direct_latent_actor or saved.get("direct_latent_actor")
            if (critic_hidden == saved_critic_hidden and same_motor
                    and (same_reward or (old_reward is None and args.reward_from is None))):
                critic.load_state_dict(saved["critic"])
                target.load_state_dict(saved["target_critic"])
        elif args.direct_latent_actor:
            from transfer_policy import configure_direct_actor
            goal_head = configure_direct_actor(policy,add_goal_interaction=args.actor_goal_interaction)
        if args.full_memory_readout and getattr(goal_head,"projection",None) is None:
            from relative_motor import ProjectedGoalReadout
            head=ProjectedGoalReadout(goal_head,192,latent_dim).to(device)
            with torch.no_grad():
                if args.temporal_gru:
                    torch.nn.init.orthogonal_(head.projection.weight)
                else:
                    head.projection.weight.zero_()
                    head.projection.weight[:,:192].copy_(torch.eye(192,device=head.projection.weight.device))
                head.projection.bias.zero_()
            goal_head = head
            if not args.direct_latent_actor:
                policy.actor.comparator = head
        if hasattr(world, "actuation"):
            command_head = world.actuation.head
        if args.actuator_calibration:
            calibration = json.loads(args.actuator_calibration.read_text())
            world.configure_actuation(command_head, calibration, args.actuator_mix, args.actuator_command_projection)
        if args.fork_contact_impulse_weight or online_impulse_weight:
            world.enable_contact_impulse()
        if args.fork_contact_geometry_weight:
            world.enable_contact_geometry()
        if args.pretrained_vision is None:
            model_params = [*policy.encoder.parameters(), *world.parameters()]
            if goal_head is not None:
                model_params.extend(goal_head.parameters())
            wm_opt = torch.optim.AdamW(model_params,lr=cfg.lr)
        else:
            groups=[
                {"params": [*policy.encoder.visual.parameters(), *policy.encoder.goal_adapter.parameters()], "lr": args.vision_lr},
                {"params": policy.encoder.memory.parameters(), "lr":cfg.lr if args.memory_lr is None else args.memory_lr},
                {"params": world.parameters(), "lr":cfg.lr}]
            if args.readout_lr:
                goal_head.requires_grad_(True)
                if args.full_memory_readout:
                    groups.append({"params":goal_head.projection.parameters(),"lr":args.projection_lr})
                    groups.append({"params":goal_head.readout.parameters(),"lr":args.readout_lr})
                else:
                    groups.append({"params":list(goal_head.parameters()),"lr":args.readout_lr})
            wm_opt=torch.optim.AdamW(groups)
        if command_head is not None and not hasattr(world, "actuation"):
            wm_opt.add_param_group({"params":list(command_head.parameters()),"lr":cfg.lr})
        if reference_head is not None:
            wm_opt.add_param_group({"params":reference_head.parameters(),"lr":cfg.lr})
        latent_turn_head = None
        if args.latent_turn_weight:
            with torch.random.fork_rng(devices=[]):
                latent_turn_head = LatentTurnHead(latent_dim).to(device)
            if saved is not None and saved.get("latent_turn_head") is not None:
                latent_turn_head.load_state_dict(saved["latent_turn_head"])
            wm_opt.add_param_group({"params": latent_turn_head.parameters(), "lr": cfg.lr})
        optical_params={id(p) for p in goal_head.parameters()} if args.pretrained_vision and goal_head is not None else set()
        actor_opt = torch.optim.AdamW([p for p in policy.actor.parameters() if p.requires_grad and id(p) not in optical_params],
                                      lr=cfg.actor_lr)
        value_opt = torch.optim.AdamW(critic.parameters(), lr=cfg.critic_lr)
        reference = None
        if args.sensor_anchor_weight:
            reference = copy.deepcopy(policy).eval().requires_grad_(False)
        reference_actor = None
        if args.reference_action_weight:
            reference_actor = reference.actor if reference is not None else copy.deepcopy(policy.actor).eval().requires_grad_(False)
        forks = (ForkReplay(args.forks,args.more_forks,args.fork_age_balance,args.focus_forks,args.focus_fork_fraction)
                 if args.forks is not None else None)
        if any((args.fork_observation_weight, args.fork_pose_weight, args.fork_reference_weight,
                args.fork_observed_turn_weight, args.fork_paired_window_motion_weight,
                args.fork_local_window_weight)) and not any(
                    {"observed_valid", "next_image", "next_prop"} <= shard.keys() for shard in forks.shards):
            raise ValueError("Branch observation loss requested without measured continuation frames")
        if args.fork_observed_goal_gap_weight and not any(
                {"physical_goal", "observed_valid", "next_image", "next_prop"} <= shard.keys()
                for shard in forks.shards):
            raise ValueError("Observed goal-gap supervision requires paired continuation frames and physical goals")
        if args.fork_contact_weight and not any("next_contact" in shard for shard in forks.shards):
            raise ValueError("Branch contact loss requested without measured contact labels")
        if args.fork_contact_geometry_weight and not any(
                {"start_contact_geometry", "next_contact_geometry", "next_image", "next_prop", "observed_valid"}
                <= shard.keys() for shard in forks.shards):
            raise ValueError("Contact geometry supervision needs measured branch geometry and public observations")
        if args.fork_contact_impulse_weight and not any("contact_angular_impulse" in shard for shard in forks.shards):
            raise ValueError("Contact impulse supervision needs forks with integrated physical impulse targets")
        if args.fork_command_weight and not any({"start_command", "next_command"} <= shard.keys()
                                                for shard in forks.shards):
            raise ValueError("Branch command loss requested without measured servo targets")
        response = None
        if args.local_response:
            from fit_local_rotation import ResponseSupervision
            response = ResponseSupervision(args.local_response,device)
        cfg.response_explorer=response if args.guided_fraction else None
        cfg.guided_fraction=args.guided_fraction
        cfg.behavior_policy=(torch.jit.load(str(args.explore_policy),map_location=device).eval()
                             if args.explore_policy else None)
        if args.direct_latent_actor and cfg.behavior_policy is not None:
            expected = policy.state_dict()
            behavior_weights = cfg.behavior_policy.state_dict()
            children = set(dict(cfg.behavior_policy.named_children()))
            if (children != {"encoder", "actor"} or behavior_weights.keys() != expected.keys() or
                    any(not torch.equal(behavior_weights[key], value) for key, value in expected.items())):
                raise ValueError("Direct latent exploration must use an exact export of its own initial Encoder and Actor")
        cfg.behavior_fraction=args.behavior_fraction
        cfg.behavior_noise_scale = args.behavior_noise_scale
        replay = SequenceReplay(args.replay_ticks or max(256, max(args.k, critic_replay_steps) + 8),
                                storage_device=replay_device,
                                deduplicate_goals=args.replay_dedup_goals)
        env = Interaction(cfg, out, resources, policy, replay, device=device)
        recorded_turns = (RecordedTurnReplay(args.recorded_turn_replay, args.k, env.device)
                          if args.recorded_turn_replay is not None else None)
        orientation_replay = None
        if args.orientation_replay is not None:
            from orientation_replay import OrientationReplay, orientation_loss
            orientation_replay = OrientationReplay(args.orientation_replay)
            orientation_random = torch.Generator().manual_seed(cfg.seed + 11263)
        model_loss_options = dict(
            motion_weight=args.motion_weight, displacement_weight=args.displacement_weight,
            kinematic_weight=args.kinematic_weight, dt=env.reward.dt, latent_mse_weight=args.latent_mse_weight,
            observed_rotation_weight=args.observed_rotation_weight, visual_alignment_weight=args.visual_alignment_weight,
            angular_increment_weight=args.angular_increment_weight,
            online_contact_impulse_weight=online_impulse_weight,
            latent_turn_head=latent_turn_head, latent_turn_weight=args.latent_turn_weight,
            quiet_rotation_weight=args.quiet_rotation_weight,
            model_goal_distance_weight=args.model_goal_distance_weight, goal_tolerance=cfg.goal_tol_rad,
        )
        if hasattr(world, "rotation_dt"):
            args.integrated_rotation = True
            if not math.isclose(float(world.rotation_dt), env.env.step_dt, rel_tol=1e-5):
                raise ValueError("Checkpoint and environment control periods differ")
        elif args.integrated_rotation:
            world.integrate_rotation(env.env.step_dt)
            # Initialize the newly supervised GRU channels near rest and identity.
            with torch.no_grad():
                cell = policy.encoder.memory
                for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(cell, name)[-9:].mul_(.05)
        settings = dict(vars(args), out=str(out), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        device=torch.cuda.get_device_name() if on_gpu else "cpu",
                        compute_backend=device, replay_device=replay_device, dt=env.env.step_dt,
                        task_reward={k: getattr(cfg, k) for k in reward_fields}, effective_actor_lr=cfg.actor_lr,
                        stall_steps=cfg.stall_steps, stall_min_prog_deg=cfg.stall_min_prog_deg,
                        stall_max_pos_m=cfg.stall_max_pos_m, pre_tanh=cfg.w_pre_tanh, boot_grad_ratio=cfg.critic_boot_grad_ratio,
                        state_dim=latent_dim, effective_replay_ticks=replay.capacity,
                        effective_critic_replay_steps=critic_replay_steps,
                        effective_critic_achieved_goal_horizon=critic_goal_horizon,
                        effective_transition_hidden=hidden_widths(world.state_dict(), "transition."),
                        effective_decoder_hidden=hidden_widths(world.state_dict(), "decoder."),
                        effective_critic_hidden=critic_hidden, effective_unbounded_residual=hasattr(world, "linear_residual"))
        if args.public_reward_anchors:
            # Fixed robot calibration is sufficient to rescore sensor-only imagination offline.
            settings["reward_geometry"]={k:getattr(env.reward.task,k).detach().cpu().tolist()
                                         for k in ("q_default","base_p","base_q")}
            settings.update(gamma=cfg.gamma,time_cost=env.reward.time_cost)
        if args.direct_latent_actor:
            settings["motor_initialization"] = ("resume_direct" if saved is not None and
                                                saved.get("direct_latent_actor") else "random_orthogonal")
            settings["motor_input_dim"] = policy.actor.layers[0].in_features
            settings["actor_goal_interaction"] = policy.actor.goal_interaction is not None
        if hasattr(world, "actuation"):
            settings["effective_actuator_mix"] = float(world.actuation.mix)
            settings["effective_actuator_command_projection"] = float(world.actuation.projection)
        (out / "settings.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
        warmup = args.replay_warmup_steps if args.replay_warmup_steps is not None else args.k + 8
        restore_reference=world.preserve_reference(policy.encoder.memory)
        env.collect(warmup, 0)
        if not args.init_model:
            world.calibrate(replay.data["state"][:warmup].flatten(0, 1).to(env.device))
        if on_gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        total_collect, total_dir, total_clean = 0., 0., 0
        rows = []
        collect_warmup_updates = args.wm_only if args.collect_warmup_updates is None else args.collect_warmup_updates
        with (out / "metrics.jsonl").open("w") as log:
            for update in range(1, args.updates + 1):
                tick = time.perf_counter()
                if args.goal_curriculum_updates:
                    cfg.near_goal_distribution=training_near_goals(
                        update,args.goal_curriculum_updates,args.goal_curriculum_near,args.near_goal_fraction)
                direction, clean = env.collect(args.collect, max(0, update - collect_warmup_updates - 1))
                if on_gpu:
                    torch.cuda.synchronize()
                elapsed_collect = time.perf_counter() - tick
                total_collect += elapsed_collect
                total_dir += direction
                total_clean += clean
                goal_loss = fork_contrast = torch.zeros((), device=device)
                fork_diagnostics = {}
                achieved_fraction = command_loss = torch.zeros((), device=device)
                anchor_loss = torch.zeros((),device=env.device)
                drop_batch_fractions = []
                turn_batch_counts = []
                model_age_metrics = []
                for model_step in range(args.model_steps):
                    age_diagnostics = {}
                    batch = replay.sample(args.batch, args.k, command_targets=command_head is not None,
                                          success_fraction=args.model_success_fraction,
                                          achieved_goal_horizon=args.achieved_goal_horizon,
                                          drop_fraction=model_drop_fraction, turn_fraction=model_turn_fraction,
                                          late_fraction=args.model_late_window_fraction, late_age=args.model_late_window_age,
                                          age_diagnostics=age_diagnostics)
                    model_age_metrics.append(age_diagnostics)
                    valid = masks(batch["done"][:, :-1])
                    drop_batch_fractions.append((batch["drop"][:, :-1] & valid).any(dim=1).float().mean())
                    if model_turn_fraction:
                        turn_batch_counts.append(torch.bincount(batch["model_rotation_bucket"] + 1, minlength=7))
                    if args.hindsight_rate or args.local_goal_rate:
                        achieved_fraction = env.relabel_achieved(batch)
                    loss, recon, pred, align, observed, predicted = model_objective(
                        policy.encoder, world, batch, return_live=True, return_predictions=True,
                        diagnostics=fork_diagnostics, **model_loss_options)
                    if recorded_turns is not None:
                        archived = recorded_turns.sample(max(1, args.batch // 3))
                        archive_loss, _, _, _, _ = model_objective(
                            policy.encoder, world, archived, **model_loss_options)
                        loss = loss + args.recorded_turn_weight * archive_loss
                        fork_diagnostics["recorded_turn_model_loss"] = archive_loss.detach()
                    if command_head is not None:
                        command_loss=command_memory_loss(command_head,world,observed,predicted,batch)
                        loss=loss+args.command_memory_weight*command_loss
                    if args.reset_anchor_weight:
                        reset = replay.sample_resets(args.batch)
                        if reset is not None:
                            anchor_loss = reset_anchor_loss(policy.encoder,world,reset)
                            loss = loss + args.reset_anchor_weight*anchor_loss
                    if reference is not None and model_step == args.model_steps-1:
                        loss=loss+args.sensor_anchor_weight*sensor_action_consistency(reference,policy.encoder,observed,batch)
                    if goal_head is not None:
                        goal_loss, goal = paired_supervision(policy.encoder, goal_head, batch, observed,
                            predicted if args.pretrained_vision else None,args.angular_goal_weight,args.paired_critic,
                            args.goal_embedding_weight,args.goal_pair_rotation_weight)
                        loss = loss + goal_loss
                    else:
                        with torch.no_grad():
                            goal = policy.encode_goal(unpack_image(batch["goal_image"]))
                    if orientation_replay is not None:
                        images = orientation_replay.sample(min(args.batch, 16), env.device, orientation_random)
                        optical_loss = orientation_loss(policy.encoder, goal_head, *images)
                        loss = loss + args.orientation_weight * optical_loss
                        fork_diagnostics["controlled_orientation_loss"] = optical_loss.detach()
                    if forks is not None:
                        branch_loss, fork_contrast = fork_objective(policy.encoder,world,forks.sample(args.fork_batch,env.device),
                                                                   args.fork_delta_weight, env.reward, args.fork_reward_weight,
                                                                   args.fork_local_fraction,response,
                                                                   task_return_weight=args.fork_task_return_weight,
                                                                   task_return_opposite_goals=args.fork_task_return_opposite_goals,
                                                                   diagnostics=fork_diagnostics,
                                                                   gamma=cfg.gamma,
                                                                   observation_weight=args.fork_observation_weight,
                                                                   train_suffix=args.fork_train_suffix,
                                                                   goal_embedding_weight=args.fork_goal_embedding_weight,
                                                                   pose_weight=args.fork_pose_weight,reference_head=reference_head,
                                                                   reference_weight=args.fork_reference_weight,
                                                                   goal_gap_weight=args.fork_goal_gap_weight,
                                                                   contact_weight=args.fork_contact_weight,
                                                                   observed_turn_weight=args.fork_observed_turn_weight,
                                                                   command_head=command_head,
                                                                   command_weight=args.fork_command_weight,
                                                                   goal_gap_minimum_deg=args.fork_goal_gap_minimum_deg,
                                                                   goal_gap_steps=args.fork_goal_gap_steps,
                                                                   contact_impulse_weight=args.fork_contact_impulse_weight,
                                                                   observed_goal_gap_weight=args.fork_observed_goal_gap_weight,
                                                                   rotation_axis_response_weights=args.fork_rotation_axis_weights,
                                                                   axis_response_derivative=args.fork_rotation_axis_derivative,
                                                                   paired_window_motion_weight=args.fork_paired_window_motion_weight,
                                                                   optical_motion_head=goal_head,
                                                                   optical_motion_weight=args.fork_optical_motion_weight,
                                                                   local_window_weight=args.fork_local_window_weight,
                                                                   contact_geometry_weight=args.fork_contact_geometry_weight)
                        loss = loss + branch_loss
                    optimize(loss, wm_opt)
                    if restore_reference is not None:
                        restore_reference()
                value_limit=env.reward.task.max_step_reward()/(1-cfg.gamma) if args.critic_lambda else None
                critic_losses = []
                critic_goal_fractions = []
                critic_window = min(critic_replay_steps, replay.total - 1)
                for value_step in range(args.critic_steps):
                    value_batch = batch
                    critic_states, value_goal = observed.detach(), goal
                    critic_goal_fraction = achieved_fraction
                    if separate_critic_window or model_drop_fraction or model_turn_fraction or value_step or args.critic_batch is not None:
                        with torch.no_grad():
                            value_batch = replay.sample(args.critic_batch or args.batch, critic_window,
                                                        success_fraction=args.model_success_fraction,
                                                        achieved_goal_horizon=critic_goal_horizon)
                            if args.hindsight_rate or args.local_goal_rate:
                                critic_goal_fraction = env.relabel_achieved(value_batch)
                            critic_states = sequence_states(
                                policy.encoder, value_batch, image_batch_size=64 if separate_critic_window else None)
                            images = value_batch["goal_image"]
                            if args.paired_critic:
                                images = torch.cat((images, value_batch["other_goal_image"]))
                            value_goal = policy.encode_goal(unpack_image(images))
                    if args.paired_critic:
                        critic_states = critic_states.repeat(2,1,1)
                        value_batch = paired_value_labels(value_batch,env.reward)
                    critic_losses.append(fit_critic(critic, target, value_opt, critic_states, value_goal, value_batch,
                                                    cfg.gamma, args.critic_lambda, value_limit))
                    if separate_critic_window:
                        critic_goal_fractions.append(critic_goal_fraction)
                critic_loss = torch.stack(critic_losses).mean()
                gn = clipped = actor_achieved_fraction = actor_local_fraction = torch.zeros((), device=device)
                local_reference=None
                actor_history_diagnostics = {}
                if update > args.wm_only:
                    axis_diagnostics = None
                    if args.actor_axis_audit_every and update % args.actor_axis_audit_every == 0:
                        axis_diagnostics = actor_history_diagnostics

                    def relabel_actor_goal(public_batch,candidates,references):
                        nonlocal actor_achieved_fraction,actor_local_fraction,local_reference
                        actor_achieved_fraction,local=env.relabel_actor_goals(
                            public_batch,candidates,args.actor_hindsight_rate,references,args.actor_local_goal_rate,
                            axis_diagnostics=axis_diagnostics)
                        if args.actor_local_goal_rate:
                            local_reference=torch.cat((torch.zeros_like(local),local))
                            actor_local_fraction=local.float().mean()
                    use_relabel=args.actor_hindsight_rate or args.actor_local_goal_rate
                    actor_batch=(replay.sample_actor_starts(args.independent_starts,args.reset_start_fraction,
                                                            public_only=args.public_reward_anchors,
                                                            relabel_goal=relabel_actor_goal if use_relabel else None,
                                                            reward_reference=args.actor_command_reference,
                                                            success_fraction=args.actor_success_fraction,
                                                            success_horizon=args.horizon,
                                                            achieved_start_fraction=args.actor_achieved_start_fraction,
                                                            achieved_goal_horizon=args.achieved_goal_horizon,
                                                            history_encoder=policy.encoder,
                                                            history_steps=args.actor_refresh_history,
                                                            history_diagnostics=actor_history_diagnostics,
                                                            late_start_fraction=args.actor_late_start_fraction,
                                                            late_start_age=args.actor_late_start_age)
                                 if args.independent_starts else batch)
                    target_reference=None
                    if args.actor_command_reference:
                        actor_batch,target_reference=actor_batch
                    if args.public_reward_anchors and update == args.wm_only+1:
                        (out/"actor_input_fields.json").write_text(json.dumps(sorted(actor_batch),indent=2)+"\n")
                    if (args.hindsight_rate or args.local_goal_rate) and not args.public_reward_anchors:
                        actor_achieved_fraction=(env.relabel_achieved(actor_batch) if args.independent_starts
                                                 else achieved_fraction)
                    gn, clipped = actor_update(policy, world, target, actor_opt, actor_batch, env.reward, args.horizon,
                                               cfg.gamma, cfg.critic_boot_grad_ratio, args.anchor_rotation,
                                               args.anchor_position,args.actor_starts,reference_actor,args.reference_action_weight,
                                               args.visual_reward_goal,args.early_reward_steps,args.public_reward_anchors,
                                               reward_goal_head=goal_head if args.visual_reward_goal else None,
                                               reward_reference=target_reference,local_reward_reference=local_reference,
                                               visual_goal_at_reset=args.visual_goal_at_reset,
                                               goal_preference_weight=args.actor_goal_preference_weight,
                                               axis_diagnostics=axis_diagnostics)
                if args.checkpoint_every and update % args.checkpoint_every == 0:
                    ckpt_path = out / f"policy_{update:05d}.ts"
                    temp = ckpt_path.with_suffix(".tmp")
                    export_policy(policy).save(str(temp))
                    temp.replace(ckpt_path)
                    if args.pretrained_vision is not None:
                        model_path=out/f"models_{update:05d}.pt"
                        temp=model_path.with_suffix(".tmp")
                        torch.save(model_bundle(policy,world,goal_head,critic,target,args,update,command_head,
                                                reference_head,latent_turn_head),temp)
                        temp.replace(model_path)
                    if args.save_actor_starts:
                        # Diagnostic replay must not change the RNG sequence of subsequent online updates.
                        with torch.random.fork_rng(devices=[0] if on_gpu else []):
                            samples=replay.sample_actor_starts(args.save_actor_starts,args.reset_start_fraction,public_only=True)
                        starts_path=out/f"public_starts_{update:05d}.pt"
                        temp=starts_path.with_suffix(".tmp")
                        torch.save(dict(update=update,policy=ckpt_path.name,
                                        batch={key:value.cpu() for key,value in samples.items()}),temp)
                        temp.replace(starts_path)
                if on_gpu:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - tick
                frames = args.envs * args.collect
                row = dict(update=update, reset_anchor_loss=float(anchor_loss.detach()), command_error_rad=env.max_command_error, achieved_goal_fraction=float(achieved_fraction),
                           command_memory_loss=float(command_loss.detach()),actor_achieved_goal_fraction=float(actor_achieved_fraction), fork_contrast=float(fork_contrast), goal_aux_loss=float(goal_loss.detach()), state_recon_loss=float(recon), multi_step_pred_loss=float(pred),
                           latent_consistency=float(align), actor_grad_norm=float(gn), critic_loss=float(critic_loss),
                           bootstrap_clip_fraction=float(clipped), wdir=direction/max(clean, 1), clean_steps=clean,
                           collect_fps=frames/elapsed_collect, end_to_end_fps=frames/elapsed, **env.totals)
                row.update({key: float(value) for key, value in fork_diagnostics.items()})
                row.update({key: float(value) for key, value in actor_history_diagnostics.items()})
                row.update({key: float(torch.stack([stats[key] for stats in model_age_metrics]).mean())
                            for key in model_age_metrics[0]})
                row["model_batch_drop_fraction"] = float(torch.stack(drop_batch_fractions).mean())
                if turn_batch_counts:
                    stationary, *turns = torch.stack(turn_batch_counts).sum(0).tolist()
                    row["model_turn_window_fraction"] = sum(turns) / (stationary + sum(turns))
                    for axis, count in zip(("positive_x", "negative_x", "positive_y", "negative_y",
                                            "positive_z", "negative_z"), turns, strict=True):
                        row[f"model_turn_windows_{axis}"] = count
                if separate_critic_window:
                    row.update(critic_replay_steps=critic_window,
                               critic_achieved_goal_fraction=float(torch.stack(critic_goal_fractions).mean()))
                if args.goal_curriculum_updates:
                    fraction,minimum,maximum=cfg.near_goal_distribution
                    row.update(training_near_fraction=fraction,training_near_min_deg=minimum,training_near_max_deg=maximum)
                if args.actor_local_goal_rate:
                    row["actor_local_goal_fraction"]=float(actor_local_fraction)
                if not all(math.isfinite(float(x)) for x in row.values()):
                    raise FloatingPointError(row)
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(json.dumps(row), flush=True)
        frames = args.updates * frames
        wall = time.perf_counter() - start
        torch.save(model_bundle(policy,world,goal_head,critic,target,args,args.updates,command_head,
                                reference_head,latent_turn_head),out/"models.pt")
        scripted = export_policy(policy)
        scripted.save(str(out / "policy.ts"))
        policy.eval().cpu()
        with torch.no_grad():
            # Evaluate the serialized actor on the last measured D405 inputs and their actual goals.
            last_row = (replay.total - 1) % replay.capacity
            current = unpack_image(replay.data["image"][last_row]).cpu()
            goal_rows = torch.full((args.envs,), last_row, device=replay.data["age"].device, dtype=torch.long)
            envs = torch.arange(args.envs, device=goal_rows.device)
            goal = unpack_image(replay.goals(goal_rows, envs)["goal_image"]).cpu()
            prop = replay.data["prop"][last_row].cpu()
            h = torch.zeros(args.envs, latent_dim)
            restored = torch.jit.load(str(out / "policy.ts"), map_location="cpu")
            actions, memory = restored.step(current, prop, restored.encode_goal(goal), h)
            reference, ref_memory = policy(current, prop, goal, h)
            torch.testing.assert_close(actions, reference)
            torch.testing.assert_close(memory, ref_memory)
            if not (torch.isfinite(actions).all() and actions.abs().max() <= 1):
                raise ValueError("Invalid exported actions")
            export_check = dict(batch=len(actions), action_shape=list(actions.shape),
                                max_abs_action_difference=float((actions - reference).abs().max()),
                                rgb_std=float(current[:,:3].std()), depth_std=float(current[:,3:].std()),
                                goal_rgb_std=float(goal[:,:3].std()), goal_depth_std=float(goal[:,3:].std()))
        report = dict(export_check=export_check, settings=settings, first=rows[0], last=rows[-1], objects_seen=len(env.seen),
                      object_names=sorted(env.objects.pool[i].name for i in env.seen),
                      measured_steps=frames, warmup_steps=warmup * args.envs, totals=env.totals,
                      wdir=total_dir / max(total_clean, 1), clean_steps=total_clean, collect_fps=frames / total_collect,
                      end_to_end_fps=frames / wall,
                      min_actor_grad_norm=min(r["actor_grad_norm"] for r in rows[args.wm_only:]))
        if cfg.nominal_dynamics:
            reset_term = env.env.event_manager.get_term_cfg
            friction = reset_term("dr_split_contact_friction").params
            motor = reset_term("dr_revo_pd").params
            report["nominal_dynamics_check"] = dict(
                delay_steps=reset_term("dr_action_delay").params["lag_range"],
                encoder_bias_abs_max=float(env.robot.data.encoder_bias.abs().max()),
                pad_friction=friction["pad_range"], object_friction=friction["other_range"],
                kp_scale=motor["gain_range"], kd_scale=motor["damping_range"],
                reflected_inertia_scale=reset_term("dr_reflected_inertia").params["ranges"],
                object_mass_jitter=env.objects.mass_jitter_frac)
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_profile_args(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--init-model", type=Path, help="Warm-start model weights and the decoder's physical scaling.")
    parser.add_argument("--reward-from", type=Path, help="Load the shared SO(3) task weights from a training args.json.")
    parser.add_argument("--actor-lr", type=float)
    parser.add_argument("--critic-boot-grad-ratio", type=float,
                        help="Override the legacy clamp on the critic's terminal gradient.")
    parser.add_argument("--reference-action-weight",type=float,default=0.,
                        help="Per-step action deviation cost relative to the frozen starting visual policy during BPTT.")
    parser.add_argument("--sensor-anchor-weight",type=float,default=0.,
                        help="Stage 2 functional consistency of the encoder under the frozen warm-start actor.")
    parser.add_argument("--contact-conditioned",action="store_true",
                        help="Learn contact-dependent finger response from latent state and simulator supervision.")
    parser.add_argument("--servo-reward-scale",type=float,default=0.,
                        help="Apply this fraction of the source torque/work, effort budget and peak effort rates.")
    parser.add_argument("--actor-starts", type=int, default=0,
                        help="Use up to this many distinct recurrent states from the real training windows for BPTT.")
    parser.add_argument("--independent-starts",type=int,default=0,
                        help="Use real starts from across the recent replay, with the causal GRU memory recorded at collection.")
    parser.add_argument("--actor-refresh-history", type=int, default=0,
                        help="Re-encode up to this many causal replay frames and the public reset anchor before BPTT.")
    parser.add_argument("--reset-start-fraction",type=float,default=.15)
    parser.add_argument("--actor-late-start-fraction", type=float, default=0.,
                        help="Reserve a fraction of Actor starts for older grasps when available.")
    parser.add_argument("--actor-late-start-age", type=int, default=30,
                        help="Minimum episode age for a later-grasp Actor start.")
    parser.add_argument("--anchor-rotation", action="store_true",
                        help="Anchor the training reward's initial orientation error to the measured error.")
    parser.add_argument("--visual-reward-goal",action="store_true",
                        help="Hold the target inferred from the starting camera and goal image fixed through each imagined rollout.")
    parser.add_argument("--visual-goal-at-reset",action="store_true",
                        help="Use the retained public reset observation when reading the visual goal for rewards.")
    parser.add_argument("--actor-hindsight-rate",type=float,default=0.,
                        help="Before BPTT, replace the second goal image with a goal at a stable orientation actually visited in replay.")
    parser.add_argument("--actor-axis-audit-every", type=int, default=0,
                        help="Log signed goal counts and Actor gradient contributions every N updates.")
    parser.add_argument("--actor-achieved-start-fraction", type=float, default=0.,
                        help="Prioritize Actor starts with a stable future pose available for goal image relabeling.")
    parser.add_argument("--actor-goal-preference-weight", type=float, default=0.,
                        help="Give paired imagined actions additional reward for approaching their own image goal.")
    parser.add_argument("--achieved-goal-horizon", type=int, default=49,
                        help="Maximum replay steps in which a relabeled goal must be attained and held.")
    parser.add_argument("--actor-local-goal-rate",type=float,default=0.,
                        help="Render a new local command goal from the sampled replay start for a fraction of auxiliary BPTT targets.")
    parser.add_argument("--actor-command-reference",action="store_true",
                        help="Score decoded rotations against the commanded goal used to render the image, in the episode-reset frame.")
    parser.add_argument("--model-success-fraction",type=float,default=0.,
                        help="A fraction of Stage 2 replay begins before a recorded same-episode success.")
    parser.add_argument("--model-drop-fraction", type=float, default=0.,
                        help="Reserve a fraction of world-model sequences for a measured drop within the same episode.")
    parser.add_argument("--model-turn-fraction", type=float, default=0.,
                        help="Reserve Stage 2 sequences for measured turns sustained on each occupied signed axis.")
    parser.add_argument("--model-late-window-fraction", type=float, default=0.,
                        help="Reserve later-grasp replay windows within each world-model sampling group.")
    parser.add_argument("--model-late-window-age", type=int, default=30,
                        help="Minimum episode age for a later-grasp world-model replay window.")
    parser.add_argument("--recorded-turn-replay", type=Path,
                        help="Public motion episodes previously archived by collect_policy_motion.py for Stage 2.")
    parser.add_argument("--recorded-turn-weight", type=float, default=0.,
                        help="Weight of the extra physical model loss on the recorded turn batches.")
    parser.add_argument("--orientation-replay", type=Path,
                        help="Stage 2 pose interventions rendered with the same hand and camera.")
    parser.add_argument("--orientation-weight", type=float, default=0.,
                        help="Weight on calibrated in-hand and open-palm visual rotation pairs.")
    parser.add_argument("--actor-success-fraction",type=float,default=0.,
                        help="A fraction of Stage 3 sensor starts precedes a recorded same-episode success.")
    parser.add_argument("--direct-latent-actor",action="store_true",
                        help="Feed the full GRU state and goal embedding to the motor; keep goal-pose readout in training.")
    parser.add_argument("--actor-goal-interaction",action="store_true",
                        help="Add a learnable interaction of the full state and goal embeddings to the direct actor.")
    parser.add_argument("--kinematic-weight",type=float,default=0.,
                        help="Align integrated decoded angular velocities to measured turns and the decoded orientation.")
    parser.add_argument("--anchor-position",action="store_true",
                        help="Anchor initial hand configuration and object position only when scoring imagined motion.")
    parser.add_argument("--critic-lambda",type=float,default=0.)
    parser.add_argument("--critic-hidden",type=int,nargs="+",help="Hidden widths of the latent value network.")
    parser.add_argument("--critic-steps",type=int,default=1,help="Value updates per online iteration.")
    parser.add_argument("--critic-batch",type=int,help="Sample independent replay windows of this size for each value update.")
    parser.add_argument("--critic-replay-steps", type=int,
                        help="Length of real replay sequences used for Critic targets. Defaults to the Stage 2 window.")
    parser.add_argument("--critic-achieved-goal-horizon", type=int,
                        help="Future range for stable hindsight goals used by the Critic only.")
    parser.add_argument("--paired-critic",action="store_true",help="Fit the value of both image goals on measured transitions.")
    parser.add_argument("--full-episode-fraction",type=float,default=0.,
                        help="Fraction of episodes followed to physical drop, success or timeout for value supervision.")
    parser.add_argument("--continue-grasp-fraction", type=float, default=0.,
                        help="After a training hit, keep the grasp and show a new goal along the achieved direction.")
    parser.add_argument("--gait-explore-fraction", type=float, default=0.,
                        help="Fraction of exploratory episodes with sensor-only periodic finger perturbations.")
    parser.add_argument("--gait-explore-amplitude", type=float, default=.45,
                        help="Normalized action amplitude for the finger gait.")
    parser.add_argument("--gait-explore-headroom", action="store_true",
                        help="Scale each gait perturbation by the remaining symmetric action range.")
    parser.add_argument("--gait-explore-window", type=int, nargs=2, metavar=("START", "END"),
                        help="Apply periodic perturbations only within the half-open episode age interval.")
    parser.add_argument("--wide-goal-fraction",type=float,default=0.)
    parser.add_argument("--near-goal-fraction",type=float,default=0.,
                        help="Train some real episodes on 18 to 32 degree turns, above the success tolerance.")
    parser.add_argument("--command-memory-weight",type=float,default=0.,
                        help="Stage 2 supervision for joint command and command-minus-measured-angle history.")
    parser.add_argument("--wide-goal-max-deg",type=float,default=110.)
    parser.add_argument("--forks",type=Path)
    parser.add_argument("--local-response",type=Path,help="Optional eight-tick empirical rotation supervision for Stage 2.")
    parser.add_argument("--guided-fraction",type=float,default=0.,
                        help="Fraction of exploratory episodes to perturb using image direction and measured rotation response.")
    parser.add_argument("--explore-policy",type=Path,
                        help="Optional exported image/proprio policy for collecting physical replay on some exploratory episodes.")
    parser.add_argument("--behavior-fraction",type=float,default=0.)
    parser.add_argument("--behavior-noise-scale", type=float, default=.3,
                        help="Relative exploration noise applied to episodes using the saved sensor-only policy.")
    parser.add_argument("--more-forks",type=Path,nargs="*",default=[])
    parser.add_argument("--focus-forks",type=Path,
                        help="Extra measured action branches to sample at a fixed share of Stage 2 fork batches.")
    parser.add_argument("--focus-fork-fraction",type=float,default=0.)
    parser.add_argument("--fork-batch",type=int,default=8)
    parser.add_argument("--fork-delta-weight", type=float, default=0.)
    parser.add_argument("--fork-reward-weight", type=float, default=0.,
                        help="Calibrate multi-step action ranking against observed S9 rotation returns in Stage 2.")
    parser.add_argument("--fork-task-return-weight", type=float, default=0.,
                        help="Fit the full task-return difference of measured action branches in Stage 2.")
    parser.add_argument("--fork-task-return-opposite-goals", action="store_true",
                        help="Also score each measured action branch against the reverse turn about its sensed starting pose.")
    parser.add_argument("--latent-mse-weight",type=float,default=.1,
                        help="Weight on multi-step latent MSE against the detached observed GRU states.")
    parser.add_argument("--visual-alignment-weight",type=float,default=.05,
                        help="Weight on cosine consistency of the transferred visual coordinates.")
    parser.add_argument("--angular-increment-weight",type=float,default=0.,
                        help="Stage 2 weight for RMS-normalized one-tick SO(3) and angular-velocity increments.")
    parser.add_argument("--online-contact-impulse-weight", type=float, default=0.,
                        help="Supervise latent contact impulse with substep labels from online replay in Stage 2.")
    parser.add_argument("--quiet-rotation-weight", type=float, default=0.,
                        help="Stage 2 weight for relative rotation in complete windows with all measured turns below 2 degrees.")
    parser.add_argument("--model-goal-distance-weight", type=float, default=0.,
                        help="Stage 2 weight on physical goal distance near the success tolerance.")
    parser.add_argument("--fork-observation-weight", type=float, default=0.,
                        help="Match imagined latent branches to measured camera and joint sequences in Stage 2.")
    parser.add_argument("--fork-age-balance",type=float,default=0.,
                        help="Mix natural sampling with equal occupied grasp-age bins (0-7, 8-19, 20-47, 48+ ticks).")
    parser.add_argument("--fork-train-suffix",type=int,default=0,
                        help="Burn in earlier observed GRU steps without gradients before the differentiable history suffix.")
    parser.add_argument("--fork-local-fraction", type=float, default=1.,
                        help="Action interval around the measured pair midpoint for reward-slope calibration.")
    parser.add_argument("--pretrained-vision",type=Path)
    parser.add_argument("--latent-dim",type=int,help="Recurrent and dynamics state width for the direct actor.")
    parser.add_argument("--temporal-gru",action="store_true",
                        help="Start the transferred GRU with its standard recurrent initialization.")
    parser.add_argument("--eager-vision",action="store_true",
                        help="Train the transferred visual backbone in eager mode and trace it at export.")
    parser.add_argument("--transition-hidden",type=int,nargs="+",help="Latent transition hidden widths for a fresh model.")
    parser.add_argument("--decoder-hidden",type=int,nargs="+",help="Shared decoder hidden widths for a fresh model.")
    parser.add_argument("--unbounded-residual",action="store_true",
                        help="Use a zero-initialized linear latent residual at the original scale.")
    parser.add_argument("--vision-lr",type=float,default=2e-6)
    parser.add_argument("--memory-lr",type=float,
                        help="Learning rate for the transferred GRU when continuing a calibrated sensor representation.")
    parser.add_argument("--readout-lr",type=float,default=0.)
    parser.add_argument("--full-memory-readout",action="store_true",
                        help="Learn a Stage 2 projection from the whole recurrent state to the visual goal comparator.")
    parser.add_argument("--projection-lr",type=float,default=.0002)
    parser.add_argument("--angular-goal-weight",type=float,default=0.)
    parser.add_argument("--goal-embedding-weight",type=float,default=0.,
                        help="Calibrate the shared goal embedding against measured within-object angular distance.")
    parser.add_argument("--goal-pair-rotation-weight",type=float,default=0.,
                        help="Supervise the rotation between two goal predictions on the same sensory latent.")
    parser.add_argument("--fork-goal-embedding-weight",type=float,default=0.,
                        help="Supervise the change in visual-goal similarity across paired real action branches.")
    parser.add_argument("--fork-pose-weight", type=float, default=0.,
                        help="Fit the shared rotation decoder on real and imagined action branches.")
    parser.add_argument("--fork-reference-weight", type=float, default=0.,
                        help="Train the recurrent state to remember the first public camera frame.")
    parser.add_argument("--fork-goal-gap-weight", type=float, default=0.,
                        help="Fit the difference in measured goal progress on held action pairs.")
    parser.add_argument("--fork-rotation-axis-weights", nargs=3, type=float, metavar=("X","Y","Z"),
                        help="Stage 2 loss weights on measured rotation differences between the two action arms.")
    parser.add_argument("--fork-rotation-axis-derivative", action="store_true",
                        help="Fit the local latent action derivative to the measured signed rotation secant.")
    parser.add_argument("--fork-observed-goal-gap-weight", type=float, default=0.,
                        help="Fit paired goal progress on latent states encoded from measured continuation frames.")
    parser.add_argument("--fork-paired-window-motion-weight", type=float, default=0.,
                        help="Fit three-tick rotation contrasts from both observed and imagined latent branches.")
    parser.add_argument("--fork-optical-motion-weight", type=float, default=0.,
                        help="Preserve measured turns in optical readouts of imagined latent branches.")
    parser.add_argument("--fork-local-window-weight", type=float, default=0.,
                        help="Train short latent rollouts from causal observations inside measured action branches.")
    parser.add_argument("--fork-goal-gap-minimum-deg", type=float, default=5.,
                        help="Smallest measured angular goal difference used in Stage 2.")
    parser.add_argument("--fork-goal-gap-steps", type=int,
                        help="Limit goal difference supervision to the first paired action steps.")
    parser.add_argument("--fork-contact-weight", type=float, default=0.,
                        help="Supervise the latent contact gate on measured action pairs.")
    parser.add_argument("--fork-contact-geometry-weight", type=float, default=0.,
                        help="Supervise contact geometry readouts on observed and imagined latent states.")
    parser.add_argument("--fork-contact-impulse-weight", type=float, default=0.,
                        help="Supervise latent per-finger angular impulse from integrated simulator labels in Stage 2.")
    parser.add_argument("--fork-command-weight", type=float, default=0.,
                        help="Supervise applied joint targets and their paired action response in Stage 2.")
    parser.add_argument("--actuator-calibration", type=Path,
                        help="Use fixed encoder-frame actuator limits inside the latent transition.")
    parser.add_argument("--actuator-mix", type=float, default=.5,
                        help="Blend the requested action with the effective action inferred from the latent state.")
    parser.add_argument("--actuator-command-projection", type=float, default=0.,
                        help="Carry the calibrated joint target in the latent coordinates used by the command head.")
    parser.add_argument("--fork-observed-turn-weight", type=float, default=0.,
                        help="Fit measured one-step rotations from the previous public sensory latent.")
    parser.add_argument("--motion-weight",type=float,default=0.)
    parser.add_argument("--displacement-weight",type=float,default=0.,
                        help="Supervise the accumulated physical turn from the start of each blind replay rollout.")
    parser.add_argument("--observed-rotation-weight",type=float,default=0.,
                        help="Supervise the accumulated physical turn decoded from a sequence of true observations.")
    parser.add_argument("--latent-turn-weight", type=float, default=0.,
                        help="Fit signed measured turns of up to 17 steps from both Stage 2 latent branches.")
    parser.add_argument("--paired-goals", action="store_true")
    parser.add_argument("--hindsight-rate", type=float, default=0.,
                        help="Replace a fraction of auxiliary image goals with later orientations attained in this grasp.")
    parser.add_argument("--local-goal-rate",type=float,default=0.,
                        help="Relabel some remaining auxiliary images within 32 degrees of the current measured orientation.")
    parser.add_argument("--integrated-rotation", action="store_true",
                        help="Integrate predicted palm angular velocity inside the residual latent transition.")
    parser.add_argument("--public-reward-anchors", action="store_true",
                        help="Build the frozen-model actor reward packet from the public reset and current observations.")
    parser.add_argument("--reset-anchor-weight",type=float,default=0.,
                        help="Stage 2 reconstruction weight for the joints and object position at real resets.")
    parser.add_argument("--wm-only", type=int, default=0)
    parser.add_argument("--model-steps", type=int, default=1)
    parser.add_argument("--explore-rho", type=float, default=0.)
    parser.add_argument("--exploration", type=float)
    parser.add_argument("--goal-curriculum-updates",type=int,default=0,
                        help="Number of updates over which to restore the normal training goal distribution.")
    parser.add_argument("--goal-curriculum-near",type=float,nargs=3,metavar=("FRACTION","MIN_DEG","MAX_DEG"),
                        help="Initial fraction and angular range of easier training goals.")
    parser.add_argument("--near-axis",choices=("x+","x-","y+","y-","z+","z-"),
                        help="Dominant signed hand-frame axis to emphasize in near-goal training.")
    parser.add_argument("--near-axis-fraction",type=float,default=0.,
                        help="Fraction of near training commands assigned to the selected axis.")
    parser.add_argument("--near-axis-angle-scales", type=float, nargs=6,
                        metavar=("X_POS", "X_NEG", "Y_POS", "Y_NEG", "Z_POS", "Z_NEG"),
                        help="Scale the near-goal angular span independently for each dominant signed axis.")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--save-actor-starts",type=int,default=0,
                        help="Save a sensor-only start batch beside each checkpoint for frozen-model BPTT.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--early-reward-steps", type=int, default=0,
                        help="Average full-horizon rewards with a normalized prefix. Zero uses the ordinary return.")
    parser.add_argument("--collect", type=int, default=4)
    parser.add_argument("--collect-warmup-updates", type=int,
                        help="End initial collection noise and stall handling after this many updates.")
    parser.add_argument("--replay-device", choices=("cuda","cpu"),
                        help="Store the replay ring on the simulator device by default, or in host memory.")
    parser.add_argument("--replay-ticks", type=int, help="Replay capacity in vectorized collection ticks.")
    parser.add_argument("--replay-warmup-steps", type=int,
                        help="Initial collection ticks before updates. Defaults to the model horizon plus eight.")
    parser.add_argument("--replay-dedup-goals", action="store_true", help="Store one goal image pair per replay episode.")
    parser.add_argument("--seed", type=int, default=46)
    opts = parser.parse_args()
    if opts.critic_boot_grad_ratio is not None and not 0. < opts.critic_boot_grad_ratio <= 1.:
        parser.error("The critic gradient cap ratio must be in (0, 1]")
    if opts.updates is None:
        if not opts.smoke:
            parser.error("Provide --updates or --smoke")
        opts.updates = 20
    if min(opts.updates, opts.envs, opts.batch, opts.k, opts.horizon, opts.collect) < 1:
        parser.error("Counts must be positive")
    if opts.collect_warmup_updates is not None and opts.collect_warmup_updates < 0:
        parser.error("Collection warmup updates must be nonnegative")
    if opts.critic_replay_steps is not None and opts.critic_replay_steps < 1:
        parser.error("Critic replay steps must be positive")
    if opts.critic_achieved_goal_horizon is not None and opts.critic_achieved_goal_horizon < 2:
        parser.error("Critic hindsight needs at least two steps to verify a hold")
    longest_replay_window = max(opts.k, opts.critic_replay_steps or opts.k)
    if opts.replay_ticks is not None and opts.replay_ticks < longest_replay_window + 8:
        parser.error("Replay must hold the longest training window and its eight-tick collection warmup")
    if opts.replay_warmup_steps is not None and opts.replay_warmup_steps <= longest_replay_window:
        parser.error("Initial replay collection must exceed the longest training window")
    if opts.critic_steps < 1 or (opts.critic_batch is not None and opts.critic_batch < 1):
        parser.error("Critic step and batch counts must be positive")
    if any(width < 1 for layer_sizes in (opts.transition_hidden, opts.decoder_hidden, opts.critic_hidden)
           for width in layer_sizes or ()):
        parser.error("Hidden widths must be positive")
    if opts.init_model and (opts.transition_hidden or opts.decoder_hidden or opts.unbounded_residual or opts.temporal_gru):
        parser.error("A warm start inherits its transition, decoder, and GRU initialization")
    if opts.latent_dim is not None and (opts.latent_dim < 192 or not opts.direct_latent_actor):
        parser.error("Custom latent width requires a direct actor and at least 192 recurrent coordinates")
    if opts.temporal_gru and not (opts.direct_latent_actor and opts.full_memory_readout):
        parser.error("Standard recurrent initialization requires a direct actor with a learned full-memory goal readout")
    if opts.latent_dim not in (None, 256) and not (opts.init_model or opts.full_memory_readout):
        parser.error("A fresh custom-width direct actor requires a learned full-memory goal readout")
    if opts.eager_vision and not opts.pretrained_vision:
        parser.error("The eager vision option applies to the transferred backbone")
    if not 0 <= opts.gait_explore_fraction <= 1 or not 0 < opts.gait_explore_amplitude <= 1:
        parser.error("Gait fraction must be in [0,1] and gait amplitude in (0,1]")
    if opts.gait_explore_window is not None and not 0 <= opts.gait_explore_window[0] < opts.gait_explore_window[1]:
        parser.error("The gait window requires two increasing nonnegative episode ages")
    if not 0 <= opts.continue_grasp_fraction <= 1:
        parser.error("The fraction of training successes that continue the grasp must be in [0,1]")
    if opts.continue_grasp_fraction and opts.actor_command_reference:
        parser.error("Continuing grasps require a rotation reference at each sensed task start")
    if opts.gait_explore_fraction and (opts.guided_fraction or opts.behavior_fraction):
        parser.error("Choose one exploratory action source so its collected episodes can be measured")
    if not 0 <= opts.early_reward_steps <= opts.horizon:
        parser.error("Early reward steps must be between zero and the rollout horizon")
    if opts.smoke and not 15 <= opts.updates <= 30:
        parser.error("Smoke runs use 15–30 updates")
    if not 0 <= opts.explore_rho < 1 or not 0 <= opts.wm_only < opts.updates or opts.model_steps < 1:
        parser.error("Invalid exploration, warmup or model update count")
    if not 0 <= opts.hindsight_rate <= 1 or (opts.hindsight_rate and not opts.paired_goals):
        parser.error("Hindsight relabeling needs paired goals and a rate between zero and one")
    if not 0 <= opts.local_goal_rate <= 1 or (opts.local_goal_rate and not opts.paired_goals):
        parser.error("Local goal relabeling needs paired goals and a rate between zero and one")
    if opts.readout_lr and (not opts.paired_goals or not opts.pretrained_vision):
        parser.error("Tuning the optical readout requires the pretrained paired-goal model")
    if (not math.isfinite(opts.goal_embedding_weight) or opts.goal_embedding_weight<0 or
            (opts.goal_embedding_weight and not opts.paired_goals)):
        parser.error("Goal-embedding supervision requires paired image goals and a nonnegative weight")
    if (not math.isfinite(opts.goal_pair_rotation_weight) or opts.goal_pair_rotation_weight < 0 or
            (opts.goal_pair_rotation_weight and not opts.paired_goals)):
        parser.error("The cross-goal rotation loss requires paired image goals and a finite nonnegative weight")
    if (not math.isfinite(opts.fork_goal_embedding_weight) or opts.fork_goal_embedding_weight<0 or
            (opts.fork_goal_embedding_weight and not opts.forks)):
        parser.error("Goal-embedding branch supervision requires action forks and a nonnegative weight")
    goal_gap_weights = (opts.fork_goal_gap_weight, opts.fork_observed_goal_gap_weight)
    if (any(not math.isfinite(weight) or weight < 0 for weight in goal_gap_weights) or
            (any(goal_gap_weights) and not opts.forks)):
        parser.error("Goal-gap supervision requires measured action forks and a finite nonnegative weight")
    if (not math.isfinite(opts.fork_task_return_weight) or opts.fork_task_return_weight < 0 or
            (opts.fork_task_return_weight and not opts.forks)):
        parser.error("Task-return supervision requires measured action forks and a finite nonnegative weight")
    if opts.fork_task_return_opposite_goals and not opts.fork_task_return_weight:
        parser.error("Opposite-goal return labels require Stage 2 task-return supervision")
    if (not math.isfinite(opts.fork_contact_weight) or opts.fork_contact_weight < 0 or
            (opts.fork_contact_weight and not (opts.forks and opts.contact_conditioned))):
        parser.error("Branch contact supervision requires measured forks and the latent contact gate")
    if opts.full_memory_readout and (not opts.readout_lr or not math.isfinite(opts.projection_lr) or opts.projection_lr<=0):
        parser.error("Full-memory goal supervision requires positive readout and projection learning rates")
    if opts.visual_reward_goal and (not opts.pretrained_vision or opts.anchor_rotation):
        parser.error("A visually inferred reward target requires a visual comparison head and its own reference frame")
    if opts.direct_latent_actor and (not opts.pretrained_vision or not opts.paired_goals or not opts.public_reward_anchors
                                    or opts.guided_fraction or opts.reference_action_weight
                                    or (opts.explore_policy and not opts.init_model)):
        parser.error("The direct latent experiment requires public image-goal rewards and its own collecting motor")
    if opts.actor_goal_interaction and not opts.direct_latent_actor:
        parser.error("Goal interactions belong to the direct latent actor")
    if opts.public_reward_anchors and (not opts.visual_reward_goal or not opts.independent_starts
                                      or opts.anchor_position or opts.servo_reward_scale):
        parser.error("Public reward anchors require independent starts, visual goals and sensor-only rewards")
    if not 0 <= opts.actor_hindsight_rate <= 1 or (opts.actor_hindsight_rate and not
                                                  (opts.public_reward_anchors and opts.paired_goals)):
        parser.error("Actor goal relabeling requires paired public image goals and a rate in [0,1]")
    if not 0 <= opts.actor_achieved_start_fraction <= 1 or (opts.actor_achieved_start_fraction and not opts.actor_hindsight_rate):
        parser.error("Achieved-goal start sampling requires Actor image relabeling and a fraction in [0,1]")
    if opts.actor_axis_audit_every < 0 or (opts.actor_axis_audit_every and not opts.public_reward_anchors):
        parser.error("The Actor axis audit requires sensor-only goal rewards and a nonnegative cadence")
    if (not math.isfinite(opts.actor_goal_preference_weight) or opts.actor_goal_preference_weight < 0 or
            (opts.actor_goal_preference_weight and
             (not (opts.public_reward_anchors and opts.paired_goals) or opts.actor_command_reference))):
        parser.error("Actor goal preference requires a nonnegative weight and paired image-inferred goals")
    if opts.achieved_goal_horizon < 2:
        parser.error("Goal relabeling needs at least two replay steps to verify a hold")
    if opts.actor_command_reference and not (opts.direct_latent_actor and opts.paired_goals):
        parser.error("Task-command references require the direct paired Actor")
    if opts.visual_goal_at_reset and (not opts.public_reward_anchors or opts.actor_command_reference):
        parser.error("Reset goal estimation requires image-only public rewards")
    if not 0<=opts.actor_local_goal_rate<=1 or (opts.actor_local_goal_rate and not opts.actor_command_reference):
        parser.error("Local Actor goal relabeling needs command-reference scores and a rate between zero and one")
    if (not 0 <= opts.model_success_fraction <= 1 or not 0 <= opts.actor_success_fraction <= 1 or
            (opts.actor_success_fraction and not (opts.direct_latent_actor and opts.independent_starts))):
        parser.error("Success replay fractions must be in [0,1] and Actor starts must be selected independently")
    if not (opts.model_drop_fraction >= 0 and opts.model_turn_fraction >= 0 and
            opts.model_drop_fraction + opts.model_success_fraction + opts.model_turn_fraction <= 1):
        parser.error("The combined success, drop and turn replay fractions cannot exceed one")
    if not 0 <= opts.model_late_window_fraction <= 1 or opts.model_late_window_age < 1:
        parser.error("Later world-model windows require a valid fraction and positive episode age")
    if (not math.isfinite(opts.recorded_turn_weight) or opts.recorded_turn_weight < 0 or
            bool(opts.recorded_turn_replay) != bool(opts.recorded_turn_weight) or
            (opts.recorded_turn_replay and opts.contact_conditioned)):
        parser.error("Recorded turns require a directory, positive weight and a world model without contact labels")
    if (not math.isfinite(opts.orientation_weight) or opts.orientation_weight < 0
            or bool(opts.orientation_replay) != bool(opts.orientation_weight)
            or (opts.orientation_replay and not opts.pretrained_vision)):
        parser.error("Fixed-grasp orientations require a replay directory, positive weight and transferred vision")
    if opts.save_actor_starts < 0 or (opts.save_actor_starts and not (opts.public_reward_anchors and opts.checkpoint_every)):
        parser.error("Saving public starts requires public reward anchors and periodic checkpoints")
    if not math.isfinite(opts.reset_anchor_weight) or opts.reset_anchor_weight < 0:
        parser.error("Reset supervision needs a finite nonnegative weight")
    if opts.memory_lr is not None and (not opts.pretrained_vision or not math.isfinite(opts.memory_lr) or opts.memory_lr<0):
        parser.error("The GRU learning-rate override requires transferred vision and a finite nonnegative value")
    if not math.isfinite(opts.displacement_weight) or opts.displacement_weight<0:
        parser.error("Displacement supervision requires a finite nonnegative weight")
    if not math.isfinite(opts.observed_rotation_weight) or opts.observed_rotation_weight<0:
        parser.error("Observed rotation supervision requires a finite nonnegative weight")
    if (not math.isfinite(opts.latent_turn_weight) or opts.latent_turn_weight < 0
            or (opts.latent_turn_weight and opts.k < 4)):
        parser.error("Latent turn supervision requires a nonnegative weight and at least four replay steps")
    if not math.isfinite(opts.kinematic_weight) or opts.kinematic_weight<0:
        parser.error("Kinematic supervision requires a finite nonnegative weight")
    if not math.isfinite(opts.latent_mse_weight) or opts.latent_mse_weight < 0:
        parser.error("Latent consistency requires a finite nonnegative weight")
    if any(not math.isfinite(weight) or weight < 0
           for weight in (opts.visual_alignment_weight, opts.angular_increment_weight)):
        parser.error("Visual alignment and angular increment weights must be finite and nonnegative")
    if not math.isfinite(opts.quiet_rotation_weight) or opts.quiet_rotation_weight < 0:
        parser.error("Quiet rotation supervision requires a finite nonnegative weight")
    if not math.isfinite(opts.model_goal_distance_weight) or opts.model_goal_distance_weight < 0:
        parser.error("Goal distance supervision requires a finite nonnegative weight")
    if not 0 < opts.fork_local_fraction <= 1:
        parser.error("Action interval fraction must be in (0,1]")
    fork_supervision = (opts.fork_observation_weight, opts.fork_pose_weight, opts.fork_reference_weight,
                        opts.fork_observed_turn_weight, opts.fork_paired_window_motion_weight,
                        opts.fork_local_window_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in fork_supervision) or (
            any(fork_supervision) and not opts.forks):
        parser.error("Branch observation supervision requires action forks and finite nonnegative weights")
    if (not math.isfinite(opts.fork_optical_motion_weight) or opts.fork_optical_motion_weight < 0
            or (opts.fork_optical_motion_weight and not (opts.forks and opts.pretrained_vision
                                                        and opts.full_memory_readout))):
        parser.error("Imagined optical motion supervision requires action forks and the recurrent visual readout")
    if opts.fork_rotation_axis_weights is not None and (
            not opts.forks or not any(opts.fork_rotation_axis_weights) or
            any(not math.isfinite(weight) or weight < 0 for weight in opts.fork_rotation_axis_weights)):
        parser.error("Paired rotation axis weights require action forks and at least one positive finite weight")
    if opts.fork_rotation_axis_derivative and opts.fork_rotation_axis_weights is None:
        parser.error("The local rotation derivative requires paired rotation axis weights")
    if not 0<=opts.fork_age_balance<=1 or (opts.fork_age_balance and not opts.forks):
        parser.error("Grasp-age sampling needs action forks and a mixture in [0,1]")
    if (not 0<=opts.focus_fork_fraction<1. or
            bool(opts.focus_fork_fraction)!=(opts.focus_forks is not None) or
            (opts.focus_forks is not None and opts.forks is None)):
        parser.error("Mix focused action branches with general forks using a fraction between zero and one")
    if opts.fork_train_suffix<0 or (opts.fork_train_suffix and not opts.forks):
        parser.error("A differentiable history suffix requires action forks and a nonnegative length")
    if opts.local_response and not opts.forks:
        parser.error("Local response supervision requires real contact starts")
    if not 0<=opts.guided_fraction<=1 or (opts.guided_fraction and not (opts.local_response and opts.pretrained_vision)):
        parser.error("Guided exploration needs a fitted response and a visual direction head")
    if not 0<=opts.behavior_fraction<=1 or bool(opts.behavior_fraction)!=bool(opts.explore_policy):
        parser.error("Exploration from a visual policy requires its file and a positive fraction at most one")
    if not 0 <= opts.behavior_noise_scale <= 1:
        parser.error("Saved-policy exploration noise scale must be between zero and one")
    if min(opts.reference_action_weight,opts.sensor_anchor_weight)<0 or ((opts.reference_action_weight or opts.sensor_anchor_weight) and not opts.init_model):
        parser.error("A visual policy anchor needs a warm-start checkpoint and nonnegative weights")
    if not 0 <= opts.critic_lambda <= 1 or not 0 <= opts.full_episode_fraction < 1:
        parser.error("Invalid lambda or full episode fraction")
    if opts.paired_critic and not opts.paired_goals:
        parser.error("Two-goal value supervision needs paired image goals")
    if opts.actor_refresh_history < 0 or (opts.actor_refresh_history and
                                          not (opts.independent_starts and opts.public_reward_anchors)):
        parser.error("Refreshing causal history requires independent sensor-only Actor starts")
    if opts.independent_starts < 0 or (opts.independent_starts and opts.actor_starts) or not 0 <= opts.reset_start_fraction <= 1:
        parser.error("Choose one source of imagined starts and a valid reset fraction")
    if (not 0 <= opts.actor_late_start_fraction <= 1 or opts.actor_late_start_age < 1
            or (opts.actor_late_start_fraction and not opts.independent_starts)):
        parser.error("Later-grasp sampling requires independent starts, a valid fraction and a positive age")
    if not math.isfinite(opts.command_memory_weight) or opts.command_memory_weight < 0:
        parser.error("Command-memory weight must be finite and nonnegative")
    if (not math.isfinite(opts.fork_command_weight) or opts.fork_command_weight < 0 or
            (opts.fork_command_weight and (not opts.forks or not opts.command_memory_weight))):
        parser.error("Branch command supervision requires measured forks and the existing command head")
    if (not math.isfinite(opts.fork_contact_impulse_weight) or opts.fork_contact_impulse_weight < 0
            or (opts.fork_contact_impulse_weight and not opts.forks)):
        parser.error("Contact impulse supervision needs measured forks and a nonnegative weight")
    if (not math.isfinite(opts.online_contact_impulse_weight) or opts.online_contact_impulse_weight < 0
            or (opts.online_contact_impulse_weight and not opts.contact_conditioned)):
        parser.error("Online contact impulse supervision requires contact conditioning and a finite nonnegative weight")
    if (not math.isfinite(opts.fork_contact_geometry_weight) or opts.fork_contact_geometry_weight < 0
            or (opts.fork_contact_geometry_weight and not opts.forks)):
        parser.error("Contact geometry supervision needs measured forks and a nonnegative weight")
    if not 0. < opts.fork_goal_gap_minimum_deg <= 180. or (
            opts.fork_goal_gap_steps is not None and opts.fork_goal_gap_steps < 1):
        parser.error("The goal difference minimum and number of supervised steps must be positive")
    if not 0. < opts.actuator_mix <= 1. or (opts.actuator_calibration and not opts.command_memory_weight):
        parser.error("Calibrated actuation requires the command head and a blend in (0, 1]")
    if not 0. <= opts.actuator_command_projection <= 1. or (
            opts.actuator_command_projection and not opts.actuator_calibration):
        parser.error("Projecting latent joint targets requires the fixed actuator calibration")
    if not 0 <= opts.wide_goal_fraction <= 1 or not 0 <= opts.near_goal_fraction <= 1 or not 55 < opts.wide_goal_max_deg <= 180:
        parser.error("Invalid wide-goal distribution")
    if not 0<=opts.goal_curriculum_updates<=opts.updates or bool(opts.goal_curriculum_updates)!=bool(opts.goal_curriculum_near):
        parser.error("Supply both the curriculum duration and its initial near-goal distribution")
    if opts.goal_curriculum_near:
        fraction,minimum,maximum=opts.goal_curriculum_near
        if not 0<=fraction<=1 or not 0<minimum<maximum<=55:
            parser.error("Invalid initial near-goal distribution")
    if not 0<=opts.near_axis_fraction<=1 or bool(opts.near_axis_fraction)!=(opts.near_axis is not None):
        parser.error("Supply both a signed near-goal axis and a nonzero fraction in [0,1]")
    if opts.near_axis_angle_scales and any(not 0 < scale <= 1 for scale in opts.near_axis_angle_scales):
        parser.error("Near-goal angular span scales must be in (0,1]")
    run(opts)
