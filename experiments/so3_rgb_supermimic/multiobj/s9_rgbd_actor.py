"""Direct S9 actor inference from the fixed-24 wrist and target images and joint history."""

from pathlib import Path
import math
import os
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
for path in (HERE.parent, EXPERIMENTS / 'so3_optb_supermimic', EXPERIMENTS / 'yaw_active_v9',
             EXPERIMENTS / 'yaw_upstream_v10/upstream_src'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from in_hand_rotation_mjlab.world_model.policy import Actor
from multiobj.fixed24_readout import Fixed24Readout, aligned_rotation
from multiobj.multiobj_env import DELTA_D_SCALE_M, PALM_CENTER_IN_HAND, build_rgbd_4ch
from pose_observation import PoseHistory
from multiobj.s9_shape_residual import (BASE_OBS_DIM, COMMAND_ACTION_RESIDUAL_KIND, COMMAND_HISTORY_RESIDUAL_KIND,
                                        COMMAND_MOTION_RESIDUAL_KIND, COMMAND_RESIDUAL_KIND,
                                        DIRECTION_HEAD_KIND, EARLY_SHAPE_KIND, GOAL_STEERING_KIND,
                                        MOTION_FEEDBACK_KIND, SHAPE_CLASSES,
                                        SHAPE_HEAD_KIND, WAYPOINT_MIXTURE_KIND, ShapeResidualActor)
from multiobj.s9_position_calibration import PositionCalibration
from multiobj.s9_camera_anchor import OpeningCameraAnchor
from multiobj.s9_synergy import SynergyHead, SynergyStream
from multiobj.s9_feedback_pgpe import FeedbackGains, FeedbackStream
from multiobj.s9_goal_motion_history import FEATURES as GOAL_MOTION_FEATURES, HISTORY_KIND, GoalMotionHistory
from multiobj.s9_wrist_features import wrist_pose_features
from multiobj.s9_template_constraint import fit_conflict, template_conflict
from multiobj.s9_reset_encoder_bias import RESET_ENCODER_BIAS_KIND, ResetEncoderBias
from multiobj.s9_visual_contact_geometry import (
    CONTACT_GEOMETRY_FEATURES, CONTACT_GEOMETRY_KIND, FINGER_MOTOR_FEATURES, ContactObservation,
)
from so3_rgb_task import D405_FOVY_DEG, D405_NOMINAL_POS, matrix_to_quat, matrix_to_rot6d
from so3_task import goal_obs_from_pose_packet

DEFAULT_ACTOR = (EXPERIMENTS / 'so3_optb_supermimic/runs/so3_optb_fast_s9_gold_20261130'
                 / 'train_01/ckpt/actor_004128.pt')


def rotate(matrix, point):
    return (matrix @ point.unsqueeze(-1)).squeeze(-1)


class OpticalPose(nn.Module):
    """Estimate the object origin in left_hand_base_link using the released surface atlas."""

    def __init__(self, vision, *, reuse_wrist_features=False):
        super().__init__()
        self.vision = vision
        self.reuse_wrist_features = reuse_wrist_features
        core = vision.backend.core
        height, width = core.ppf_grid()
        self.y = slice(2, 80, 2)
        self.x = slice(18, 112, 2)
        y, x = torch.meshgrid(torch.arange(2, 80, 2), torch.arange(18, 112, 2), indexing='ij')
        if (height, width) != y.shape:
            raise ValueError('Expected the released fixed24 alignment sampling grid')
        focal = 48.0 / math.tan(math.radians(D405_FOVY_DEG / 2))
        self.register_buffer('rays', torch.stack(((x + .5 - 64) / focal, (48 - y - .5) / focal,
                                                  -torch.ones_like(x)), -1).reshape(-1, 3))
        self.register_buffer('camera_pos', torch.tensor(D405_NOMINAL_POS))
        self.register_buffer('palm', torch.tensor(PALM_CENTER_IN_HAND))
        self.register_buffer('eye', torch.eye(3))
        self.register_buffer('offsets', .015 * torch.cat((torch.zeros(1, 3), torch.eye(3))))
        self.register_buffer('weights', torch.tensor([1., 1., 1., 1.3]))

    def fit_center(self, points, center, template, scale, rgb, w):
        core = self.vision.backend.core
        observed = torch.cat((rgb, torch.zeros_like(rgb[..., :1])), -1)
        for _ in range(10):
            locations = points[:, None] + center[:, None, None] + self.offsets[None, :, None]
            sampled = core.kernels.surface(template, locations, scale)
            residual = (sampled[:, 0] - observed) * self.weights
            gradient = (sampled[:, 1:] - sampled[:, :1]).permute(0, 2, 3, 1) / .015
            gradient = gradient * self.weights[:, None]
            weight = (w / (1 + residual.square().sum(-1, keepdim=True) / .13**2)).clamp_min(0).sqrt()
            jac = (gradient * weight.unsqueeze(-1)).flatten(1, 2)
            rhs = jac.mT @ (residual * weight).flatten(1, 2).unsqueeze(-1)
            update = torch.linalg.solve(jac.mT @ jac + .018 * self.eye, rhs).squeeze(-1)
            center = center - update.clamp(-.15, .15)
        return center

    def image_center(self, image, rotation, mesh, rgb, w, center, correction):
        """Fit the hand-frame origin to this RGB-D capture at the provided surface orientation."""
        core = self.vision.backend.core
        cam_rotation = correction @ core.base.dense.hand_from_camera
        palm_depth = -(cam_rotation[..., :, 2] * (self.palm - self.camera_pos)).sum(-1)
        depth = palm_depth[:, None] + DELTA_D_SCALE_M * image[:, 3, self.y, self.x].flatten(1)
        cloud = self.rays * depth.unsqueeze(-1)
        centroid = (w * cloud).sum(1)
        points = ((cloud - centroid.unsqueeze(1)) / .04) @ (cam_rotation.mT @ rotation)
        center = self.fit_center(points, center, core.kernels.alignment.atlas[mesh],
                                 core.scale[mesh], rgb, w)
        return self.camera_pos + rotate(cam_rotation, centroid) - rotate(rotation, .04 * center)

    @torch.inference_mode()
    def forward(self, image, *, reuse_wrist_features=None, target_mesh=None, template_refit=None):
        """Return metric hand-frame position, hand-frame rotation and optical availability."""
        backend = self.vision.backend
        core = backend.core
        reuse = self.reuse_wrist_features if reuse_wrist_features is None else reuse_wrist_features
        if reuse:
            code, mesh, cost, rgb, w, center, correction = wrist_pose_features(backend, image)
        else:
            code, info = backend.encode_with_info(image)
            _, _, logits, rgb, w, center, _, _ = core.kernels(image)
            mesh = torch.where(info['accepted'], info['candidate_mesh'], logits.argmax(dim=-1))
            cost = info['cost_after']
            correction = core.kernels.pose_correction(image)
        rotation = aligned_rotation(code)
        if template_refit is not None:
            conflicts = template_conflict(mesh, target_mesh).nonzero().flatten()
            if conflicts.numel():
                _, prior, _, _, _, _, rays, depth = core.kernels(image[conflicts])
                a, b, _, accept_a, accept_b, fit_cost = fit_conflict(backend, rotation[conflicts], mesh[conflicts],
                    target_mesh[conflicts], cost[conflicts], prior, rgb[conflicts], w[conflicts], center[conflicts],
                    rays, depth, correction[conflicts])
                fitted, accept = (a, accept_a) if template_refit == 'strict' else (b, accept_b)
                chosen = conflicts[accept]
                rotation[chosen] = fitted[accept]
                mesh[chosen] = target_mesh[chosen]
                cost[chosen] = fit_cost[accept]
                old_to_fit = prior[accept].mT @ correction[chosen].mT @ fitted[accept]
                center[chosen] = (center[chosen, None] @ old_to_fit).squeeze(1)
        position = self.image_center(image, rotation, mesh, rgb, w, center, correction)
        valid = (w.sum((1, 2)) > .9) & (cost < backend.accept_max)
        valid &= torch.isfinite(position).all(-1) & torch.isfinite(rotation).all(dim=(1, 2))
        return position, rotation, valid


class S9RGBDActor:
    """One control tick per call. Both current and goal object poses come from RGB-D."""

    def __init__(self, checkpoint=DEFAULT_ACTOR, *, device='cpu', release=None, workers=1,
                 delay_steps=None, controller_dt=.05, delta_max_rad=.07, joint_names=None, q_default=None,
                 shape_residual=False, reuse_wrist_features=None, directional_action_head=False,
                 waypoint_action_mixture=False, motion_feedback=False, goal_motion_history=False,
                 reset_encoder_bias=False, contact_geometry=None, visual_distance_correction=False,
                 visual_motor_tracking=False, episode_memory=None):
        blob = torch.load(checkpoint, map_location='cpu', weights_only=True)
        saved_head = blob.get('shape_head')
        saved_early_shape = blob.get('s9_early_shape')
        saved_waypoint = blob.get('waypoint_action_mixture')
        saved_steering = blob.get('s9_goal_steering')
        saved_motion = blob.get('motion_feedback')
        saved_history = blob.get('goal_motion_history')
        saved_reset_bias = blob.get('s9_reset_encoder_bias')
        saved_contact = blob.get('s9_visual_contact_geometry')
        saved_command = blob.get('s9_static_command_residual')
        saved_episode_memory = blob.get('s9_episode_memory')
        memory_mode = saved_episode_memory if episode_memory is None else episode_memory
        if saved_episode_memory is not None and memory_mode != saved_episode_memory:
            raise ValueError('Cannot change the memory mode of a saved optical policy')
        if memory_mode is not None and (not saved_head or blob['obs_dim'] != 489
                                        or 's9_synergy' in blob or 's9_feedback_pgpe' in blob):
            raise ValueError('Episode memory requires the standard fixed24 shape-aware visual actor')
        self.memory_hidden = None
        saved_distance_correction = bool(saved_contact and saved_contact.get('distance_correction', False))
        saved_motor_tracking = bool(saved_contact and saved_contact.get('motor_tracking', False))
        if saved_reset_bias not in (None, RESET_ENCODER_BIAS_KIND):
            raise ValueError(f'Unsupported fixed-neutral encoder calibration {saved_reset_bias!r}')
        if saved_contact is not None and (saved_contact['kind'] != CONTACT_GEOMETRY_KIND or not saved_head):
            raise ValueError('Unsupported visual contact geometry payload')
        if saved_command is not None and (
                saved_command['kind'] not in (COMMAND_ACTION_RESIDUAL_KIND, COMMAND_RESIDUAL_KIND,
                                              COMMAND_HISTORY_RESIDUAL_KIND, COMMAND_MOTION_RESIDUAL_KIND)
                or not saved_head):
            raise ValueError('Unsupported static command residual payload')
        if visual_distance_correction and contact_geometry is None and not saved_distance_correction:
            raise ValueError('Distance correction requires visual contact geometry')
        if visual_motor_tracking and not (visual_distance_correction and contact_geometry is not None):
            raise ValueError('Motor tracking requires the visual distance correction')
        if saved_motor_tracking and not saved_distance_correction:
            raise ValueError('Invalid motor tracking policy configuration')
        if saved_contact is not None and contact_geometry is not None and (
                visual_distance_correction != saved_distance_correction or visual_motor_tracking != saved_motor_tracking):
            raise ValueError('Cannot change the distance correction mode of a saved policy')
        if saved_head not in (None, SHAPE_HEAD_KIND, DIRECTION_HEAD_KIND):
            raise ValueError(f'Unsupported optical shape head {saved_head!r}')
        if saved_early_shape is not None and (saved_early_shape != EARLY_SHAPE_KIND or not saved_head):
            raise ValueError(f'Unsupported first-layer visual geometry {saved_early_shape!r}')
        if saved_waypoint is not None and (saved_waypoint != WAYPOINT_MIXTURE_KIND or not saved_head):
            raise ValueError(f'Unsupported visual waypoint action mixture {saved_waypoint!r}')
        if saved_steering is not None and (saved_steering != GOAL_STEERING_KIND or not saved_head):
            raise ValueError(f'Unsupported visual goal steering {saved_steering!r}')
        if saved_motion is not None and (saved_motion != MOTION_FEEDBACK_KIND or not saved_head):
            raise ValueError(f'Unsupported visual motion feedback {saved_motion!r}')
        if saved_history is not None and (saved_history != HISTORY_KIND or not saved_head):
            raise ValueError(f'Unsupported visual goal motion history {saved_history!r}')
        expected_obs_dim = BASE_OBS_DIM + (SHAPE_CLASSES if saved_head else 0) + (
            GOAL_MOTION_FEATURES if saved_history else 0) + (CONTACT_GEOMETRY_FEATURES if saved_contact else 0)
        expected_obs_dim += FINGER_MOTOR_FEATURES * saved_motor_tracking
        if (blob['recipe'] != 'revo3_so3_optb_supermimic' or blob['obs_dim'] != expected_obs_dim
                or blob['act_dim'] != 21 or blob['cube_pose_history_frames'] != 3
                or blob['action'] != 'normalized_joint_position_delta'):
            raise ValueError('Expected the Option B actor with three optical packets and compatible observations')
        self.dt = blob['physics_dt_s'] * blob['physics_substeps']
        if not math.isclose(controller_dt, self.dt) or not math.isclose(delta_max_rad, blob['delta_max_rad']):
            raise ValueError('Control interval or action increment is incompatible with the source actor')
        profile = blob['cube_pose_camera']
        self.expiry_ticks = round(profile['expiry_s'] / self.dt)
        if (motion_feedback or saved_motion or goal_motion_history or saved_history) and self.expiry_ticks < 1:
            raise ValueError('Visual motion feedback requires timestamped pose packets')
        self.joint_names = tuple(blob['joint_names'])
        if joint_names is not None and tuple(joint_names) != self.joint_names:
            raise ValueError('Joint order is incompatible with the source actor')
        self.shape_residual = bool(shape_residual or saved_head or directional_action_head or waypoint_action_mixture
                                   or motion_feedback or goal_motion_history)
        if contact_geometry is not None and not self.shape_residual:
            raise ValueError('Geometric proximity requires a shape-aware visual policy')
        self._target_image_shape = None
        calibration = blob.get('fixed24_position_calibration')
        self.position_calibration = PositionCalibration.load(calibration, device) if calibration is not None else None
        anchor = blob.get('fixed24_camera_anchor')
        self.camera_anchor = OpeningCameraAnchor.load(anchor) if anchor is not None else None
        if saved_head:
            self.actor = ShapeResidualActor(Actor(BASE_OBS_DIM, blob['act_dim'], blob['hidden']))
            if saved_early_shape:
                self.actor.enable_early_shape(blob['state_dict']['early_shape_geometry'])
            if saved_head == DIRECTION_HEAD_KIND:
                self.actor.enable_directional_head()
            if saved_waypoint:
                self.actor.enable_waypoint_mixture()
            if saved_steering:
                self.actor.enable_goal_steering()
            if saved_motion:
                self.actor.enable_motion_feedback(self.expiry_ticks)
            if saved_history:
                self.actor.enable_goal_motion_history()
            if saved_contact:
                self.actor.enable_visual_contact_geometry(distance_correction=saved_distance_correction,
                                                          motor_tracking=saved_motor_tracking)
            if saved_command is not None:
                state = blob['state_dict']
                kind = saved_command['kind']
                self.actor.enable_command_residual(state['command_lower'], state['command_upper'],
                                                   state['command_delta_min'], state['command_delta_max'],
                                                   recenter=saved_command['recenter'],
                                                   in_logits=kind != COMMAND_ACTION_RESIDUAL_KIND,
                                                   with_history=kind == COMMAND_HISTORY_RESIDUAL_KIND,
                                                   motion_expiry_ticks=self.expiry_ticks
                                                   if kind == COMMAND_MOTION_RESIDUAL_KIND else None,
                                                   motion_scale=state.get('command_motion_scale'))
            if saved_episode_memory is not None:
                from multiobj.s9_episode_memory import EpisodeMemory
                self.actor.episode_memory = EpisodeMemory(memory_mode)
            self.actor.load_state_dict(blob['state_dict'])
        else:
            self.actor = Actor.from_checkpoint(blob)
            if self.shape_residual:
                self.actor = ShapeResidualActor(self.actor)
        if directional_action_head:
            self.actor.enable_directional_head()
        if waypoint_action_mixture:
            self.actor.enable_waypoint_mixture()
        if motion_feedback:
            self.actor.enable_motion_feedback(self.expiry_ticks)
        if goal_motion_history:
            self.actor.enable_goal_motion_history()
        if contact_geometry is not None:
            self.actor.enable_visual_contact_geometry(distance_correction=visual_distance_correction,
                                                      motor_tracking=visual_motor_tracking)
        if memory_mode is not None and saved_episode_memory is None:
            from multiobj.s9_episode_memory import EpisodeMemory
            self.actor.episode_memory = EpisodeMemory(memory_mode)
        self.goal_motion_history = GoalMotionHistory() if saved_history or goal_motion_history else None
        self.actor.eval().to(device)
        self.synergy_head = None
        self.synergy_stream = SynergyStream()
        if 's9_synergy' in blob:
            self.synergy_head = SynergyHead.from_checkpoint(self.actor.obs_dim,self.joint_names,blob['s9_synergy'],device)
        self.feedback_head = None
        self.feedback_stream = FeedbackStream()
        if 's9_feedback_pgpe' in blob:
            if self.synergy_head is not None or not self.shape_residual:
                raise ValueError('Optical PGPE requires a single feedback head and a visual shape readout')
            self.feedback_head=FeedbackGains.from_checkpoint(self.joint_names,blob['s9_feedback_pgpe'],device)
        if release is None and 'fixed24_readout_dir' in blob:
            release = Path(checkpoint).resolve().parent / blob['fixed24_readout_dir']
        if reuse_wrist_features is None:
            setting = os.environ.get('S9_REUSE_WRIST_FEATURES', '0')
            if setting not in ('0','1'):
                raise ValueError('S9_REUSE_WRIST_FEATURES must be 0 or 1')
            reuse_wrist_features = setting == '1'
        self.optics = OpticalPose(Fixed24Readout.load(release, device=device, workers=workers),
                                  reuse_wrist_features=reuse_wrist_features).to(device)
        # A rendered image can already be available at the control tick. Older S9
        # checkpoints emulate the one-tick camera lag they were originally trained on.
        self.delay = blob.get('optical_delay_steps', 1) if delay_steps is None else delay_steps
        if self.delay not in range(profile['maximum_delay_steps'] + 1):
            raise ValueError('Unsupported number of control ticks between capture and observation')
        self.history = None
        self._joint_history = None
        self._target_image_code = None
        reference = blob.get('q_default') if q_default is None else q_default
        self.q_default = None if reference is None else torch.as_tensor(reference, dtype=torch.float32, device=device).reshape(21)
        self.reset_encoder_bias = ResetEncoderBias(self.q_default) if reset_encoder_bias or saved_reset_bias else None
        geometry = saved_contact['geometry'] if saved_contact else contact_geometry
        motor_joint_names = self.joint_names if saved_motor_tracking or visual_motor_tracking else None
        self.contact_geometry = (ContactObservation(geometry, self.q_default, self.expiry_ticks, motor_joint_names)
                                 if geometry is not None else None)

    @staticmethod
    def prepare_rgbd(rgb, depth_m, d_palm_m):
        """Prepare BCHW RGB in [0,1] and aligned depth in metres using the calibrated palm depth."""
        return build_rgbd_4ch(rgb, depth_m, d_palm_m, out_hw=(96, 128), training=False)

    @torch.inference_mode()
    def set_goal_image(self, goal_rgbd):
        """Set a new open-palm target image while keeping wrist and motor histories continuous."""
        self._target_image_code = self.encode_goal(goal_rgbd.to(self.optics.rays.device))

    @torch.inference_mode()
    def step_joints(self, wrist_rgbd, measured_rad, command_rad, reset=None):
        """Advance one 20 Hz control tick using 21 measured and last commanded absolute joint angles."""
        if self._target_image_code is None or self.q_default is None:
            raise ValueError('Set the target image and supply the 21 calibrated default joints when loading an older checkpoint.')
        device = self.optics.rays.device
        q = torch.as_tensor(measured_rad, dtype=torch.float32, device=device)
        cmd = torch.as_tensor(command_rad, dtype=torch.float32, device=device)
        if q.ndim != 2 or q.shape[-1] != 21 or q.shape != cmd.shape or wrist_rgbd.shape[0] != len(q):
            raise ValueError('Expected one wrist image and two [B,21] joint tensors per tick.')
        goal = self._target_image_code.expand(len(q), -1)
        done = torch.zeros(len(q), dtype=torch.bool, device=device) if reset is None else reset.to(device=device, dtype=torch.bool).reshape(len(q))
        frame = torch.cat((q - self.q_default, cmd), -1)
        if self._joint_history is None:
            self._joint_history = frame[:, None].repeat(1, 10, 1)
            done = torch.ones_like(done)
        else:
            if self._joint_history.shape[0] != len(q):
                raise ValueError('Use a new controller when changing the number of streams.')
            self._joint_history = torch.cat((self._joint_history[:, 1:], frame[:, None]), dim=1)
            self._joint_history[done] = frame[done, None, :]
        q_hist, cmd_hist = self._joint_history.split(21, dim=-1)
        base = torch.cat((q_hist.flatten(1), cmd_hist.flatten(1)), dim=-1)
        return self.step(wrist_rgbd.to(device), base, goal, done)

    @torch.inference_mode()
    def encode_goal_rotation(self, goal_image):
        """Read the orientation of a new goal image of the same object without resetting any stream."""
        return matrix_to_quat(aligned_rotation(self.optics.vision.encode_goal(goal_image)))

    @torch.inference_mode()
    def encode_goal(self, goal_image, *, env_ids=None, cache_shape=False):
        """Decode target orientation and cache the shape seen in each active stream's goal image."""
        if getattr(self, 'synergy_head', None) is not None:
            self.synergy_stream.reset(env_ids)
        if getattr(self, 'feedback_head', None) is not None:
            self.feedback_stream.reset(env_ids)
        camera_anchor = getattr(self, 'camera_anchor', None)
        if (not cache_shape and not self.shape_residual and camera_anchor is None
                and getattr(self, 'position_calibration', None) is None):
            return self.encode_goal_rotation(goal_image)
        backend = self.optics.vision.backend
        code, info = backend.encode_with_info(goal_image)
        # The registered point-pair candidate takes precedence when accepted by the optical
        # readout. Remaining images use the same classifier as wrist registration.
        mesh = info['candidate_mesh'].clone()
        fallback = (~info['accepted']).nonzero().flatten()
        for indices in fallback.split(backend.batch_size):
            if indices.numel():
                logits = backend.core.kernels(goal_image.index_select(0, indices))[2]
                mesh[indices] = logits.argmax(-1)
        shape = torch.nn.functional.one_hot(mesh, SHAPE_CLASSES).to(code)
        if env_ids is None:
            self._target_image_shape = shape
        else:
            if self._target_image_shape is None:
                raise ValueError('Encode one target image per stream before replacing individual targets')
            self._target_image_shape[env_ids] = shape
        if camera_anchor is not None:
            camera_anchor.set_goal(backend.core, goal_image, mesh, env_ids)
        return matrix_to_quat(aligned_rotation(code))

    def action_logits(self, observation):
        """Unsquashed policy mean for a real or imagined optical observation."""
        if self.shape_residual:
            return self.actor.action_logits(observation)
        return self.actor.net(self.actor.norm(observation))

    def normalized_observation(self, observation):
        """Use the original observation statistics and leave the visual class features on [0, 1]."""
        if self.shape_residual:
            base_obs = observation[:, :BASE_OBS_DIM]
            return torch.cat((self.actor.base.norm(base_obs), observation[:, BASE_OBS_DIM:]), dim=-1)
        return self.actor.norm(observation)

    def memory_logits(self, observations, hidden):
        batch, ticks, features = observations.shape
        flat = observations.reshape(-1, features)
        normalized = self.normalized_observation(flat).reshape(batch, ticks, features)
        offset, final = self.actor.episode_memory(normalized, hidden)
        return self.action_logits(flat).reshape(batch, ticks, -1) + offset, final

    def memory_step(self, observation, reset):
        memory = self.actor.episode_memory
        incoming = self.memory_hidden
        if incoming is None:
            incoming = memory.zero(observation)
        incoming = incoming.masked_fill(reset[:, None], 0.)
        logits, self.memory_hidden = self.memory_logits(observation[:, None], incoming)
        return logits[:, 0], incoming

    def actor_checkpoint_config(self):
        head = (DIRECTION_HEAD_KIND if self.actor.directional else SHAPE_HEAD_KIND) if self.shape_residual else None
        model = dict(obs_dim=self.actor.obs_dim, shape_head=head,
                     state_dict={key: value.detach().cpu() for key, value in self.actor.state_dict().items()})
        if getattr(self.actor, 'episode_memory', None) is not None:
            model['s9_episode_memory'] = self.actor.episode_memory.mode
        if self.shape_residual and self.actor.early_shape is not None:
            model['s9_early_shape'] = EARLY_SHAPE_KIND
        if self.shape_residual and self.actor.waypoint_mixture:
            model['waypoint_action_mixture'] = WAYPOINT_MIXTURE_KIND
        if self.shape_residual and self.actor.goal_steering is not None:
            model['s9_goal_steering'] = GOAL_STEERING_KIND
        if self.shape_residual and self.actor.motion_feedback:
            model['motion_feedback'] = MOTION_FEEDBACK_KIND
        if self.shape_residual and self.actor.command_residual_head is not None:
            kind = COMMAND_RESIDUAL_KIND if self.actor.command_residual_in_logits else COMMAND_ACTION_RESIDUAL_KIND
            if self.actor.command_history_gru is not None:
                kind = COMMAND_HISTORY_RESIDUAL_KIND
            if self.actor.command_motion_expiry_ticks is not None:
                kind = COMMAND_MOTION_RESIDUAL_KIND
            model['s9_static_command_residual'] = dict(kind=kind, recenter=self.actor.recenter_command_actions)
        if getattr(self, 'goal_motion_history', None) is not None:
            model['goal_motion_history'] = HISTORY_KIND
        if getattr(self, 'reset_encoder_bias', None) is not None:
            model['s9_reset_encoder_bias'] = RESET_ENCODER_BIAS_KIND
        if getattr(self, 'contact_geometry', None) is not None:
            model['s9_visual_contact_geometry'] = dict(kind=CONTACT_GEOMETRY_KIND, geometry=self.contact_geometry.model)
            if self.actor.visual_distance_correction:
                model['s9_visual_contact_geometry']['distance_correction'] = True
            if self.actor.visual_motor_tracking:
                model['s9_visual_contact_geometry']['motor_tracking'] = True
        if getattr(self, 'position_calibration', None) is not None:
            model['fixed24_position_calibration'] = self.position_calibration.checkpoint()
        if getattr(self, 'camera_anchor', None) is not None:
            model['fixed24_camera_anchor'] = self.camera_anchor.checkpoint()
        if getattr(self, 'synergy_head', None) is not None:
            model['s9_synergy'] = self.synergy_head.checkpoint()
        if getattr(self, 'feedback_head', None) is not None:
            model['s9_feedback_pgpe'] = self.feedback_head.checkpoint()
        return model

    def start(self, template):
        self.memory_hidden = None
        if getattr(self, 'feedback_head', None) is not None:
            self.feedback_stream.reset()
        if getattr(self, 'goal_motion_history', None) is not None:
            self.goal_motion_history.clear()
        if getattr(self, 'axis_route', None) is not None:
            self.axis_route.clear()
        if getattr(self, 'reset_encoder_bias', None) is not None:
            self.reset_encoder_bias.clear()
        if getattr(self, 'contact_geometry', None) is not None:
            self.contact_geometry.clear()
        self.history = PoseHistory(template, 3)
        self.queue = template.new_zeros((len(template), self.delay + 1, 9))
        self.available = self.queue.new_zeros(self.queue.shape[:2], dtype=torch.bool)
        self.last = self.queue[:, 0].clone()
        self.age = self.available[:, 0].long().fill_(self.expiry_ticks + 1)

    def advance(self, measurement, observed, reset):
        """Keep real successive captures in causal order and expire missing optical packets."""
        if self.history is None:
            self.start(measurement)
        if len(measurement) != len(self.last):
            raise ValueError('Create a fresh controller or call start() when changing batch size')
        reset = reset.reshape(-1).bool()
        self.available[reset] = False
        self.age[reset] = self.expiry_ticks + 1
        self.last[reset] = 0
        self.queue = torch.cat((self.queue[:, 1:], measurement[:, None]), dim=1)
        self.available = torch.cat((self.available[:, 1:], observed.reshape(-1, 1)), dim=1)
        arrived = self.available[:, 0]
        self.last = torch.where(arrived[:, None], self.queue[:, 0], self.last)
        self.age = torch.where(arrived, self.delay, (self.age + 1).clamp_max(self.expiry_ticks + 1))
        fresh = self.age <= self.expiry_ticks
        age_fraction = self.age.clamp_max(self.expiry_ticks) / self.expiry_ticks
        packet = torch.cat((torch.where(fresh[:, None], self.last, 0.), fresh[:, None], age_fraction[:, None]), 1)
        history = self.history.push(packet, reset)
        return history, packet

    @torch.inference_mode()
    def observe(self, image, base_proprio, encoded_goal, reset):
        """Advance optical history and return inputs for both policy learning and control."""
        if base_proprio.shape != (len(image), 420) or encoded_goal.shape != (len(image), 4):
            raise ValueError('Expected time-aligned 420D joint observation and one encoded target per image')
        template_refit = getattr(self, 'template_refit', None)
        if template_refit is None:
            position, rotation, observed = self.optics(image)
        else:
            mesh = self._target_image_shape.argmax(-1).expand(len(image))
            position, rotation, observed = self.optics(image, target_mesh=mesh, template_refit=template_refit)
        if getattr(self, 'camera_anchor', None) is not None:
            rotation = self.camera_anchor.correct(self.optics.vision.backend.core, image, rotation, observed, reset)
        measurement = torch.cat((position / .05, matrix_to_rot6d(rotation)), -1)
        return self.observe_capture(measurement, observed, base_proprio, encoded_goal, reset)

    def observe_capture(self, measurement, observed, base_proprio, encoded_goal, reset):
        """Use one fresh capture, applying the configured optical delay exactly once."""
        n = len(measurement)
        if measurement.shape != (n, 9) or base_proprio.shape != (n, 420) or encoded_goal.shape != (n, 4):
            raise ValueError('Incompatible capture, joint input or encoded goal')
        if getattr(self, 'position_calibration', None) is not None:
            if self._target_image_shape is None or len(self._target_image_shape) not in (1, n):
                raise ValueError('Encode the goal image before applying the wrist position calibration')
            joints = torch.cat((base_proprio[:, 189:210], base_proprio[:, 399:420]), -1)
            delta = self.position_calibration(measurement, joints, self._target_image_shape.expand(n, -1))
            position = measurement[:, :3] + torch.where(observed.reshape(n, 1), delta / .05, 0.)
            measurement = torch.cat((position, measurement[:, 3:]), -1)
        history, packet = self.advance(measurement, observed, reset)
        raw_proprio = base_proprio
        if getattr(self, 'reset_encoder_bias', None) is not None:
            base_proprio = self.reset_encoder_bias.correct(base_proprio, reset)
        if getattr(self, 'axis_route', None) is not None:
            encoded_goal = self.axis_route.update(packet, self.age == self.delay, encoded_goal, reset)
        goal = goal_obs_from_pose_packet(packet, encoded_goal)
        if self.shape_residual:
            shape = self._target_image_shape
            if shape is None or len(shape) not in (1, n):
                raise ValueError('Encode the target RGB-D image for each control stream first')
            features = (base_proprio, history, goal, shape.expand(n, -1))
            if getattr(self, 'goal_motion_history', None) is not None:
                trail = self.goal_motion_history.update(packet, self.age == self.delay, encoded_goal, reset)
                features += (trail,)
            if getattr(self, 'contact_geometry', None) is not None:
                contact = self.contact_geometry.features(packet, raw_proprio, shape.expand(n, -1).argmax(-1), reset)
                features += (contact,)
            return torch.cat(features, -1)
        return torch.cat((base_proprio, history, goal), -1)

    @torch.inference_mode()
    def step(self, image, base_proprio, encoded_goal, reset):
        """base_proprio contains 10 measured and 10 commanded 21D joint frames."""
        obs = self.observe(image, base_proprio, encoded_goal, reset)
        return self.action_from_observation(obs, reset)

    def action_from_observation(self, obs, reset):
        if getattr(self, 'feedback_head', None) is not None:
            return self.feedback_stream.step(self,obs,reset)[0]
        if getattr(self, 'synergy_head', None) is not None:
            action, _ = self.synergy_stream.step(self,obs,reset)
            return action
        if getattr(self.actor, 'episode_memory', None) is not None:
            return self.memory_step(obs, reset)[0].tanh()
        return self.actor(obs)

    def close(self):
        self.optics.vision.close()
