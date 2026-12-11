"""Independent fixed LEFT-hand scene bindings built from the stock task recipe."""
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityCfg, EntityArticulationInfoCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers import ObservationTermCfg, ObservationGroupCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.sensor import ContactMatch
from mjlab.utils.lab_api.math import matrix_from_quat
from dex_supermimic.assets.inhand_cube import get_inhand_object_cfg, _get_spec
from dex_supermimic.tasks.dex_reorient.config.recipe import configure_supermimic
from dex_supermimic.tasks.dex_reorient.reorient_env_cfg import make_reorient_env_cfg

BASE=Path(__file__).resolve().parent
B=json.loads((BASE/'bindings.json').read_text())
CUBE=json.loads((BASE/'assets/cube_nominal.json').read_text())


class FixedEntity(Entity):
    def _build_spec(self):
        self._spec=self.cfg.spec_fn()
        assert not any(b.mocap for b in self._spec.bodies)
        assert not any(j.type==mujoco.mjtJoint.mjJNT_FREE for j in self._spec.joints)


@dataclass
class FixedEntityCfg(EntityCfg):
    def build(self): return FixedEntity(self)


def robot_spec():
    return mujoco.MjSpec.from_file(str(BASE/'left_robot.xml'))


def cube_spec():
    spec=_get_spec()
    body=spec.body('cube')
    body.explicitinertial=True
    body.mass=CUBE['mass_kg']
    body.ipos=CUBE['center_of_mass_offset_m']
    tensor=np.asarray(CUBE['inertia_about_COM_kg_m2'])
    body.fullinertia=[tensor[0,0],tensor[1,1],tensor[2,2],tensor[0,1],tensor[0,2],tensor[1,2]]
    body.simple=0
    for name in ['cube','cube_visual']:
        spec.geom(name).size=[.027,.027,.027]
    return spec


def palm_rot_6d(env,asset_cfg):
    quat=env.scene[asset_cfg.name].data.body_link_pose_w[:,asset_cfg.body_ids[0],3:7]
    return matrix_from_quat(quat).reshape(-1,9)[:,3:]


def reset_open_hand(env,env_ids,position_range,velocity_range,use_default_offset=False,
                    asset_cfg=SceneEntityCfg('robot'),operation='abs'):
    from dex_supermimic.tasks.dex_reorient.mdp.event_impl.joint_reset import reset_joints_within_limits_range
    from dex_supermimic.tasks.dex_reorient.mdp._env_utils import resolve_env_ids
    import torch
    assert position_range=={'.*':(0.,0.)} and not velocity_range
    assert use_default_offset and operation=='abs'
    ids=resolve_env_ids(env,env_ids)
    if not ids.numel():return
    reset_joints_within_limits_range(env,ids,position_range,velocity_range,
        use_default_offset=use_default_offset,asset_cfg=asset_cfg,operation=operation)
    robot=env.scene[asset_cfg.name]
    assert list(robot.joint_names)==B['action_joints']
    positions=torch.tensor([B['open_joint_positions'][n] for n in B['action_joints']],
        dtype=robot.data.default_joint_pos.dtype,device=env.device).expand(len(ids),-1).clone()
    velocities=robot.data.default_joint_vel[ids].clone()
    assert not torch.count_nonzero(velocities)
    robot.write_joint_state_to_sim(positions,velocities,env_ids=ids)


def make_config(num_envs=2,*,evaluation=False,randomized=False,seconds=60.,seed=42):
    nominal_eval=evaluation and not randomized
    cfg=configure_supermimic(make_reorient_env_cfg(play=nominal_eval,num_envs=num_envs,
        palm_subtree_body='left_hand_base_link',soft_pad_geoms=tuple(B['palm_thumb_geoms']),
        geom_size_dr_geoms=None,tip_collision_geoms=tuple(B['tip_geom_to_site']),
        tip_contact_body_names=tuple(B['tip_bodies']),
        distal_finger_object_body_names=tuple(B['distal_bodies']),
        finger_contact_param_geoms=tuple(B['finger_geoms']),cage_up_axis=0),num_envs,50)
    obj=get_inhand_object_cfg();obj.spec_fn=cube_spec
    cfg.scene.entities={
        'robot':FixedEntityCfg(spec_fn=robot_spec,
            init_state=EntityCfg.InitialStateCfg(joint_pos=B['neutral_joint_positions']),
            articulation=EntityArticulationInfoCfg(actuators=(XmlActuatorCfg(target_names_expr=tuple(B['action_joints'])),))),
        'object':obj}
    cfg.scene.terrain=None
    cfg.scene.env_spacing=1.5
    cfg.seed=seed;cfg.auto_reset=False
    cfg.sim.graph_conditional=False
    cfg.sim.nconmax=256
    cfg.sim.njmax=2000
    cfg.sim.mujoco.timestep=.0001;cfg.sim.mujoco.integrator='implicitfast';cfg.decimation=200
    cfg.sim.nan_guard.output_dir=str(BASE/'nan_dumps')
    cfg.commands['reorient_command'].debug_vis=False
    cfg.commands['reorient_command'].palm_body_pattern='left_hand_base_link'
    cfg.viewer.body_name='left_hand_base_link'
    cfg.events.pop('reset_robot_pose',None)
    reset=cfg.events['reset_robot_joints'];reset.func=reset_open_hand
    reset.params['position_range']={'.*':(0.,0.)}
    palm=SceneEntityCfg('robot',body_names=('left_hand_base_link',))
    tips=SceneEntityCfg('robot',site_names=tuple(B['tip_sites']),preserve_order=True)
    for group in cfg.observations.values():
        for name,term in group.terms.items():
            if name.startswith('cube_pos_in_tag') or name.startswith('cube_ori_error'):
                term.params['robot_cfg']=palm
    critic=cfg.observations['critic'].terms
    critic['fingertip_positions'].params['asset_cfg']=SceneEntityCfg('robot',body_names=tuple(B['tip_bodies']),preserve_order=True)
    critic['palm_rot_6d'].func=palm_rot_6d
    critic['palm_rot_6d'].params['asset_cfg']=palm
    critic['dr_params'].params['robot_cfg']=SceneEntityCfg('robot',geom_names=tuple(B['hand_geoms']),actuator_names=['.*'],joint_names=('.*',))
    cfg.rewards['tip_slide'].params['robot_cfg']=tips
    cfg.rewards['cage_escape'].params['robot_cfg']=SceneEntityCfg('robot',body_names=tuple(B['cage_bodies']),preserve_order=True)
    cfg.metrics['fingertip_contact_count'].params['robot_cfg']=tips
    cfg.metrics['cube_height_above_palm'].params['robot_cfg']=palm
    for sensor in cfg.scene.sensors:
        if sensor.name=='palm_object_found':
            sensor.primary=ContactMatch(mode='body',pattern=tuple(B['proximal_bodies']),entity='robot')
        elif sensor.name=='finger_collision':
            sensor.primary=ContactMatch(mode='body',pattern=tuple(B['cage_bodies'][1:]),entity='robot')
    from contact_binding import Revo3TipSlidePenalty
    cfg.rewards['tip_slide'].func=Revo3TipSlidePenalty
    if not nominal_eval:
        cfg.events['robot_friction'].params['asset_cfg']=SceneEntityCfg('robot',geom_names=tuple(B['hand_geoms']))
        for name in ['robot_link_inertia','robot_link_mass']:
            cfg.events[name].params['asset_cfg']=SceneEntityCfg('robot',body_names=tuple(B['hand_bodies']))
        from candidate_sampler import nominal_contact_subset
        from current_velocity_event import apply_current_velocity_disturbance
        for name in ['contact_params_palm_thumb','contact_params_fingers']:
            cfg.events[name].func=nominal_contact_subset
        cfg.events['object_disturbance_force'].func=apply_current_velocity_disturbance
    if evaluation:
        cfg.episode_length_s=seconds;cfg.curriculum.clear()
        if randomized:
            cfg.events['object_disturbance_force'].params.update(use_time_ramp=False,adaptive_curriculum_term='')
    from robust_dr import configure_robust_dr
    configure_robust_dr(cfg,enabled=not nominal_eval,seed=seed)
    from actor_observation import commanded_joint_pos,H_OBS
    cfg.observations['policy']=ObservationGroupCfg(
        terms={
            'joint_pos':ObservationTermCfg(
                func=envs_mdp.joint_pos_rel,
                params={'asset_cfg':SceneEntityCfg('robot',joint_names=tuple(B['action_joints']),preserve_order=True),
                        'biased':True},
                noise=UniformNoiseCfg(n_min=-.01,n_max=.01),
                delay_min_lag=0,delay_max_lag=1,delay_hold_prob=.9,delay_update_period=10),
            'prev_commanded_joint_pos':ObservationTermCfg(func=commanded_joint_pos),
        },
        enable_corruption=not nominal_eval,
        history_length=H_OBS,flatten_history_dim=True)
    return cfg
