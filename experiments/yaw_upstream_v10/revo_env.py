"""Minimal Revo3 embodiment of upstream HandCube yaw; no v8 runtime imports."""
from pathlib import Path
from dataclasses import dataclass
import sys, types, json
import numpy as np
import mujoco
import torch

HERE = Path(__file__).resolve().parent
UP = HERE / 'upstream_src'
sys.path.insert(0, str(UP))
# Import upstream modules without its unrelated task registration side effects.
for name, rel in [('in_hand_rotation_mjlab.tasks', 'tasks'),
                  ('in_hand_rotation_mjlab.tasks.hand_cube', 'tasks/hand_cube'),
                  ('in_hand_rotation_mjlab.robots', 'robots'),
                  ('in_hand_rotation_mjlab.robots.leap_hand', 'robots/leap_hand')]:
    mod = types.ModuleType(name)
    mod.__path__ = [str(UP / 'in_hand_rotation_mjlab' / rel)]
    sys.modules[name] = mod
from in_hand_rotation_mjlab.tasks.hand_cube.hand_cube_env_cfg import make_hand_cube_inhand_rotate_env_cfg
from in_hand_rotation_mjlab.tasks.hand_cube import mdp
from mjlab.entity import Entity, EntityCfg, EntityArticulationInfoCfg
from mjlab.managers import EventTermCfg, SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.terrains import TerrainEntityCfg
from sysid_physics import (
    robot_spec as pace_spec, PaceSampledActuatorCfg, JOINTS as SYSID_JOINTS,
    DELAY_PD_CHOICES,
)

B = json.loads((HERE/'bindings.json').read_text())
BANK = np.load(HERE/'assets/support_pose_bank.npz')
JOINTS = B['action_joints']
Q_RESET = dict(zip(JOINTS, BANK['fixed_hand_q'].tolist()))
WORLD_LIFT = 0.245 - float(BANK['cube_pose_wxyz'][:, 2].mean())
MOUNT = json.loads((HERE/'horizontal_model.json').read_text())
MOUNT_POS = tuple(np.array(MOUNT['palm_position']) + [0,0,WORLD_LIFT])
MOUNT_QUAT = (0., 2**-.5, 0., 2**-.5)
SIZE_BINS = (.95, .9, 1.0, 1.05, 1.1)
SIZE_JITTER = .025
OBS_BIAS_MIN = np.deg2rad(.5)
OBS_BIAS_MAX = np.deg2rad(1.0)
_SYSID = json.loads((HERE/'assets/revo3_pace_sysid.json').read_text())['parameters']['joints']


class RevoYawEnv(ManagerBasedRlEnv):
    """Task semantics on local mjlab, with read-only substep safety statistics."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from operating_safety_monitor import OperatingSafetyMonitor
        self.safety = OperatingSafetyMonitor(self)
        old_substep = self.metrics_manager.compute_substep
        def substep():
            self.safety.launch()
            old_substep()
            self._capture_v10_effort_utilization()
        self.metrics_manager.compute_substep = substep
        # Local mjlab otherwise evaluates rewards/termination on kinematics from
        # before the final integration. Refresh without advancing PD or time.
        old_termination = self.termination_manager.compute
        def termination():
            self.sim.forward()
            return old_termination()
        self.termination_manager.compute = termination
        self._v10_util_sum = torch.zeros((self.num_envs, len(JOINTS)), device=self.device)
        self._v10_util_sq_sum = torch.zeros_like(self._v10_util_sum)
        self._v10_util_max = torch.zeros_like(self._v10_util_sum)
        self._v10_util_count = torch.zeros(self.num_envs, device=self.device)
        self._v10_episode_util_sq_sum = torch.zeros_like(self._v10_util_sum)
        self._v10_episode_util_count = torch.zeros(self.num_envs, device=self.device)
        self._v10_terminal_episode_util_rms = torch.zeros_like(self._v10_util_sum)
        self._v10_capture_ids = self.scene['robot'].actuators[0].global_ctrl_ids.long()

    def _capture_v10_effort_utilization(self):
        forces = self.sim.data.actuator_force
        limits = self.sim.model.actuator_forcerange
        if not isinstance(forces, torch.Tensor):
            forces = forces._tensor
        if not isinstance(limits, torch.Tensor):
            limits = limits._tensor
        if limits.ndim == 2:
            limits = limits.unsqueeze(0).expand(self.num_envs, -1, -1)
        tau = forces[:, self._v10_capture_ids].abs()
        effort = limits[:, self._v10_capture_ids, 1].abs().clamp_min(1e-12)
        utilization = tau / effort
        self._v10_util_sum.add_(utilization)
        self._v10_util_sq_sum.add_(utilization.square())
        self._v10_util_max.copy_(torch.maximum(self._v10_util_max, utilization))
        self._v10_util_count.add_(1)
        self._v10_episode_util_sq_sum.add_(utilization.square())
        self._v10_episode_util_count.add_(1)

    def step(self, action):
        self.safety.step_flags.zero_()
        self._v10_util_sum.zero_()
        self._v10_util_sq_sum.zero_()
        self._v10_util_max.zero_()
        self._v10_util_count.zero_()
        return super().step(action)

class FixedEntity(Entity):
    def _build_spec(self):
        self._spec = self.cfg.spec_fn()
        assert not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in self._spec.joints)

@dataclass
class FixedEntityCfg(EntityCfg):
    def build(self):
        return FixedEntity(self)


def robot_spec():
    spec = pace_spec()
    # The XML is in CAD coordinates. The support bank was generated with this
    # palm-up mount; both the spec and Entity init must retain the transform.
    root = spec.body('left_hand_base_link')
    root.pos = MOUNT_POS
    root.quat = MOUNT_QUAT
    return spec


def cube_spec(condim=4):
    c = json.loads((HERE/'assets/cube_nominal.json').read_text())
    if condim not in (3, 4):
        raise ValueError(f'cube condim must be 3 or 4, got {condim}')
    spec = mujoco.MjSpec.from_string(f'<mujoco><worldbody><body name="cube"><freejoint/><geom name="cube_geom" type="box" size=".027 .027 .027" mass=".12" rgba=".8 .3 .1 1" condim="{condim}"/></body></worldbody></mujoco>')
    body = spec.body('cube')
    body.explicitinertial = True; body.mass = c['mass_kg']; body.ipos = c['center_of_mass_offset_m']
    t = np.asarray(c['inertia_about_COM_kg_m2'])
    body.fullinertia = [t[0,0],t[1,1],t[2,2],t[0,1],t[0,2],t[1,2]]
    body.simple = 0
    return spec


@requires_model_fields("geom_size")
def reset_cached(env, env_ids):
    """Sample geometrically supported Revo grasps directly, with no startup controller."""
    ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
    if isinstance(ids, slice):
        ids = torch.arange(env.num_envs, device=env.device)[ids]
    n = len(ids)
    if not hasattr(env, '_v10_bank'):
        # Use upstream cache scale bins; bank provides physically consistent poses at each size.
        mask = np.isin(np.round(BANK['size_scale'], 2), [.9,.95,1.,1.05,1.1])
        env._v10_bank = torch.tensor(BANK['cube_pose_wxyz'][mask], dtype=torch.float32, device=env.device)
        env._v10_scales = torch.tensor(BANK['size_scale'][mask], dtype=torch.float32, device=env.device)
    # Match upstream cached-size bins and per-episode +/-0.025 size jitter.
    # This bank contains all five requested bins; select the nearest available
    # supported pose for the jittered scale.
    size_bins = torch.tensor(SIZE_BINS, dtype=torch.float32, device=env.device)
    base_scale = size_bins[ids.long() % len(SIZE_BINS)]
    scales = base_scale + (torch.rand(n, device=env.device) * 2 - 1) * SIZE_JITTER
    distances = (env._v10_scales[None] - scales[:, None]).abs()
    nearest = distances.min(-1, keepdim=True).values
    eligible = distances <= nearest + 1e-6
    pick = torch.rand_like(distances).masked_fill(~eligible, -1).argmax(-1)
    pose = env._v10_bank[pick].clone()
    pose[:, :3] += (torch.rand(n,3,device=env.device)*2-1) * torch.tensor(
        [.003,.003,.002],device=env.device)
    # Upstream cached reset has no roll/pitch perturbation and samples yaw
    # uniformly over [-pi, pi].
    angles = torch.zeros((n, 3), device=env.device)
    angles[:, 2] = (torch.rand(n, device=env.device) * 2 - 1) * np.pi
    pose[:, 3:] = quat_mul(pose[:, 3:], quat_from_euler_xyz(*angles.unbind(-1)))
    pose[:, :3] += env.scene.env_origins[ids]
    pose[:, 2] += WORLD_LIFT
    cube = env.scene['cube']
    gid = env.sim.mj_model.geom('cube/cube_geom').id
    env.sim.model.geom_size[ids, gid, :3] = .027 * scales[:, None]
    cube.write_root_link_pose_to_sim(pose, env_ids=ids)
    cube.write_root_link_velocity_to_sim(torch.zeros(n,6,device=env.device), env_ids=ids)
    robot = env.scene['robot']
    q = torch.tensor(list(Q_RESET.values()), device=env.device).expand(n,-1)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)


def randomize_pace_dynamics(env, env_ids):
    """Sample Revo servo gains, downward effort caps, delay, and sensor-only bias."""
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    elif isinstance(env_ids, slice):
        ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)[env_ids]
    else:
        ids = env_ids.to(device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    actuator = env.scene['robot'].actuators[0]
    aids = actuator.global_ctrl_ids.long()
    names = actuator.target_names
    nominal_kp = torch.tensor([_SYSID[n]['kp'] for n in names], device=env.device)
    nominal_kd = torch.tensor([_SYSID[n]['kd'] for n in names], device=env.device)
    nominal_effort = torch.tensor([_SYSID[n]['effort_limit'] for n in names], device=env.device)
    kp_scale = .7 + .7 * torch.rand((len(ids), len(names)), device=env.device)
    kd_scale = .7 + .7 * torch.rand((len(ids), len(names)), device=env.device)
    effort_scale = .8 + .2 * torch.rand((len(ids), len(names)), device=env.device)
    model = env.sim.model
    model.actuator_gainprm[ids[:, None], aids[None, :], 0] = nominal_kp * kp_scale
    model.actuator_biasprm[ids[:, None], aids[None, :], 1] = -(nominal_kp * kp_scale)
    model.actuator_biasprm[ids[:, None], aids[None, :], 2] = -(nominal_kd * kd_scale)
    limits = nominal_effort * effort_scale
    model.actuator_forcerange[ids[:, None], aids[None, :], 0] = -limits
    model.actuator_forcerange[ids[:, None], aids[None, :], 1] = limits
    delays = torch.tensor(DELAY_PD_CHOICES, device=env.device, dtype=torch.int32)
    actuator.set_delay_pd_steps(ids, delays[torch.randint(len(delays), (len(ids),), device=env.device)])

    # Observation-only per-episode encoder bias: no encoder_bias field is set,
    # so this cannot alter action targets or the plant command.
    if not hasattr(env, '_v10_encoder_obs_bias'):
        env._v10_encoder_obs_bias = torch.zeros((env.num_envs, len(JOINTS)), device=env.device)
    magnitudes = OBS_BIAS_MIN + (OBS_BIAS_MAX - OBS_BIAS_MIN) * torch.rand(
        (len(ids), len(names)), device=env.device)
    signs = torch.where(torch.rand_like(magnitudes) < .5, -1.0, 1.0)
    env._v10_encoder_obs_bias[ids] = signs * magnitudes
    if not hasattr(env, '_v10_reset_sample_count'):
        env._v10_reset_sample_count = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    env._v10_reset_sample_count[ids] += 1

    # Preserve terminal utilization before the new episode's accumulator starts.
    if hasattr(env, '_v10_episode_util_count'):
        count = env._v10_episode_util_count[ids].clamp_min(1)
        env._v10_terminal_episode_util_rms[ids] = torch.sqrt(
            env._v10_episode_util_sq_sum[ids] / count[:, None])
        env._v10_episode_util_sq_sum[ids] = 0
        env._v10_episode_util_count[ids] = 0


def encoder_noisy_joint_pos_rel(env, asset_cfg):
    """Actor-side encoder bias that leaves the action decoder and plant unbiased."""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    bias = getattr(env, '_v10_encoder_obs_bias', None)
    if bias is None:
        bias = torch.zeros_like(asset.data.joint_pos)
    return (asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
            + bias[:, ids])


def plant_now(env):
    """GearYaw analytic law with Revo Kp, Kd, effort cap, Kt=1 (torque-domain)."""
    robot = env.scene['robot']
    aids = robot.actuators[0].global_ctrl_ids.long()
    model = env.sim.model
    kp = model.actuator_gainprm[:, aids, 0].expand(env.num_envs,-1)
    kd = -model.actuator_biasprm[:, aids, 2].expand(env.num_envs,-1)
    limit = model.actuator_forcerange[:, aids, 1].expand(env.num_envs,-1)
    return torch.cat([kp,kd,limit,torch.ones_like(kp)], -1).clone()


def make_config(num_envs=4096, seed=0, episode_seconds=20., physics_dt=.005, cube_condim=4, with_terrain=False):
    cfg = make_hand_cube_inhand_rotate_env_cfg()
    cfg.scene.num_envs = num_envs; cfg.seed = seed
    # Upstream ships a flat ground plane; training runs headless without it for
    # speed. Render-only callers can pass with_terrain=True to get the native
    # MuJoCo scene (ground + shadows) back without changing RL behavior.
    cfg.scene.terrain = TerrainEntityCfg() if with_terrain else None
    cfg.scene.sensors = ()
    cfg.scene.entities = {
        'robot': FixedEntityCfg(spec_fn=robot_spec,
            init_state=EntityCfg.InitialStateCfg(pos=MOUNT_POS, rot=MOUNT_QUAT, joint_pos=Q_RESET),
            articulation=EntityArticulationInfoCfg(actuators=(PaceSampledActuatorCfg(
                target_names_expr=tuple(JOINTS), command_field='position'),))),
        'cube': EntityCfg(spec_fn=lambda: cube_spec(cube_condim),
            init_state=EntityCfg.InitialStateCfg(pos=(.1945,.065,.095+WORLD_LIFT))) }
    cfg.commands = {}
    cfg.observations = {'actor': cfg.observations['actor']}
    cfg.actions['joint_pos'].max_command_lead = .15
    cfg.actions['joint_pos'].max_command_lead_overrides = {
        name: min(.15, .6 * _SYSID[name]['effort_limit'] / _SYSID[name]['kp'])
        for name in JOINTS
    }
    cfg.actions['joint_pos'].interpolate_decimation = False  # measured Gear task does this
    assert abs(round(.005/physics_dt)*physics_dt-.005) < 1e-12
    cfg.sim.mujoco.timestep = physics_dt; cfg.decimation = round(.05/physics_dt)
    cfg.sim.mujoco.integrator = 'implicitfast'
    cfg.sim.mujoco.iterations = 30; cfg.sim.mujoco.ls_iterations = 100
    cfg.sim.nconmax = 256; cfg.sim.njmax = 2000; cfg.sim.graph_conditional = False
    cfg.sim.nan_guard.output_dir = str(HERE/'smoke/nan_dumps')
    cfg.episode_length_s = episode_seconds
    cfg.viewer.body_name = 'left_hand_base_link'
    cfg.events = {'reset_cached': EventTermCfg(func=reset_cached, mode='reset')}
    cfg.observations['actor'].terms['joint_pos'].func = encoder_noisy_joint_pos_rel
    cfg.observations['actor'].terms['joint_pos'].params.pop('biased', None)
    # Shared upstream physical DR; LEAP-only servo law/mass estimates are replaced by Revo sysid.
    def event(name, func, mode='reset', **params):
        cfg.events[name] = EventTermCfg(func=func,mode=mode,params=params)
    event('dr_cube_com', mdp.randomize_body_ipos,
        ranges={0:(-.002,.002),1:(-.002,.002),2:(-.002,.002)}, distribution='uniform',operation='add',
        asset_cfg=SceneEntityCfg('cube',body_names=('cube',)))
    event('dr_shared_contact_friction', mdp.randomize_shared_contact_friction, friction_range=(.6,1.4),
        hand_cfg=SceneEntityCfg('robot',geom_names=('.*',)),
        cube_cfg=SceneEntityCfg('cube',geom_names=('cube_geom',)), axes=(0,))
    event('dr_cube_mass', mdp.randomize_body_mass, mass_range=(.7,1.4),distribution='uniform',operation='scale',
        asset_cfg=SceneEntityCfg('cube',body_names=('cube',)))
    event('dr_robot_link_masses', mdp.randomize_body_mass, mass_range=(.8,1.2),distribution='uniform',operation='scale',
        asset_cfg=SceneEntityCfg('robot',body_names=('.*',)))
    for name,func,ranges in [('friction',mdp.randomize_dof_frictionloss,(.5,1.8)),
                             ('damping',mdp.randomize_dof_damping,(.6,1.6)),
                             ('armature',mdp.randomize_dof_armature,(.7,1.3))]:
        event('dr_motor_'+name,func,mode='startup' if name=='armature' else 'reset',
            ranges=ranges,distribution='uniform',operation='scale',asset_cfg=SceneEntityCfg('robot',joint_names=('.*',)))
    event('dr_pace_dynamics', randomize_pace_dynamics)
    return cfg
