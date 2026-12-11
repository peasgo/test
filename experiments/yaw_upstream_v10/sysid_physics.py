"""PACE dynamics overlay on the retained collision plant, with sampled PD.

The 0.1 ms contact integrator is retained. PD is sampled every 5 ms and the
position/velocity/feedforward command bus samples a per-environment delay of
10, 15, 20, or 25 ms at reset. The native
position-actuator gains remain available to the original DR/context readers.
At every physics step an inverse position command cancels the native PD terms
and requests the held sampled torque. With implicitfast this cancellation is
exact at force evaluation; its native -kd velocity Jacobian is still implicit,
so the integration is an approximation to a pure motor holding constant torque.
This is a cross-simulator transfer, not a reproduction of the Newton fit.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp
from mjlab.actuator.xml_actuator import XmlActuator, XmlActuatorCfg

BASE = Path(__file__).resolve().parent
ASSETS = BASE / "assets"
PLANT = BASE
ORIGINAL_XML = BASE / "left_robot.xml"
SYSID_PATH = ASSETS / "revo3_pace_sysid.json"
SYSID = json.loads(SYSID_PATH.read_text())
JOINTS = SYSID["parameters"]["joints"]
SOURCE_XML_TIMESTEP = 0.0001
PD_PERIOD = float(SYSID["model_assumptions"]["pd_update_period_s"])
COMMAND_DELAY = float(SYSID["model_assumptions"]["command_delay_s"])
assert PD_PERIOD == 0.005 and COMMAND_DELAY == 0.015
DELAY_PD_STEPS = round(COMMAND_DELAY / PD_PERIOD)
DELAY_PD_CHOICES = (2, 3, 4, 5)  # 10, 15, 20, 25 ms in 5 ms PD periods.
MAX_RING_SIZE = max(DELAY_PD_CHOICES) + 1
SOURCE_COMMIT = "b9cf4d981da0023d24961d68d3a045d1e9eac4b2"
LIMITATION = (
    "MuJoCo implicitfast retains the native actuator -kd velocity Jacobian. "
    "Inverse-command compensation gives the held torque at force evaluation, "
    "but integration is not identical to an explicit motor holding torque. "
    "The v10 runtime physics step is configurable (5ms by default; 1ms tested), "
    "the PD sample period is 5ms, and reset samples command delay from 10-25ms. "
    "The source Newton fit used 2.5ms physics substeps."
)


def robot_spec():
    """Change only the 21 mirrored left-hand dynamics and actuator limits/gains."""
    spec = mujoco.MjSpec.from_file(str(ORIGINAL_XML))
    actuators = {a.target: a for a in spec.actuators}
    for name, p in JOINTS.items():
        joint = spec.joint(name)
        assert joint is not None, name
        joint.armature = p["armature"]
        joint.frictionloss = p["friction"]
        # MuJoCo 3.16 exposes the viscous polynomial as a three-element field.
        joint.damping[:] = (p["viscous_damping"], 0.0, 0.0)
        actuator = actuators[name]
        actuator.gainprm[0] = p["kp"]
        actuator.biasprm[1] = -p["kp"]
        actuator.biasprm[2] = -p["kd"]
        actuator.forcelimited = 1
        actuator.forcerange[:] = (-p["effort_limit"], p["effort_limit"])
        # ctrl is an inverse command, not a joint angle. Joint range remains.
        actuator.ctrllimited = 0
    return spec


def audit_model(model):
    """Assert all six fitted quantities on a standalone or robot/-prefixed model."""
    result = {}
    for name, expected in JOINTS.items():
        qualified = next((n for n in ("robot/" + name, name)
                          if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0), None)
        assert qualified is not None, name
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, qualified)
        dof = int(model.jnt_dofadr[jid])
        aids = np.flatnonzero(model.actuator_trnid[:, 0] == jid)
        assert len(aids) == 1, (name, aids.tolist())
        aid = int(aids[0])
        actual = dict(kp=float(model.actuator_gainprm[aid, 0]),
                      kd=float(-model.actuator_biasprm[aid, 2]),
                      armature=float(model.dof_armature[dof]),
                      friction=float(model.dof_frictionloss[dof]),
                      viscous_damping=float(model.dof_damping[dof]),
                      effort_limit=float(model.actuator_forcerange[aid, 1]))
        for field, value in expected.items():
            assert np.isclose(actual[field], value, rtol=1e-10, atol=1e-12), (name, field, actual[field], value)
        assert np.isclose(model.actuator_biasprm[aid, 1], -expected["kp"])
        assert np.allclose(model.actuator_forcerange[aid], [-expected["effort_limit"], expected["effort_limit"]])
        assert bool(model.actuator_forcelimited[aid])
        assert not bool(model.actuator_ctrllimited[aid]), name
        assert np.allclose(model.actuator_gear[aid], [1, 0, 0, 0, 0, 0])
        result[name] = actual
    return dict(passed=True, joint_count=len(result), joints=result,
                pd_period_s=PD_PERIOD, command_delay_s=COMMAND_DELAY,
                source_xml_timestep_s=SOURCE_XML_TIMESTEP, numerical_transfer_limitation=LIMITATION)


def max_lead_by_joint():
    """Temporary sysid-derived command-lead caps, ordered by the actuator targets."""
    return {
        name: min(0.15, 0.6 * float(params["effort_limit"]) / float(params["kp"]))
        for name, params in JOINTS.items()
    }


@wp.kernel
def _sampled_pd_kernel(
    target: wp.array2d(dtype=wp.float32),
    target_vel: wp.array2d(dtype=wp.float32),
    target_effort: wp.array2d(dtype=wp.float32),
    q: wp.array2d(dtype=wp.float32),
    qd: wp.array2d(dtype=wp.float32),
    gain: wp.array3d(dtype=wp.float32),
    bias: wp.array3d(dtype=wp.float32),
    force: wp.array3d(dtype=wp.float32),
    ctrl_ids: wp.array(dtype=wp.int32),
    phase: wp.array2d(dtype=wp.int32),
    q_history: wp.array3d(dtype=wp.float32),
    qd_history: wp.array3d(dtype=wp.float32),
    effort_history: wp.array3d(dtype=wp.float32),
    held_torque: wp.array2d(dtype=wp.float32),
    output: wp.array2d(dtype=wp.float32),
    delay_pd_steps: wp.array(dtype=wp.int32),
    period_steps: int,
    max_ring_size: int,
):
    env, joint = wp.tid()
    count = phase[env, joint]
    aid = ctrl_ids[joint]
    # Shared fields can have world dimension one before startup DR expands them.
    kp = gain[env % gain.shape[0], aid, 0]
    b1 = bias[env % bias.shape[0], aid, 1]
    b2 = bias[env % bias.shape[0], aid, 2]
    ring_size = delay_pd_steps[env] + 1
    if count == 0:
        # Empty delay history holds the reset pose, never stale previous targets.
        for i in range(max_ring_size):
            q_history[env, joint, i] = q[env, joint]
            qd_history[env, joint, i] = 0.0
            effort_history[env, joint, i] = 0.0
        held_torque[env, joint] = 0.0
    if count % period_steps == 0:
        slot = (count / period_steps) % ring_size
        q_history[env, joint, slot] = target[env, joint]
        qd_history[env, joint, slot] = target_vel[env, joint]
        effort_history[env, joint, slot] = target_effort[env, joint]
        delayed = (slot + 1) % ring_size
        tau = kp * (q_history[env, joint, delayed] - q[env, joint])
        tau += -b2 * (qd_history[env, joint, delayed] - qd[env, joint])
        tau += effort_history[env, joint, delayed]
        lower = force[env % force.shape[0], aid, 0]
        upper = force[env % force.shape[0], aid, 1]
        held_torque[env, joint] = wp.clamp(tau, lower, upper)
    output[env, joint] = (held_torque[env, joint] - b1 * q[env, joint] - b2 * qd[env, joint]) / kp


@dataclass(kw_only=True)
class PaceSampledActuatorCfg(XmlActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return PaceSampledActuator(self, entity, target_ids, target_names)


class PaceSampledActuator(XmlActuator):
    """One fused Warp kernel per physics step; no host counters or GPU sync."""
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.physics_dt = float(mj_model.opt.timestep)
        self.period_steps = round(PD_PERIOD / self.physics_dt)
        assert self.period_steps >= 1 and np.isclose(
            self.period_steps * self.physics_dt, PD_PERIOD, rtol=0, atol=1e-12)
        self._model = model
        self._wp_device = wp.get_device(device)
        shape = (data.nworld, len(self.target_names))
        self._phase = torch.zeros(shape, dtype=torch.int32, device=device)
        self._delay_pd_steps = torch.full(
            (data.nworld,), DELAY_PD_STEPS, dtype=torch.int32, device=device
        )
        self._held = torch.zeros(shape, dtype=torch.float32, device=device)
        self._output = torch.zeros_like(self._held)
        self._history = [torch.zeros((*shape, MAX_RING_SIZE), dtype=torch.float32, device=device) for _ in range(3)]
        self._ids = self.global_ctrl_ids.to(dtype=torch.int32)
        self._phase_wp = wp.from_torch(self._phase)
        self._held_wp = wp.from_torch(self._held)
        self._output_wp = wp.from_torch(self._output)
        self._history_wp = [wp.from_torch(h) for h in self._history]
        self._ids_wp = wp.from_torch(self._ids)
        self._delay_wp = wp.from_torch(self._delay_pd_steps)

    @property
    def delay_ms(self):
        return self._delay_pd_steps.to(torch.float32) * (PD_PERIOD * 1000.0)

    def set_delay_pd_steps(self, env_ids, values):
        """Set episode-level delay per world; values are counts of 5 ms PD periods."""
        self._delay_pd_steps[env_ids] = values.to(device=self._delay_pd_steps.device, dtype=torch.int32)

    def compute(self, cmd):
        # ModelBridge cache is invalidated when DR expands a model field. Resolve
        # current arrays here, so gains are those seen by physics and SimReader.
        stream = wp.stream_from_torch(torch.cuda.current_stream(self._phase.device)) if self._phase.is_cuda else None
        wp.launch(_sampled_pd_kernel, dim=self._phase.shape, inputs=[
            wp.from_torch(cmd.position_target), wp.from_torch(cmd.velocity_target),
            wp.from_torch(cmd.effort_target), wp.from_torch(cmd.pos), wp.from_torch(cmd.vel),
            # mjwarp uses array2d[vec10f]/array2d[vec2f] for these fields.
            # The bridge's tensor is a zero-copy scalar view with the vector
            # components exposed as its third dimension; preserve that shape.
            wp.from_torch(self._model.actuator_gainprm._tensor),
            wp.from_torch(self._model.actuator_biasprm._tensor),
            wp.from_torch(self._model.actuator_forcerange._tensor), self._ids_wp, self._phase_wp,
            *self._history_wp, self._held_wp, self._output_wp, self._delay_wp,
            self.period_steps, MAX_RING_SIZE,
        ], device=self._wp_device, stream=stream)
        return self._output

    def update(self, dt):
        # reset()/forward() also call compute(), without advancing physics.
        # Advance the PD clock only after a real integration step, so such
        # control writes neither consume delay nor shift the first PD sample.
        assert abs(dt - self.physics_dt) < 1e-12
        self._phase.add_(1)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if not hasattr(self, "_phase"):
            return
        ids = slice(None) if env_ids is None else env_ids
        self._phase[ids] = 0
        self._held[ids] = 0
        self._output[ids] = 0
        # The first compute initializes these slots from the actual reset pose.
        for history in self._history:
            history[ids] = 0


def apply_actuator_config(entity_cfg):
    """Install both model overlay and controller on the isolated robot entity."""
    entity_cfg.spec_fn = robot_spec
    assert set(JOINTS) == set(json.loads((PLANT / "bindings.json").read_text())["action_joints"])
    entity_cfg.articulation.actuators = (PaceSampledActuatorCfg(target_names_expr=tuple(JOINTS), command_field="position"),)
    return entity_cfg


def provenance():
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    paths = [SYSID_PATH, *sorted(ASSETS.glob("*.urdf"))]
    return dict(sysid_source_repository="https://github.com/ENDLESS0321/tron2_revo3_description",
                sysid_source_branch="feat/revo3-pace-sysid", sysid_source_commit=SOURCE_COMMIT,
                sysid_profile=SYSID["parameters"]["name"], parameter_provenance="mirrored_right_prior", left_device_measured=False, sysid_asset_hashes={str(p): sha(p) for p in paths},
                original_collision_plant_sha256=sha(ORIGINAL_XML),
                model_sha256=hashlib.sha256(robot_spec().to_xml().encode()).hexdigest(),
                sysid_joint_count=len(JOINTS), pd_period_s=PD_PERIOD, command_delay_s=COMMAND_DELAY,
                command_delay_choices_ms=[1000 * PD_PERIOD * d for d in DELAY_PD_CHOICES],
                source_xml_timestep_s=SOURCE_XML_TIMESTEP, runtime_physics_dt_s="configurable; 0.005 default",
                sysid_controller="delayed_sampled_PD_inverse_position_command",
                numerical_transfer_limitation=LIMITATION,
                geometry_revision="left_fixedbase_cradle_true_left_geometry")


if __name__ == "__main__":
    spec = robot_spec()
    audit = audit_model(spec.compile())
    (ASSETS / "fixed_robot_sysid.xml").write_text(spec.to_xml())
    (BASE / "sysid_model_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (BASE / "sysid_provenance.json").write_text(json.dumps(provenance(), indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "joints"}, indent=2))
