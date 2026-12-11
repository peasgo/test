"""Fingertip motion proposals from encoder angles and fixed hand geometry."""

from pathlib import Path

import mujoco
import numpy as np


PALM_REFERENCE_M = np.array([.042, 0., .098])
AXES = np.eye(3)
ROTATION_STEP_RAD = .04
RADIAL_FEEDBACK = .5
DAMPING_M = .02
PRELOAD_RADIUS_M = .036
PRELOAD_TANGENT_DELAYS = (0, 6)
PRELOAD_ACTION_L2 = 1.5


class FingertipKinematics:
    def __init__(self, model_path: Path, joint_names):
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        self.tip_sites = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"left_finger{i}_tip")
                          for i in range(1, 6)]
        self.finger_segments = [
            tuple(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"left_{digit}_{joint}_Link")
                  for joint in ("PIP", "DIP"))
            for digit in ("index", "middle", "ring", "little")
        ]
        body_ids = [body for pair in self.finger_segments for body in pair]
        if len(joint_ids) != 21 or len(set(joint_ids)) != 21 or min(joint_ids + self.tip_sites + body_ids) < 0:
            raise ValueError("The Revo3 model must contain all 21 joints and the designated hand sites and bodies")
        self.position_ids = self.model.jnt_qposadr[joint_ids]
        self.velocity_ids = self.model.jnt_dofadr[joint_ids]
        self.lower, self.upper = self.model.jnt_range[joint_ids].T

    def geometry(self, encoder_angles, proximal=False):
        if encoder_angles.shape != (21,) or not np.isfinite(encoder_angles).all():
            raise ValueError("Fingertip kinematics requires one finite 21-joint encoder observation")
        self.data.qpos[self.position_ids] = encoder_angles
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        points = [self.data.site_xpos[site].copy() for site in self.tip_sites]
        jacobians = []
        for i, site in enumerate(self.tip_sites):
            jacobian = np.zeros((3, self.model.nv))
            if proximal and i > 0:
                pip, dip = self.finger_segments[i - 1]
                point = .5 * (self.data.xpos[pip] + self.data.xpos[dip])
                points[i] = point
                mujoco.mj_jac(self.model, self.data, jacobian, None, point, pip)
            else:
                mujoco.mj_jacSite(self.model, self.data, jacobian, None, site)
            jacobians.append(jacobian[:, self.velocity_ids])
        return np.stack(points), np.stack(jacobians)

    def increment_direction(self, q, axis, proximal, target_radius, delta_limit, regularizer):
        tips, jacobian = self.geometry(q, proximal)
        lever = tips - PALM_REFERENCE_M
        radii = np.linalg.norm(lever, axis=-1)
        radial = lever / radii[:, None].clip(min=1e-6)
        tangent = ROTATION_STEP_RAD * np.cross(axis, lever)
        radial_return = RADIAL_FEEDBACK * (target_radius - radii)[:, None] * radial
        J = jacobian.reshape(15, 21)
        dq = np.linalg.solve(J.T @ J + regularizer, J.T @ (tangent + radial_return).ravel())
        command = dq / delta_limit
        norm = np.linalg.norm(command)
        if norm <= 1e-12:
            return np.zeros(21)
        return command / norm

    def matched_arcs(self, public_angles, control, amplitude, delta_limit):
        """Construct signed arcs entirely in a static model initialized from public q."""
        if public_angles.shape != (len(control), 21) or control.shape[1:] != (6, 20, 21):
            raise ValueError("Expected [B, 21] encoder angles and [B, 6, 20, 21] matched controls")
        delta_limit = np.asarray(delta_limit, dtype=np.float64).reshape(-1)
        if delta_limit.size not in (1, 21) or not np.isfinite(delta_limit).all() or (delta_limit <= 0.).any():
            raise ValueError("The incremental controller must have a finite positive joint step scale")
        control_cpu = control.detach().cpu().double().numpy().copy()
        q_cpu = public_angles.detach().cpu().double().numpy()
        directed = np.empty((len(control), 6, 2, 20, 21))
        regularizer = DAMPING_M ** 2 * np.eye(21)
        for index, angles in enumerate(q_cpu):
            for direction, wave in enumerate(control_cpu[index]):
                axis, proximal = AXES[direction // 2], direction % 2 == 1
                tips, _ = self.geometry(angles, proximal)
                radii_at_start = np.linalg.norm(tips - PALM_REFERENCE_M, axis=-1)
                virtual = np.repeat(angles[None], 2, axis=0)
                for step, control_command in enumerate(wave):
                    unit = np.stack([self.increment_direction(q, sign * axis, proximal, radii_at_start,
                                                             delta_limit, regularizer)
                                     for q, sign in zip(virtual, (1., -1.), strict=True)])
                    if not np.all(np.linalg.norm(unit, axis=-1) > 0.):
                        raise ValueError("A requested fingertip rotation has no feasible local joint direction")
                    energy = np.linalg.norm(control_command)
                    matched = min(energy, amplitude / np.max(np.abs(unit)))
                    if energy > 0.:
                        wave[step] *= matched / energy
                    directions = unit * matched
                    directed[index, direction, :, step] = directions
                    virtual = np.clip(virtual + directions * delta_limit, self.lower, self.upper)
        return control.new_tensor(control_cpu), control.new_tensor(directed)

    def matched_preload_arcs(self, public_angles, amplitude, delta_limit):
        """Compare signed distal arcs with a matching distal arc plus shell preload."""
        if public_angles.ndim != 2 or public_angles.shape[1] != 21:
            raise ValueError("Expected [B, 21] encoder angles")
        delta_limit = np.asarray(delta_limit, dtype=np.float64).reshape(-1)
        if delta_limit.size not in (1, 21) or not np.isfinite(delta_limit).all() or (delta_limit <= 0.).any():
            raise ValueError("The incremental controller must have a finite positive joint step scale")
        observations = public_angles.detach().cpu().double().numpy()
        actions = np.empty((len(observations), 6, 2, 2, 20, 21))
        regularizer = DAMPING_M ** 2 * np.eye(21)
        for sample, initial in enumerate(observations):
            points, _ = self.geometry(initial)
            starting_radii = np.linalg.norm(points - PALM_REFERENCE_M, axis=-1)
            inward_radii = np.minimum(starting_radii, PRELOAD_RADIUS_M)
            for direction in range(6):
                axis = AXES[direction // 2]
                delay = PRELOAD_TANGENT_DELAYS[direction % 2]
                virtual = np.tile(initial, (2, 2, 1))
                for step in range(20):
                    vectors = []
                    for arm, radii, pauses in ((0, starting_radii, False), (1, inward_radii, step < delay)):
                        angular_axis = np.zeros(3) if pauses else axis
                        for sign_index, sign in enumerate((1., -1.)):
                            q = virtual[arm, sign_index]
                            vectors.append(self.increment_direction(q, sign * angular_axis, False, radii,
                                                                     delta_limit, regularizer))
                    unit = np.stack(vectors).reshape(2, 2, 21)
                    if not np.all(np.linalg.norm(unit, axis=-1) > 0.):
                        pair = np.zeros((2, 2, 21))
                    else:
                        budget = min(PRELOAD_ACTION_L2, amplitude / np.max(np.abs(unit)))
                        pair = unit * budget
                    actions[sample, direction, :, :, step] = pair
                    virtual = np.clip(virtual + pair * delta_limit, self.lower, self.upper)
        return public_angles.new_tensor(actions[:, :, 0]), public_angles.new_tensor(actions[:, :, 1])
