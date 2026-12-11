"""Differentiable effort and thumb clearance costs for the v9 actor."""

from itertools import product
import math

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
from mujoco_warp._src.collision_core import Geom
from mujoco_warp._src.collision_gjk import gjk
from mujoco_warp._src.types import GeomType


THUMB_GEOM = "robot/left_thumb_MCP_Link_collision_000_001"
PALM_GEOMS = tuple(
    f"robot/left_hand_base_link_collision_000_{piece:03d}"
    for piece in (13, 14, 15, 24)
)


@wp.func
def _clearance_mesh(
    position: wp.vec3, rotation: wp.mat33, mesh: int,
    vertex_start: wp.array(dtype=int), vertex_count: wp.array(dtype=int),
    graph_start: wp.array(dtype=int), vertices: wp.array(dtype=wp.vec3), graph: wp.array(dtype=int),
) -> Geom:
    geom = Geom()
    geom.pos = position
    geom.rot = rotation
    geom.vertadr = vertex_start[mesh]
    geom.vertnum = vertex_count[mesh]
    geom.graphadr = graph_start[mesh]
    geom.vert = vertices
    geom.graph = graph
    geom.index = -1
    return geom


@wp.kernel(enable_backward=False)
def _adjacent_finger_gap(
    pairs: wp.array(dtype=wp.vec2i), radii: wp.array(dtype=float), margin: float,
    data_ids: wp.array2d(dtype=int), vertex_start: wp.array(dtype=int), vertex_count: wp.array(dtype=int),
    graph_start: wp.array(dtype=int), vertices: wp.array(dtype=wp.vec3), graph: wp.array(dtype=int),
    positions: wp.array2d(dtype=wp.vec3), rotations: wp.array2d(dtype=wp.mat33), gap: wp.array(dtype=float),
):
    world, p = wp.tid()
    a, b = pairs[p][0], pairs[p][1]
    xyz_a, xyz_b = positions[world, a], positions[world, b]
    if wp.length(xyz_a - xyz_b) >= radii[p] + margin:
        return
    data_world = world % data_ids.shape[0]
    mesh_a = _clearance_mesh(xyz_a, rotations[world, a], data_ids[data_world, a],
                             vertex_start, vertex_count, graph_start, vertices, graph)
    mesh_b = _clearance_mesh(xyz_b, rotations[world, b], data_ids[data_world, b],
                             vertex_start, vertex_count, graph_start, vertices, graph)
    typ = int(GeomType.MESH)
    distance = gjk(1.0e-6, 48, mesh_a, mesh_b, xyz_a, xyz_b, typ, typ, margin, True)
    # Penetration depth is handled by the independent contact monitor.
    wp.atomic_min(gap, world, wp.where(distance.separated, distance.dist, 0.))


class AdjacentFingerClearance:
    """Measure near-contact distance between the index, middle and ring fingers."""

    def __init__(self, env, margin_m):
        sim = env.sim
        model, native, state = sim.mj_model, sim.wp_model, sim.wp_data
        names = [model.geom(i).name or "" for i in range(model.ngeom)]
        groups = [
            [i for i, name in enumerate(names) if name.startswith(f"robot/left_{finger}_")
             and "_collision_" in name]
            for finger in ("index", "middle", "ring")
        ]
        pairs = [(i, j) for left, right in zip(groups[:-1], groups[1:], strict=True) for i in left for j in right
                 if (model.geom_contype[i] & model.geom_conaffinity[j])
                 or (model.geom_contype[j] & model.geom_conaffinity[i])]
        if not pairs or any(model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH for pair in pairs for i in pair):
            raise ValueError("Expected convex collision meshes on index, middle and ring fingers")
        bounds = model.geom_rbound[np.array(pairs)].sum(axis=-1).astype(np.float32)
        self.margin = margin_m
        self.device = sim.wp_device
        self.gap = wp.empty(env.num_envs, dtype=float, device=self.device)
        self.distance = wp.to_torch(self.gap)
        self.dim = (env.num_envs, len(pairs))
        self.inputs = [wp.array(np.asarray(pairs, dtype=np.int32), dtype=wp.vec2i, device=self.device),
                       wp.array(bounds, dtype=float, device=self.device), margin_m,
                       native.geom_dataid, native.mesh_vertadr, native.mesh_vertnum, native.mesh_graphadr,
                       native.mesh_vert, native.mesh_graph, state.geom_xpos, state.geom_xmat, self.gap]

    def cost(self):
        self.distance.fill_(self.margin)
        wp.launch(_adjacent_finger_gap, dim=self.dim, inputs=self.inputs, device=self.device)
        return (1. - self.distance / self.margin).clamp(0., 1.).square()


class ThumbPalmClearance:
    """Interpolate distances sampled from the compiled thumb and palm meshes."""

    def __init__(self, model, joint_names, device, *, with_gradient=False):
        thumb = model.geom(THUMB_GEOM).id
        palm = [model.geom(name).id for name in PALM_GEOMS]
        if len({int(model.geom_bodyid[geom]) for geom in palm}) != 1:
            raise ValueError("The monitored palm geometry must be rigid")
        palm_body = int(model.geom_bodyid[palm[0]])
        body = int(model.geom_bodyid[thumb])
        chain = []
        while body != palm_body:
            if body == 0:
                raise ValueError("The thumb collision geometry must descend from the palm")
            first = int(model.body_jntadr[body])
            chain.extend(range(first, first + int(model.body_jntnum[body])))
            body = int(model.body_parentid[body])
        if len(chain) != 3 or any(
            not model.jnt_limited[j] or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE for j in chain
        ):
            raise ValueError("Expected three bounded thumb hinge joints")

        self.joint_columns = [joint_names.index(model.joint(j).name.removeprefix("robot/")) for j in chain]
        addresses = model.jnt_qposadr[chain]
        low, high = model.jnt_range[chain].T
        axes = [np.linspace(lo, hi, math.ceil((hi - lo) / .025) + 1) for lo, hi in zip(low, high, strict=True)]
        shape = tuple(map(len, axes))
        data = mujoco.MjData(model)
        distance = np.empty(shape, dtype=np.float32)
        for index in product(*(range(n) for n in shape)):
            data.qpos[addresses] = [axis[k] for axis, k in zip(axes, index, strict=True)]
            mujoco.mj_kinematics(model, data)
            distance[index] = min(mujoco.mj_geomDistance(model, data, thumb, geom, .005, None) for geom in palm)

        if not np.isfinite(distance).all() or distance.min() >= .0005:
            raise ValueError("Thumb clearance samples did not cover the contact region")
        self.low = torch.tensor(low, dtype=torch.float32, device=device)
        self.span = torch.tensor(high - low, dtype=torch.float32, device=device)
        self.distance = torch.as_tensor(distance, device=device)[None, None]
        if with_gradient:
            derivatives = np.gradient(distance, *(axis[1] - axis[0] for axis in axes))
            self.distance_and_gradient = torch.as_tensor(
                np.stack([distance, *derivatives]), device=device
            )[None]
        print(f"[v9] sampled thumb/palm clearance {shape}, min {distance.min() * 1000:.3f} mm", flush=True)

    def gap(self, q):
        return self._sample(self.distance, q[:, self.joint_columns])[:, 0]

    def gap_and_gradient(self, joints):
        result = self._sample(self.distance_and_gradient, joints)
        return result[:, :1], result[:, 1:]

    def _sample(self, table, joints):
        # grid_sample orders its coordinates width, height and depth.
        coord = (2 * (joints - self.low) / self.span - 1).flip(-1)
        return F.grid_sample(
            table, coord[None, :, None, None], padding_mode="border", align_corners=True
        )[0, :, :, 0, 0].T


class DelayedThumbPalmGuard:
    """Keep the delayed thumb motor target away from the palm contact surface."""

    def __init__(self, env, margin_m, *, motion_direction=None):
        actuator, = env.scene["robot"].actuators
        if actuator._control_bounds is None:
            raise ValueError("The thumb guard requires bounded native motor targets.")
        self.clearance = ThumbPalmClearance(env.sim.mj_model, actuator.target_names, env.device, with_gradient=True)
        self.columns = self.clearance.joint_columns
        self.output_columns = self.columns
        self.motion_direction = None
        if motion_direction is not None:
            names = [name for name in actuator.target_names if name.startswith("left_thumb_")]
            if motion_direction["joint_names"] != names:
                raise ValueError("The thumb guard direction does not match the hand joint order.")
            direction = np.asarray(motion_direction["direction"], dtype=float)
            if direction.shape != (len(names),) or not np.isfinite(direction).all() or not np.any(direction):
                raise ValueError("Expected a nonzero finite thumb clearance direction.")
            self.motion_direction = torch.as_tensor(direction / np.linalg.norm(direction),
                                                    device=env.device, dtype=actuator._control_bounds.dtype)
            self.output_columns = [actuator.target_names.index(name) for name in names]
            proximal = [self.output_columns.index(column) for column in self.columns]
            self.proximal_direction = self.motion_direction[proximal]
        self.bounds = actuator._control_bounds[:, self.output_columns].unbind()
        self.margin_m = margin_m
        self.original = actuator.compute
        self.interventions = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        actuator.compute = self.compute

    def compute(self, cmd):
        delayed = self.original(cmd)
        proximal_target = delayed[:, self.columns]
        predicted = torch.lerp(cmd.pos[:, self.columns], proximal_target, .28) + .015 * cmd.vel[:, self.columns]
        gap, gradient = self.clearance.gap_and_gradient(predicted)
        deficit = (self.margin_m - gap).clamp_min(0.)
        if self.motion_direction is None:
            scale = deficit / (.28 * gradient.square().sum(dim=1, keepdim=True) + 1.e-7)
            adjustment = (scale * gradient).clamp(-.035, .035)
        else:
            gain = gradient @ self.proximal_direction
            magnitude = deficit[:, 0] / (.28 * gain.clamp_min(1.e-6))
            magnitude = magnitude.clamp_max(math.radians(1.5)).masked_fill(gain <= 0, 0.)
            adjustment = magnitude[:, None] * self.motion_direction
        target = delayed[:, self.output_columns]
        corrected = (target + adjustment).clamp(*self.bounds)
        self.interventions.add_(((corrected - target).abs() > 1.e-6).any(dim=1))
        delayed[:, self.output_columns] = corrected
        return delayed


class ThumbReleaseMotorAdjustment:
    """Adjust thumb flexion during the release phase at the delayed motor output."""

    def __init__(self, env, thumb_joint, release_frames, reduction_deg, *, pip_offset_deg=0., distal_model=None):
        actuator, = env.scene["robot"].actuators
        if actuator._control_bounds is None:
            raise ValueError("The thumb release cap requires bounded native motor targets.")
        self.column = actuator.target_names.index(thumb_joint)
        lower, upper = actuator._control_bounds[:, self.column]
        phases = np.arange(len(release_frames))
        weight = np.zeros(len(phases))
        edges = np.flatnonzero(np.diff(np.r_[False, release_frames, False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start >= 35:
                approach = (phases - start - 12.) / 12.
                exit = (stop + 16. - phases) / 12.
                weight = np.maximum(weight, np.minimum(approach, exit).clip(0., 1.))
        phase_weight = torch.as_tensor(weight, dtype=upper.dtype, device=env.device)
        self.phase_caps = (upper - phase_weight * math.radians(reduction_deg)).clamp_min(lower)
        self.active_cap = upper.expand(env.num_envs).clone()
        self.pip_column = actuator.target_names.index("left_thumb_PIP_joint")
        self.pip_bounds = actuator._control_bounds[:, self.pip_column].unbind()
        self.phase_pip_offset = phase_weight * math.radians(pip_offset_deg)
        self.active_pip_offset = torch.zeros_like(self.active_cap)
        self.distal_model = distal_model
        if distal_model is not None:
            with np.load(distal_model, allow_pickle=False) as model:
                names = model["joint_names"].tolist()
                expected = [name for name in actuator.target_names if name.startswith(("left_thumb_", "left_index_"))]
                if names != expected:
                    raise ValueError("The distal clearance model does not match the hand joint order.")
                self.model_columns = [actuator.target_names.index(name) for name in names]
                self.model_mean = torch.as_tensor(model["mean"], device=env.device, dtype=upper.dtype)
                self.model_std = torch.as_tensor(model["std"], device=env.device, dtype=upper.dtype)
                self.model_left = torch.as_tensor(model["left"], device=env.device, dtype=torch.long)
                self.model_right = torch.as_tensor(model["right"], device=env.device, dtype=torch.long)
                coefficients = torch.as_tensor(model["coeff"], device=env.device, dtype=upper.dtype)
            count = len(self.model_columns)
            if (self.model_mean.shape != (count,) or self.model_std.shape != (count,)
                or self.model_left.ndim != 1 or self.model_left.shape != self.model_right.shape
                or coefficients.shape != (1+count+len(self.model_left),)
                or not torch.isfinite(coefficients).all()
                or not torch.isfinite(self.model_mean).all()
                or not (torch.isfinite(self.model_std) & (self.model_std > 0)).all()
                or not ((self.model_left >= 0) & (self.model_left < count)
                        & (self.model_right >= 0) & (self.model_right < count)).all()):
                raise ValueError("The distal clearance model parameters have an invalid layout.")
            self.model_bias = coefficients[0]
            self.model_linear = coefficients[1:1+count]
            self.model_quadratic = coefficients[1+count:]
            self.phase_weight = phase_weight
            self.active_weight = torch.zeros_like(self.active_cap)
        self.interventions = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.original = actuator.compute
        actuator.compute = self.compute

    def select(self, phase):
        self.active_cap.copy_(self.phase_caps[phase])
        self.active_pip_offset.copy_(self.phase_pip_offset[phase])
        if self.distal_model is not None:
            self.active_weight.copy_(self.phase_weight[phase])

    def compute(self, cmd):
        delayed = self.original(cmd)
        target = delayed[:, self.column]
        pip = delayed[:, self.pip_column]
        offset = self.active_pip_offset
        if self.distal_model is not None:
            columns = self.model_columns
            predicted = torch.lerp(cmd.pos[:, columns], delayed[:, columns], .28) + .015 * cmd.vel[:, columns]
            q = ((predicted - self.model_mean) / self.model_std).clamp(-4., 4.)
            products = q[:, self.model_left] * q[:, self.model_right]
            gap_mm = self.model_bias + q @ self.model_linear + products @ self.model_quadratic
            reduction = ((.55 - gap_mm) / .45).clamp(0., 1.45)
            offset = offset - self.active_weight * (math.pi / 180.) * reduction
        adjusted_pip = (pip + offset).clamp(*self.pip_bounds)
        self.interventions.add_((target > self.active_cap + 1.e-6) | ((adjusted_pip - pip).abs() > 1.e-6))
        target.copy_(torch.minimum(target, self.active_cap))
        pip.copy_(adjusted_pip)
        return delayed


def effort_cost(q, qd, command, plant, budget):
    kp, kd, limits, _ = plant.chunk(4, dim=-1)
    # Use servo demand before output clamping so saturated actions retain a gradient.
    demand = (kp * (command - q) - kd * qd).abs() / limits
    return (demand - budget).clamp_min(0).square().sum(-1)


def effort_peak_cost(q, qd, command, plant, budget):
    kp, kd, limits, _ = plant.chunk(4, dim=-1)
    # Steep C1 barrier above peak budget with bounded linear tail beyond excess=0.50.
    demand = (kp * (command - q) - kd * qd).abs() / limits
    excess = (demand - budget).clamp_min(0)
    core = excess.clamp_max(0.5)
    tail = (excess - 0.5).clamp_min(0)
    return (core.square() + 4.0 * core.pow(3) + 4.0 * tail).sum(-1)


def clearance_cost(clearance, q, next_q, margin):
    gap = clearance.gap(torch.cat(((q + next_q) * .5, next_q))).reshape(2, -1).amin(0)
    excess = ((margin - gap) / margin).clamp_min(0)
    # Linear tail bounds the slope for deep contacts and off-distribution predictions.
    return torch.where(excess <= 1, excess.square(), 2 * excess - 1)
