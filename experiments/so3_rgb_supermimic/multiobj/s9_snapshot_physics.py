"""Local differentiable SO(3) dynamics fitted to matched simulator branches."""

import torch

from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, rot6d_to_matrix, so3_exp
from so3_task import quat_log


def prefix_control(actions):
    ticks = torch.arange(1, actions.shape[-2] + 1, dtype=actions.dtype, device=actions.device)
    return actions.cumsum(-2) / ticks[:, None]


def state_effect(reference, state, rotation):
    """Express orientation changes in the fixed hand frame."""
    before = rot6d_to_matrix(reference[..., rotation])
    after = rot6d_to_matrix(state[..., rotation])
    delta = state - reference
    return torch.cat((delta[..., :rotation.start], quat_log(matrix_to_quat(after @ before.mT)),
                      delta[..., rotation.stop:]), dim=-1)


def apply_state_effect(reference, change, rotation):
    before = rot6d_to_matrix(reference[..., rotation])
    rotvec = change[..., rotation.start:rotation.start + 3]
    after = matrix_to_rot6d(so3_exp(rotvec) @ before)
    return torch.cat((reference[..., :rotation.start] + change[..., :rotation.start], after,
                      reference[..., rotation.stop:] + change[..., rotation.start + 3:]), dim=-1)


def regularized_response(controls, measured, ridge):
    """Fit a local response with the smaller of the two equivalent ridge systems."""
    if controls.shape[-2] > controls.shape[-1]:
        penalty = ridge * torch.eye(controls.shape[-1], dtype=controls.dtype, device=controls.device)
        return torch.linalg.solve(controls.mT @ controls + penalty, controls.mT @ measured)
    penalty = ridge * torch.eye(controls.shape[-2], dtype=controls.dtype, device=controls.device)
    dual = torch.linalg.solve(controls @ controls.mT + penalty, measured)
    return controls.mT @ dual


def action_probe_whitener(action, valid):
    """Measure move sizes along the signed action directions tested at an opening."""
    delta = action[:, 1:, 0] - action[:, :1, 0]
    delta = torch.where(valid[:, 1:, 0, None], delta, 0.)
    identity = torch.eye(delta.shape[-1], device=delta.device, dtype=delta.dtype)
    # The signed directions contribute one covariance axis per pair. Permit a
    # small move where the probes carry less information (e.g. clamped joints).
    covariance = .5 * (delta.mT @ delta) + .02**2 * identity
    root = torch.linalg.cholesky(covariance)
    return torch.linalg.solve_triangular(root, identity.expand_as(root), upper=False)


def fit_snapshot_response(action, future, rotation, ridge, *, valid=None, global_future=None):
    """Fit a causal local response at each tick. The first arm is the anchor."""
    controls = prefix_control(action - action[:, :1])[:, 1:].transpose(1, 2)
    relative = state_effect(future[:, :1], future, rotation)
    if global_future is not None:
        relative = relative - state_effect(global_future[:, :1], global_future, rotation)
    measured = relative[:, 1:].transpose(1, 2)
    if valid is not None:
        keep = valid[:, 1:].transpose(1, 2)[..., None]
        controls = torch.where(keep, controls, 0.)
        measured = torch.where(keep, measured, 0.)
    return regularized_response(controls, measured, ridge)


def quadratic_controls(controls, scale):
    return torch.cat((controls, controls.square() / scale), dim=-1)


def fit_quadratic_response(action, future, rotation, ridge, valid):
    """Fit independent curvature along joint controls from signed physical pulses."""
    controls = prefix_control(action - action[:, :1])[:, 1:].transpose(1, 2)
    keep = valid[:, 1:].transpose(1, 2)[..., None]
    controls = torch.where(keep, controls, 0.)
    scale = controls.abs().amax(-2).clamp_min(.05)
    features = quadratic_controls(controls, scale[:, :, None])
    offsets = state_effect(future[:, :1], future[:, 1:], rotation).transpose(1, 2)
    response = regularized_response(features, torch.where(keep, offsets, 0.), ridge)
    return response, scale


def control_changes(controls):
    return torch.diff(controls, dim=-2, prepend=torch.zeros_like(controls[..., :1, :]))


def step_response_design(controls):
    """Apply each learned step response from the tick when an action changed."""
    ticks = torch.arange(controls.shape[-2], device=controls.device)
    change_ticks = ticks[:, None] - ticks[None, :]
    changes = control_changes(controls)[..., change_ticks.clamp_min(0), :]
    return changes.masked_fill(change_ticks[..., None] < 0, 0.)


def fit_quadratic_step_response(action, future, rotation, ridge, valid):
    """Fit the simulator's local step response to time-varying signed controls."""
    keep = valid[:, 1:]
    controls = torch.where(keep[..., None], action[:, 1:] - action[:, :1], 0.)
    scale = controls.abs().amax((1, 2)).clamp_min(.05)
    features = quadratic_controls(controls, scale[:, None, None])
    design = step_response_design(features).flatten(-2)
    design = torch.where(keep[..., None], design, 0.).flatten(1, 2)
    offsets = state_effect(future[:, :1], future[:, 1:], rotation)
    offsets = torch.where(keep[..., None], offsets, 0.).flatten(1, 2)
    penalty = ridge * torch.eye(design.shape[-1], dtype=design.dtype, device=design.device)
    factor = torch.linalg.cholesky(design.mT @ design + penalty)
    response = torch.cholesky_solve(design.mT @ offsets, factor)
    return response.unflatten(1, (action.shape[2], features.shape[-1])), scale


def step_response_forecast(action, nominal_action, nominal_state, response, rotation, scale):
    controls = quadratic_controls(action - nominal_action, scale[:, None])
    design = step_response_design(controls).flatten(-2)
    return apply_state_effect(nominal_state, design @ response.flatten(1, 2), rotation)


def snapshot_forecast(action, nominal_action, nominal_state, response, rotation, *, global_effect=None,
                      quadratic_scale=None):
    deviation = prefix_control(action - nominal_action)
    if quadratic_scale is not None:
        deviation = quadratic_controls(deviation, quadratic_scale)
    change = (deviation.unsqueeze(-2) @ response).squeeze(-2)
    if global_effect is not None:
        change = global_effect + change
    return apply_state_effect(nominal_state, change, rotation)


class SnapshotRollout:
    """Anchor either dynamics model to the identical measured nominal trajectory."""

    def __init__(self, model, command_map, context, batch, mode):
        self.model = model
        self.command_map = command_map
        self.context = context
        self.batch = batch
        self.mode = mode
        self.global_state = batch['state']
        self.control_sum = torch.zeros_like(batch['prev_action'])
        self.timed_controls = []

    def step(self, action, tick):
        b = self.batch
        rotation = self.model.sl.or6
        if self.mode in ('local', 'quadratic', 'step_response'):
            self.control_sum = self.control_sum + action - b['nominal_action'][:, tick]
            control_mean = self.control_sum / (tick + 1)
            if self.mode != 'local':
                control_mean = quadratic_controls(control_mean, b['quadratic_scale'][:, tick])
            change = (control_mean[:, None] @ b['snapshot_response'][:, tick]).squeeze(1)
            if self.mode == 'step_response':
                deviation = action - b['nominal_action'][:, tick]
                self.timed_controls.append(quadratic_controls(deviation, b['step_response_scale']))
                changes = control_changes(torch.stack(self.timed_controls, 1)).flip(1)
                response = b['step_response'][:, :tick + 1]
                timed_change = torch.einsum('bhd,bhds->bs', changes, response)
                change = torch.where(b['step_response_valid'][:, tick, None], timed_change, change)
        elif self.mode == 'step_anchored':
            measured_previous = b['state'] if tick == 0 else b['nominal_state'][:, tick - 1]
            with torch.no_grad():
                reference, _ = self.model.step(measured_previous, b['nominal_action'][:, tick],
                                               self.context, self.command_map, bias=b['bias'])
            predicted, _ = self.model.step(self.global_state, action, self.context, self.command_map,
                                           bias=b['bias'])
            change = state_effect(reference, predicted, rotation)
        else:
            self.global_state, _ = self.model.step(self.global_state, action, self.context, self.command_map,
                                                   bias=b['bias'])
            change = state_effect(b['global_nominal_state'][:, tick], self.global_state, rotation)
        future = apply_state_effect(b['nominal_state'][:, tick], change, rotation)
        if self.mode == 'step_anchored':
            self.global_state = future
        return future, self.model.term_logit(future, self.context)
