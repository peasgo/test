"""Restore the live contact and visual history before collecting each PPO continuation."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch


_source = Path(__file__).resolve().parents[1] / 'runs/fixed24_policy90/late_visual_dynamics_snapshot/snapshot_adapter.py'
_spec = spec_from_file_location('s9_fixed24_contact_snapshot', _source)
_adapter = module_from_spec(_spec)
_spec.loader.exec_module(_adapter)


def runtime_roots(sensor):
    if sensor is None:
        return []
    roots = [vars(sensor)]
    for name in ('hybrid', 'replay'):
        child = getattr(sensor, name, None)
        if child is not None:
            roots.append(vars(child))
    return roots


class ContactSnapshot:
    """One canonical prefix per training update. Exploration RNGs belong to the separate arms."""

    def __init__(self):
        self.saved = None

    @torch.inference_mode()
    def capture(self, env_data, controller, sensor, grip, stream, resume):
        env, vec, layout, rec, _, _, extrinsics, objects, _ = env_data
        self.resume = resume
        self.prefix = (stream.opening, list(stream.rows), list(stream.rewards), list(stream.active))
        roots = runtime_roots(sensor)
        if grip is not None:
            roots.append(vars(grip))
        camera_anchor = getattr(controller, 'camera_anchor', None)
        if camera_anchor is not None:
            roots.append(vars(camera_anchor))
        goal_motion_history = getattr(controller, 'goal_motion_history', None)
        self.motion_state = None
        if goal_motion_history is not None:
            history_fields = vars(goal_motion_history)
            roots.append(history_fields)
            self.motion_state = (goal_motion_history.cursor,
                                 {key: value.clone() for key, value in history_fields.items() if torch.is_tensor(value)})
        reset_encoder_bias = getattr(controller, 'reset_encoder_bias', None)
        self.reset_bias = None
        if reset_encoder_bias is not None:
            roots.append(vars(reset_encoder_bias))
            self.reset_bias = reset_encoder_bias.offset.clone()
        proximity = getattr(controller, 'contact_geometry', None)
        self.contact_bias = None
        if proximity is not None:
            roots.append(vars(proximity.bias))
            self.contact_bias = proximity.bias.offset.clone()
        state = dict(continuation=resume, mutable_sensors=roots)
        self.saved = _adapter.Fixed24Snapshot(env, vec, layout, rec, objects, extrinsics, controller, state)
        self.optical_history = {name: getattr(controller, name).clone() for name in ('queue', 'available', 'last', 'age')}
        replay = getattr(sensor, 'replay', sensor)
        rng = getattr(replay, 'rng', None)
        self.wrist_rng = rng.get_state().clone() if isinstance(rng, torch.Generator) else None

    @torch.inference_mode()
    def restore(self, controller, sensor, stream):
        self.saved.restore()
        replay = getattr(sensor, 'replay', sensor)
        if any(not torch.equal(getattr(controller, name), saved) for name, saved in self.optical_history.items()):
            raise RuntimeError('Contact snapshot did not restore the optical history')
        if self.motion_state is not None:
            cursor, tensors = self.motion_state
            history = controller.goal_motion_history
            if history.cursor != cursor or any(not torch.equal(getattr(history, key), saved)
                                              for key, saved in tensors.items()):
                raise RuntimeError('Contact snapshot did not restore visual motion and progress history')
        if self.reset_bias is not None and not torch.equal(controller.reset_encoder_bias.offset, self.reset_bias):
            raise RuntimeError('Contact snapshot did not restore the episode encoder calibration')
        if self.contact_bias is not None and not torch.equal(controller.contact_geometry.bias.offset, self.contact_bias):
            raise RuntimeError('Contact snapshot did not restore the geometric proximity calibration')
        if self.wrist_rng is not None and not torch.equal(replay.rng.get_state(), self.wrist_rng):
            raise RuntimeError('Contact snapshot did not restore the wrist capture stream')
        opening, rows, reward, active = self.prefix
        stream.opening, stream.rows, stream.rewards, stream.active = opening, list(rows), list(reward), list(active)
        return self.resume
