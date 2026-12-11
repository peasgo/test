"""Physical features available to a training-time value baseline at the current control tick."""

import torch
from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from so3_task import geodesic_error


def contact_parameters(object_context, context, columns):
    """Object dimensions/mass/inertias/friction, finger collision friction, and actuator delay/scale."""
    pads = [i for i,k in enumerate(columns) if k.startswith('geom_friction[robot/left_') and '_collision_' in k and 'hand_base' not in k]
    if not pads:
        raise ValueError('Physical context is missing finger collision friction')
    params = torch.stack([context[:,columns.index(c)] for c in ('lag_substeps','revo.kp_scale','revo.kd_scale','revo.torque_scale')],-1)
    params = params * params.new_tensor([.1,1.,1.,1.])
    xi = object_context * object_context.new_tensor([20.,20.,20.,10.,1.,1.,1.,1.,1.,1.,1.,20.])
    return torch.cat([xi,context[:,pads].mean(1,keepdim=True),params],1)


def value_physics(state, initial, goal, hold, contact):
    """Causal rotation, twist, hand motion, tracking/episode drift and static physical setup."""
    obj = state[...,63:78]
    q = matrix_to_quat(rot6d_to_matrix(obj[...,3:9]))
    error = geodesic_error(q,goal)
    scale = obj.new_tensor([20.]*3 + [1.]*6 + [5.]*3 + [.2]*3)
    return torch.cat((obj*scale,(obj[...,:3]-initial[...,63:66])*40.,state[...,21:42]*.1,
                      state[...,:21]-initial[...,:21],(error / torch.pi)[...,None],hold[...,None]/2.,contact),-1)
