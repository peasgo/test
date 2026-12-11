"""Training-only adapters for the existing multiobject environment and SO(3) rewards."""
from pathlib import Path
import sys

import torch

LEGACY = Path(__file__).resolve().parents[2] / "so3_rgb_supermimic"
sys.path.insert(0, str(LEGACY))
from multiobj.train_multiobj_supermimic import build_arg_parser
from so3_rgb_task import matrix_to_quat, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix
from so3_task import SO3Task, geodesic_error, quat_log, quat_mul, relative_quat

GOAL_TOL_RAD = .25
HOLD_STEPS = 2

TASK_FIELDS = ("goal_tol_rad", "hold_steps", "w_prog", "omega_clip", "w_alive", "w_align", "w_prec",
               "prec_scale", "w_reach", "w_complete", "w_ortho", "w_pos_drift", "pos_free_m",
               "w_linvel", "w_pose", "pose_tol", "w_fall", "w_act_rate")


def add_environment_profile_args(parser):
    parser.add_argument("--object-name", help="Use one named object from the configured simulation split.")
    parser.add_argument("--nominal-dynamics", action="store_true",
                        help="Fix actuator and contact parameters for a diagnostic simulation.")


def apply_environment_profile(cfg, args):
    cfg.object_name = getattr(args, "object_name", None)
    cfg.nominal_dynamics = getattr(args, "nominal_dynamics", False)
    if cfg.nominal_dynamics:
        cfg.dr_delay_steps = (0, 0)
        cfg.zero_bias_start_scale = 0.
        cfg.calibration_ramp_mean = True
        cfg.dr_pad_friction = (.8, .8)
        cfg.dr_cube_friction = (.475, .475)
        cfg.dr_cube_mass_fraction = 0.
        cfg.dr_kp_scale = cfg.dr_kd_scale = (1., 1.)
        cfg.dr_joint_friction_scale = cfg.dr_joint_damping_scale = (1., 1.)
        cfg.dr_torque_scale = (1., 1.)


def rotation_components(rotation, start_inverse, goal_axis):
    displacement = quat_log(quat_mul(rotation, start_inverse))
    toward = (displacement * goal_axis).sum(dim=-1)
    across = (displacement - toward[..., None] * goal_axis).norm(dim=-1)
    return toward, across


def goal_in_decoded_frame(goal, measured_rot6, decoded_rot6):
    # Preserve the observed correction R_goal R_measured^T at the start of imagination.
    correction = quat_to_matrix(goal) @ rot6d_to_matrix(measured_rot6).transpose(-1, -2)
    return matrix_to_quat(correction @ rot6d_to_matrix(decoded_rot6))


def reset_frame_packet(packet, initial):
    # A common right-side transform of the current and target frames preserves their relative rotation.
    x,y=packet[:,3:9].split(3,dim=-1)
    rotation=torch.stack((x,y,torch.linalg.cross(x,y,dim=-1)),-1)
    result=packet.clone()
    result[:,3:9]=matrix_to_rot6d(rotation @ quat_to_matrix(initial).mT)
    return result


def label(raw, initial_q):
    relative = relative_quat(initial_q, raw[..., 66:70])
    return torch.cat((raw[..., :42], raw[..., 63:66], raw[..., 70:76],
                      matrix_to_rot6d(quat_to_matrix(relative))), dim=-1)


def reward_state(state):
    q, qd, pos, vel, ang, rot = state.split([21, 21, 3, 3, 3, 6], dim=-1)
    # reward_rates reads q, p, orientation and velocity. Its torque-work input is supplied separately.
    return torch.cat((q, qd, torch.zeros_like(q), pos, matrix_to_quat(rot6d_to_matrix(rot)), vel, ang), dim=-1)


class TaskReward:
    def __init__(self, neutral, base_p, base_q, dt, args):
        self.task = SO3Task(21, neutral, base_p, base_q, dt, **{k: getattr(args, k) for k in TASK_FIELDS})
        self.dt = dt
        self.drop_cost = args.term_drop_penalty
        self.time_cost = args.w_time_pen
        self.pre_cost = args.w_pre_tanh

    def __call__(self, before, after, info, goal, hold, action, prev_action, pre, drop):
        rates, next_hold, reached, _ = self.task.reward_rates(
            reward_state(before), reward_state(after), info, goal, hold, torch.zeros_like(hold),
            a_cur=action, a_prev=prev_action)
        rate = sum(rates.values()) + self.time_cost - self.drop_cost * drop
        return rate * self.dt - self.pre_cost * pre.square().mean(-1), next_hold, reached


@torch.no_grad()
def paired_value_labels(batch, reward_fn):
    """Rescore the same measured transitions for the second goal image, retaining goal-independent costs."""
    before,after=batch["state"],batch["target"]
    b,length=before.shape[:2]
    actions=batch["action"].flatten(0,1)
    previous=batch["prop"][...,-21:].flatten(0,1)
    pre=actions.clamp(-.9999,.9999).atanh()
    drop=batch["drop"]
    info=batch["info"][:,None].expand(-1,length,-1).flatten(0,1)
    other=batch["other_goal_q"]
    after_q=matrix_to_quat(rot6d_to_matrix(after[...,-6:]))
    within=geodesic_error(after_q,other[:,None])<=reward_fn.task.goal_tol_rad
    holds=[torch.zeros_like(batch["hold"])]
    for tick in range(length-1):
        continuing=within[:,tick] & ~batch["done"][:,tick]
        holds.append(torch.where(continuing,(holds[-1]+1).clamp_max(reward_fn.task.hold_steps),0.))
    def rescore(goal,hold):
        goal=goal[:,None].expand(-1,length,-1).flatten(0,1)
        value,_,hit=reward_fn(before.flatten(0,1),after.flatten(0,1),info,goal,hold.flatten(),
                              actions,previous,pre,drop.float().flatten())
        return value.reshape(b,length),hit.reshape(b,length)
    original,_=rescore(batch["goal_q"],batch["hold_sequence"])
    alternative,reached=rescore(other,torch.stack(holds,1))
    reached &= ~drop & (~batch["done"] | batch["reached"])
    return dict(reward=torch.cat((batch["reward"],batch["reward"]+alternative-original)),
                drop=drop.repeat(2,1),reached=torch.cat((batch["reached"],reached)),
                done=torch.cat((batch["done"],batch["done"]|reached)))


class ServoReward:
    """Training-only S9 motor costs evaluated from the shared decoder's joint predictions."""
    def __init__(self, task, term, cfg, scale):
        self.task,self.scale=task,scale
        self.alpha=term._ema_alpha
        self.delta_min,self.delta_max=term._delta_min,term._delta_max
        self.lead=term._max_lead
        self.effort_weight,self.effort_budget=cfg.effort_weight,cfg.effort_budget
        self.peak_weight,self.peak_budget=cfg.effort_peak_weight,cfg.effort_peak_budget

    def command(self, old, filtered, action, q, context):
        bias,lower,upper,_=context.split([21,21,21,84],dim=-1)
        filtered=torch.lerp(filtered,action.clamp(-1,1),self.alpha)
        command=old+self.delta_min+.5*(filtered+1)*(self.delta_max-self.delta_min)
        if self.lead is not None:
            measured=q+bias
            command=measured+(command-measured).clamp(-self.lead,self.lead)
        return command.clamp(lower,upper),filtered

    def rate(self, before, after, command, context):
        from finetune_safety import effort_cost,effort_peak_cost
        bias,_,_,plant=context.split([21,21,21,84],dim=-1)
        physical_command=command-bias
        # The first 42 components in both state layouts are q and qdot.
        work=self.task.torque_work_rate_with_bias(after,command,plant,bias)
        q,qd=before[:,:21],before[:,21:42]
        q2,qd2=after[:,:21],after[:,21:42]
        effort=torch.maximum(effort_cost(q,qd,physical_command,plant,self.effort_budget),
                             effort_cost(q2,qd2,physical_command,plant,self.effort_budget))
        peak=torch.stack([effort_peak_cost(p,v,physical_command,plant,self.peak_budget)
                          for p,v in ((q,qd),((q+q2)/2,(qd+qd2)/2),(q2,qd2))]).amax(0)
        return self.scale*(work-self.effort_weight*effort-self.peak_weight*peak)
