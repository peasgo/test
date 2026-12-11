"""One full-angle target after a successful physical curriculum goal, in the remaining horizon."""
import torch
from torch.nn import functional as F

from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from so3_task import axis_angle_quat, quat_mul


class CurriculumFollowup:
    def __init__(self, angle, seed):
        self.first_error = angle.clone()
        self.switch_tick = torch.full_like(angle, -1, dtype=torch.long)
        self.frames = torch.zeros_like(self.switch_tick)
        self.hits = torch.zeros_like(angle, dtype=torch.bool)
        self.drops = torch.zeros_like(self.hits)
        self.terminated = torch.zeros_like(self.hits)
        self.final_error = torch.zeros_like(angle)
        rng = torch.Generator(device=angle.device).manual_seed(seed)
        axis = F.normalize(torch.randn(len(angle), 3, device=angle.device, generator=rng), dim=1)
        self.angle = (25. + 155.*torch.rand(angle.shape, device=angle.device, generator=rng)).deg2rad()
        self.delta = axis_angle_quat(axis, self.angle)

    def record(self, tick, steps, curriculum, active, reached, drop, terminated, error):
        first = self.switch_tick < 0
        second_active = active & ~first
        self.first_error = torch.where(active & first, error, self.first_error)
        self.frames += second_active.long()
        self.hits |= second_active & reached
        self.drops |= second_active & drop
        self.terminated |= second_active & terminated
        self.final_error = torch.where(second_active, error, self.final_error)
        switch = (curriculum & active & first & reached & ~terminated) if tick + 1 < steps else torch.zeros_like(first)
        return first, switch

    def issue(self, ids, next_tick, state, task, renderer, controller, objects, cam_pos, cam_quat,
              goal, goal_code, goal6, anchor, hold, last_error, drift_origin):
        # Rendering uses a separate open-palm environment. Keep main physics, motor inputs,
        # wrist delay/availability, action exploration history and the original optical class.
        current = matrix_to_quat(rot6d_to_matrix(state[ids, task.sl.or6]))
        new_goal = quat_mul(self.delta[ids], current)
        image = renderer.render_goal_rgbd(objects.obj_idx[ids], objects.mat_idx[ids], new_goal,
                                         cam_pos[ids], cam_quat[ids], training=False, out_hw=(96, 128))
        goal_code[ids] = controller.encode_goal_rotation(image)
        goal[ids] = new_goal
        goal6[ids] = task.goal_rot6d(new_goal)
        anchor[ids] = task.anchor(state[ids], new_goal)
        if drift_origin is not None:
            drift_origin[ids] = state[ids, task.sl.oq]
        hold[ids] = 0.
        last_error[ids] = self.angle[ids]
        self.final_error[ids] = self.angle[ids]
        self.switch_tick[ids] = next_tick

    def replay_changes(self, goal, goal_code, anchor):
        ids = (self.switch_tick >= 0).nonzero().flatten()
        return dict(world=ids, first_action_tick=self.switch_tick[ids], physical_goal=goal[ids],
                    optical_goal=goal_code[ids], anchor=anchor[ids], initial_angle_rad=self.angle[ids])

    def summary(self, objects, steps, first_hits, first_drops, frames):
        issued = self.switch_tick >= 0

        def count(mask):
            selected = issued & mask
            trials = int(selected.sum())
            return dict(issued=trials, active_steps=int(self.frames[selected].sum()),
                        window_steps=int((steps-self.switch_tick[selected]).sum()), hits=int(self.hits[selected].sum()),
                        cube_fell=int(self.drops[selected].sum()), physical_termination=int(self.terminated[selected].sum()),
                        mean_initial_deg=float(self.angle[selected].mean().rad2deg()) if trials else None,
                        mean_progress_deg=float((self.angle-self.final_error)[selected].mean().rad2deg()) if trials else None)

        return dict(first_goal=dict(trials=len(objects), hits=int(first_hits.sum()), cube_fell=int(first_drops.sum()),
                                    active_steps=frames-int(self.frames.sum())),
                    second_goal=count(torch.ones_like(issued)),
                    second_goal_by_object={int(s):count(objects == s) for s in objects.unique().tolist()})
