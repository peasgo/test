"""Causal visual motion and progress features spanning several control intervals."""

import math

import torch


HISTORY_KIND = 's9_visual_goal_motion_history_v1'
LAGS = (10, 30)
FEATURES = 3 + 11 * len(LAGS)


def rotation_error(first, second):
    trace = (first @ second.mT).diagonal(dim1=-2, dim2=-1).sum(-1)
    return ((trace - 1.) * .5).clamp(-1., 1.).acos()


class GoalMotionHistory:
    """Keep only measurements delivered to the actor, with per-world episode resets."""

    def __init__(self):
        self.packets = None

    def clear(self):
        self.packets = None

    def start(self, packet):
        n = len(packet)
        self.packets = packet.new_zeros((max(LAGS) + 1, n, 9))
        self.valid = packet.new_zeros(self.packets.shape[:2], dtype=torch.bool)
        self.age = packet.new_zeros(n, dtype=torch.long)
        self.elapsed = torch.zeros_like(self.age)
        self.stall = torch.zeros_like(self.age)
        self.seen = self.valid[0].clone()
        self.goal = packet.new_zeros(n, 4)
        self.best = packet.new_full((n,), math.pi)
        self.progress_reference = self.best.clone()
        self.cursor = 0

    def update(self, packet, fresh, goal, reset):
        from so3_rgb_task import matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix

        if self.packets is None:
            self.start(packet)
        if self.packets.shape[1] != len(packet):
            raise ValueError('Reset visual motion history before changing batch size')
        reset = reset.reshape(-1).bool()
        self.age[reset] = 0
        self.elapsed[reset] = 0
        changed = reset | ((self.goal * goal).sum(-1).abs() < 1. - 1.e-6)
        self.goal.copy_(goal)
        self.best[changed] = math.pi
        self.progress_reference[changed] = math.pi
        self.stall[changed] = 0
        self.seen[changed] = False

        fresh = fresh & torch.isfinite(packet[:, :9]).all(-1)
        identity = packet.new_tensor([1., 0., 0., 0., 1., 0.])
        current = rot6d_to_matrix(torch.where(fresh[:, None], packet[:, 3:9], identity))
        target = quat_to_matrix(goal)
        error = rotation_error(current, target)
        self.best = torch.where(fresh, torch.minimum(self.best, error), self.best)
        advanced = fresh & ((self.progress_reference - error >= math.radians(5.)) | ~self.seen)
        self.progress_reference = torch.where(advanced, error, self.progress_reference)
        self.seen |= fresh
        self.stall = torch.where(advanced, 0, (self.stall + 1).clamp_max(60))
        # A goal replacement invalidates goal-relative history, but not episode time.
        self.age[changed] = 0
        loss = torch.where(fresh, (error - self.best).clamp_min(0.) / math.pi, 0.)
        features = [self.elapsed.to(packet.dtype)[:, None] / 160.,
                    torch.where(fresh, self.stall.to(packet.dtype) / 60., 0.)[:, None], loss[:, None]]
        for lag in LAGS:
            read = (self.cursor - lag) % len(self.packets)
            past = self.packets[read]
            valid = fresh & self.valid[read] & (self.age >= lag)
            previous = rot6d_to_matrix(torch.where(valid[:, None], past[:, 3:9], identity))
            change = matrix_to_rot6d(current @ previous.mT) - identity
            progress = (rotation_error(previous, target) - error) / math.pi
            displacement = (packet[:, :3] - past[:, :3]).clamp(-2., 2.)
            summary = torch.cat((change, progress[:, None], displacement, valid[:, None]), -1)
            features.append(torch.where(valid[:, None], summary, 0.))

        self.packets[self.cursor].copy_(packet[:, :9])
        self.valid[self.cursor].copy_(fresh)
        self.cursor = (self.cursor + 1) % len(self.packets)
        self.age = (self.age + 1).clamp_max(max(LAGS))
        self.elapsed = (self.elapsed + 1).clamp_max(160)
        return torch.cat(features, -1)
