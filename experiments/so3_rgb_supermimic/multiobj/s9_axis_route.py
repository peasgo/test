"""Optical waypoints along either directed arc to the original SO(3) goal."""

import math

import torch

from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from so3_task import axis_angle_quat, quat_mul, relative_quat


class AxisRoute:
    """Set the next target 45 degrees ahead of the best observed progress along the arc."""

    minimum = math.radians(120.)
    lead = math.radians(45.)

    def __init__(self, arc):
        if arc not in ('short', 'long', 'long_prefix'):
            raise ValueError('Choose the short arc or a complementary arc handoff')
        self.arc = arc
        self.clear()

    def clear(self):
        self.initial = None

    def update(self, packet, fresh, goal, reset):
        if self.initial is None:
            self.initial = torch.zeros_like(goal)
            self.initial[:, 0] = 1.
            self.axis = torch.zeros_like(goal[:, 1:])
            self.total = torch.zeros_like(goal[:, 0])
            self.phase = torch.zeros_like(self.total)
            self.frontier = torch.zeros_like(self.total)
            self.started = fresh.new_zeros(len(fresh))
            self.enabled = torch.zeros_like(self.started)
            self.handed_off = torch.zeros_like(self.started)

        reset = reset.reshape(-1).bool()
        self.started[reset] = False
        self.enabled[reset] = False
        self.handed_off[reset] = False
        self.phase[reset] = 0.
        self.frontier[reset] = 0.
        pose = matrix_to_quat(rot6d_to_matrix(packet[:, 3:9]))
        fresh = fresh & torch.isfinite(pose).all(-1)
        new = fresh & ~self.started
        delta = relative_quat(pose[new], goal[new])
        sine = delta[:, 1:].norm(dim=-1)
        angle = 2. * torch.atan2(sine, delta[:, 0])
        self.initial[new] = pose[new]
        axis = delta[:, 1:] / sine[:, None].clamp_min(1.e-8)
        complementary = self.arc != 'short'
        self.axis[new] = -axis if complementary else axis
        self.total[new] = 2. * math.pi - angle if complementary else angle
        self.enabled[new] = angle >= self.minimum
        self.started |= new

        # Swing-twist projection around the initial hand-frame axis. Unwrap around
        # the previous phase so an arc can travel beyond 180 degrees.
        relative = relative_quat(self.initial, pose)
        vector = (relative[:, 1:] * self.axis).sum(-1)
        scalar = relative[:, 0]
        measured = 2. * torch.atan2(vector, scalar)
        change = torch.remainder(measured - self.phase + math.pi, 2. * math.pi) - math.pi
        reliable = (scalar.square() + vector.square() > .5) & (change.abs() <= math.radians(55.))
        self.phase += torch.where(fresh & self.enabled & ~self.handed_off & reliable, change, 0.)
        self.frontier = torch.maximum(self.frontier, self.phase)
        step = torch.minimum(self.frontier + self.lead, self.total)
        self.handed_off |= self.enabled & (step >= self.total)
        if self.arc == 'long_prefix':
            # After moving past the antipode, the remaining complementary arc
            # is the shortest route to the original goal. Require margin and a
            # current measurement near the rotation circle before handing off.
            near_circle = scalar.square() + vector.square() >= math.cos(math.radians(12.5)) ** 2
            beyond_antipode = self.phase >= self.total - math.radians(165.)
            self.handed_off |= self.enabled & fresh & reliable & near_circle & beyond_antipode
        waypoint = quat_mul(axis_angle_quat(self.axis, step), self.initial)
        return torch.where((self.enabled & ~self.handed_off)[:, None], waypoint, goal)
