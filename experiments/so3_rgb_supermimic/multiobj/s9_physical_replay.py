"""Bounded on-policy contact transitions for training and checking the visual world model."""

import torch


class PhysicalReplay:
    def __init__(self, folder, slots, update, initial_state, *, metadata):
        self.folder = folder
        self.slot = (update - 1) % slots
        self.meta = dict(metadata, schema='s9_physical_replay_v1', update=update)
        self.states = [initial_state.detach()]
        self.rows = []
        self.grasp_bonuses = []
        self.step_rewards = []

    def add(self, observation, action, next_state, active, done, reached, time_out, *, grasp_bonus=None, reward=None):
        # The most recent measured joints, commanded joints and delayed camera packet
        # suffice to reconstruct their histories after a physical reset.
        measured = observation[:, 189:210]
        command = observation[:, 399:420]
        optical_packet = observation[:, 442:453]
        self.add_sensors(measured, command, optical_packet, action, next_state, active, done, reached, time_out)
        if grasp_bonus is not None:
            self.grasp_bonuses.append(grasp_bonus.detach().clone())
        if reward is not None:
            self.step_rewards.append(torch.where(active, reward, 0.).detach().clone())

    def add_sensors(self, measured, command, optical_packet, action, next_state, active, done, reached, time_out):
        applied = torch.where(active[:, None], action, 0.)
        self.rows.append((torch.cat((measured, command, optical_packet), dim=-1),
                          applied.detach(), active.detach(), done.detach(), reached.detach(), time_out.detach().clone()))
        self.states.append(next_state.detach())

    def write(self, *, goal_changes=None):
        self.folder.mkdir(exist_ok=True)
        path = self.folder / f'batch_{self.slot:03d}.pt'
        columns = ('sensors', 'action', 'active', 'physics_done', 'goal_reached', 'time_out')
        data = {key: torch.stack(part).cpu() for key, part in zip(columns, zip(*self.rows), strict=True)}
        if self.grasp_bonuses:
            if len(self.grasp_bonuses) != len(self.rows):
                raise ValueError('Incomplete per-tick grasp reward trace')
            data['grasp_bonus'] = torch.stack(self.grasp_bonuses).cpu()
        data['state'] = torch.stack(self.states).cpu()
        data['meta'] = {key: value.detach().cpu() if torch.is_tensor(value) else value
                        for key, value in self.meta.items()}
        if goal_changes is not None:
            if len(self.step_rewards) != len(self.rows):
                raise ValueError('Every transition needs a reward in a continuous-goal replay')
            data['reward'] = torch.stack(self.step_rewards).cpu()
            info = data['meta']
            info['schema'] = 's9_continued_goal_transitions_v1'
            info['first_physical_goal'] = info.pop('physical_goal')
            info['first_optical_goal'] = info.pop('optical_goal')
            # Legacy readers require top-level state/meta and a single physical_goal.
            # Use a distinct envelope so supplying this file to one cannot silently mislabel it.
            data = dict(schema='s9_continued_goal_replay_v1', transitions=data,
                        second_goal={k:v.detach().cpu() for k,v in goal_changes.items()})
        elif self.step_rewards:
            raise ValueError('Per-tick continuous-goal rewards require explicit goal changes')
        temp = path.with_suffix('.partial')
        torch.save(data, temp)
        temp.replace(path)
