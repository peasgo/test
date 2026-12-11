"""Optimize a one-time visual route on physical returns from one shared contact state."""

import torch
from torch import nn

from s9_contact_snapshot import ContactSnapshot
from s9_group_ppo import PairedEpisode, branch_matches


class RouteEpisode(PairedEpisode):
    def __init__(self, head, route, snapshot):
        self.head = head
        self.route = route
        self.branch_tick = head.start_tick
        self.contact_snapshot = snapshot
        self.opening = self.branch = self.outcomes = None
        self.selection = self.input = None
        self.rows, self.rewards, self.active = [], [], []
        self.changed = 0.

    def record_branch(self, state, proprioception, optical, contacts, hold, active):
        super().record_branch(state, proprioception, optical, contacts, hold, active)
        self.selection = active & self.head.eligible(optical)
        self.input = optical[self.selection]

    def act(self, controller, obs, reset, active, remaining, tick):
        mean = controller.action_logits(obs)
        if tick == 0:
            self.opening['first_optical_observation'] = obs.detach().cpu().clone()
        if self.route and self.branch_tick <= tick < self.branch_tick + self.head.route_ticks:
            ids = (self.selection & active).nonzero(as_tuple=True)[0]
            route = ids.new_full(ids.shape, self.route)
            if len(ids):
                offset = self.head.route_offset(controller, obs[ids], route, mean[ids])
                self.changed += offset.square().sum().item()
                mean[ids] = torch.where(offset == 0, mean[ids], mean[ids] + offset)
        return mean.tanh()

    def batch(self):
        if self.selection is not None:
            total = torch.stack(self.rewards[self.branch_tick:]).sum(0)
            return total[self.selection]


@torch.no_grad()
def collect_routes(args, collect, controller, env_data, renderer, task, update, wrist_sensor, sim):
    head = controller.synergy_head
    snapshot = ContactSnapshot()
    streams, returns, episodes = [], [], []
    for route in range(head.net[-1].out_features):
        stream = RouteEpisode(head, route, snapshot)
        scores, stats = next(collect(args, controller, None, env_data, renderer, task, update, None,
                                     wrist_sensor, sim, decision_policy=stream))
        streams.append(stream)
        episodes.append(stats)
        if scores is None or not len(scores):
            if route != 0:
                raise RuntimeError('The restored route branch lost the live visual decision')
            return None, dict(stats, route_matched_starts=0, route_eligible_starts=0)
        returns.append(scores)

    nominal = streams[0]
    opening = torch.ones(args.worlds, dtype=torch.bool)
    for stream in streams[1:]:
        for name, reference in nominal.opening.items():
            opening &= (reference == stream.opening[name]).reshape(args.worlds, -1).all(-1)
        if not torch.equal(nominal.selection, stream.selection) or not torch.equal(nominal.input, stream.input):
            raise RuntimeError('Matched visual routes did not restore the decision input')
    matched = branch_matches(opening, [stream.branch for stream in streams])
    if not torch.equal(matched, nominal.branch[-1]):
        raise RuntimeError('Matched visual routes did not restore every live contact start')
    scores = torch.stack(returns, dim=-1)
    hits, drops = torch.stack([stream.outcomes for stream in streams]).unbind(dim=1)
    eligible = nominal.selection.cpu()
    baseline = hits[0, eligible]
    stats = dict(episodes[0], route_matched_starts=int(matched.sum()), route_eligible_starts=int(eligible.sum()),
                 route_frames=[item['frames'] for item in episodes],
                 route_shared_prefix_frames=snapshot.resume['frames'],
                 route_hits=hits[:, eligible].sum(-1).tolist(), route_drops=drops[:, eligible].sum(-1).tolist(),
                 route_starts_with_any_gain=int(((hits[:, eligible] & ~baseline).any(0)).sum()),
                 route_mean_return_delta=scores.sub(scores[:, :1]).mean(0).tolist(),
                 route_squared_offset=[stream.changed for stream in streams])
    return (controller.normalized_observation(nominal.input), scores), stats


def improve_routes(args, head, optimizer, data):
    if data is None:
        return dict(actor_minibatches=0, categorical_kl=0.)
    obs, returns = data
    advantage = returns - returns.mean(-1, keepdim=True)
    scale = advantage.square().mean().sqrt().clamp_min(1e-6)
    advantage = advantage / scale
    with torch.no_grad():
        old = head(obs).log_softmax(-1)
        initial = [parameter.clone() for parameter in head.parameters()]

    def kl(old_log_probability, log_probability):
        return ((old_log_probability - log_probability) * old_log_probability.exp()).sum(-1).mean()

    def minibatches():
        for _ in range(args.epochs):
            yield from torch.randperm(len(obs), device=obs.device).split(args.batch_size)

    count = 0
    for ids in minibatches():
        log_probability = head(obs[ids]).log_softmax(-1)
        if kl(old[ids], log_probability.detach()).item() > args.target_kl:
            break
        loss = -(log_probability.exp() * advantage[ids]).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        count += 1

    with torch.no_grad():
        for _ in range(12):
            new = head(obs).log_softmax(-1)
            divergence = float(kl(old, new))
            if -1e-6 <= divergence <= args.target_kl + 1e-6:
                gain = ((new.exp() - old.exp()) * returns).sum(-1).mean()
                return dict(actor_minibatches=count, categorical_kl=max(divergence, 0.),
                            matched_expected_return_change=float(gain), matched_advantage_scale=float(scale))
            for parameter, start in zip(head.parameters(), initial, strict=True):
                parameter.lerp_(start, .5)
    raise RuntimeError('Could not satisfy the KL bound for the matched visual route')
