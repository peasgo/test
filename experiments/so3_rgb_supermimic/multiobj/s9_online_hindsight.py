"""Replay live visually controlled transitions under original and achieved goals."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from s9_progress_reward import progress_reward_delta
from so3_rgb_task import matrix_to_quat, rot6d_to_matrix
from so3_task import geodesic_error, goal_obs_from_pose_packet


def achieved_captures(q, packet, active, delay, expiry, tolerance, min_angle, max_angle):
    """Pair valid delivered captures with their own physical pose and two-tick hold."""
    delivery = torch.arange(len(q), device=q.device)
    capture = (delivery - delay).clamp_min(0)
    valid = (packet[..., 9] > .5) & torch.isclose(packet[..., 10], packet.new_tensor(delay / expiry))
    identity = packet.new_tensor([1., 0., 0., 0., 1., 0.])
    optical = matrix_to_quat(rot6d_to_matrix(torch.where(valid[..., None], packet[..., 3:9], identity)))
    physical = q[capture]
    angle = geodesic_error(q[:1], physical).rad2deg()
    within_capture_error = geodesic_error(physical, optical).rad2deg() <= 2.
    previous_capture = (capture - 1).clamp_min(0)
    held = geodesic_error(q[previous_capture], physical) <= tolerance
    eligible = (valid & within_capture_error & active & active[capture] & (capture[:, None] >= 2)
                & (angle >= min_angle) & (angle <= max_angle) & held)
    return delivery, capture, physical, optical, angle, eligible


def select_achieved_capture(eligible, angle, lottery, *, prefer_wide=False):
    if prefer_wide:
        wide = eligible & (angle >= 120.)
        eligible = torch.where(wide.any(0), wide, eligible)
    return torch.where(eligible, lottery, -1.).argmax(0)


def replay_return_window(reward, recorded, terminal, starts, worlds, steps, gamma):
    """Sum consecutive measured rewards, with a distinct bootstrap for cutoffs."""
    end = len(reward) - 1
    used = torch.ones_like(starts)
    total = reward[starts, worlds].clone()
    live = ~terminal[starts, worlds]
    for offset in range(1, steps):
        index = (starts + offset).clamp_max(end)
        include = live & (starts + offset <= end) & recorded[index, worlds]
        total += (gamma ** offset) * torch.where(include, reward[index, worlds], 0.)
        used += include
        live = include & ~terminal[index, worlds]
    last = starts + used - 1
    ended = terminal[last, worlds]
    # A missing recorded reward at the next tick can be a collection cutoff.
    # A nonterminal final transition still has an observed bootstrap state.
    after = torch.where(ended, last, last + 1)
    return total, ended, after, used


class PhysicalTransitions:
    """Collect the current policy's own applied actions and physical outcomes."""

    def __init__(self, args, update):
        self.args = args
        self.rng = torch.Generator(device=args.device).manual_seed(args.seed + 9973 * update + 3571)
        self.observations = []
        self.transitions = []

    def act(self, controller, obs, reset, active, remaining, tick):
        self.observations.append(obs)
        mean = controller.action_logits(obs)
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=self.rng)
        return (mean + self.args.sigma * noise).tanh()

    def record_transition(self, state, future, action, reward, active, reached, done, fallen, plant, bias):
        if not self.transitions:
            self.plant, self.bias = plant, bias
        self.transitions.append((state, future, action, reward, active, reached, done, fallen))

    def record(self, reward, active):
        pass

    def batch(self):
        return self

    @torch.no_grad()
    def replay(self, controller, task):
        obs = torch.stack(self.observations)
        state, future, action, reward, active, reached, done, fallen = map(
            torch.stack, zip(*self.transitions, strict=True))
        horizon = round(self.args.seconds / controller.dt)
        deadline = torch.zeros_like(done)
        if len(obs) == horizon:
            deadline[-1] = True
        stop = reached | done | deadline
        successor = torch.cat((active[1:], torch.zeros_like(active[:1])))
        if not torch.equal(successor, active & ~stop):
            raise RuntimeError('Physical replay requires a recorded successor or a real terminal on every active tick')
        remaining = (horizon - torch.arange(len(obs), device=obs.device, dtype=obs.dtype)) / horizon

        def rows(t, w, before, after, score, terminal):
            return dict(obs=before, next_obs=after, action=action[t, w], reward=score / self.args.hit_bonus,
                        terminal=terminal, remaining=remaining[t])

        t, w = active.nonzero(as_tuple=True)
        steps = self.args.return_steps
        if steps > 1:
            score, terminal, nxt, used = replay_return_window(reward, active, stop, t, w, steps, self.args.gamma)
            original = dict(rows(t, w, obs[t, w], obs[nxt, w], score, terminal), return_steps=used)
        else:
            nxt = torch.where(successor[t, w], t + 1, t)
            original = rows(t, w, obs[t, w], obs[nxt, w], reward[t, w], stop[t, w])

        # The delivered wrist packet and its physical label must describe the same capture.
        # Physical pose scores the chosen goal, while the actor only sees the rendered wrist readout.
        q = matrix_to_quat(rot6d_to_matrix(state[..., task.sl.or6]))
        q_after = matrix_to_quat(rot6d_to_matrix(future[..., task.sl.or6]))
        delivery, capture, physical, optical, angle, eligible = achieved_captures(
            q, obs[..., 442:453], active, controller.delay, controller.expiry_ticks, task.base.goal_tol_rad,
            self.args.min_goal_deg, self.args.max_goal_deg)
        lottery = torch.rand(eligible.shape, device=obs.device, generator=self.rng)
        pick = select_achieved_capture(eligible, angle, lottery,
                                       prefer_wide=self.args.prefer_wide_hindsight)
        envs = torch.arange(obs.shape[1], device=obs.device)
        physical_goal, optical_goal = physical[pick, envs], optical[pick, envs]
        error_before = geodesic_error(q, physical_goal)
        error_after = geodesic_error(q_after, physical_goal)
        inside_after = error_after <= task.base.goal_tol_rad
        positive = active & ~done & inside_after & (error_before <= task.base.goal_tol_rad)
        positive[0] = False
        hits = positive & (positive.cumsum(0) == 1)
        # If the behavior target ended the rollout first, there is no successor for
        # the different goal. The last sample in that arm supplies no Bellman target.
        ended = done | hits | deadline
        hindsight_mask = (active & (successor | ended) & eligible.any(0)
                          & ((hits.cumsum(0) - hits.long()) == 0)
                          & (delivery[:, None] < capture[pick]))
        t, w = hindsight_mask.nonzero(as_tuple=True)
        if not len(t):
            return original, None, dict(achieved_goals=0, hindsight_hits=0)
        s, s2 = state[t, w], future[t, w]
        new_anchor = task.anchor(state[0], physical_goal)
        holding = ((t > 0) & (error_before[t, w] <= task.base.goal_tol_rad)).to(obs.dtype)
        previous = action[(t - 1).clamp_min(0), w] * (t > 0)[:, None]
        terms, _, completed, error = task.step_reward_terms(
            s, s2, new_anchor[w], task.goal_rot6d(physical_goal[w]), holding, self.plant[w],
            act_cur=action[t, w], act_prev=previous, encoder_bias=self.bias[w])
        if not torch.equal(completed & ~done[t, w], hits[t, w]):
            raise RuntimeError('Relabeled success did not match the original physical hold calculation')
        rate = terms.sum(-1)
        if self.args.progress_reward:
            drift = (s2[:, task.sl.oq] - state[0, w, task.sl.oq]).norm(dim=-1)
            rate = rate + progress_reward_delta(terms, error_before[t, w], error, drift, task.base)
        score = rate * controller.dt + self.args.hit_bonus * hits[t, w] - self.args.termination_penalty * fallen[t, w]
        if steps > 1:
            scored = torch.zeros_like(reward)
            scored[t, w] = score
            score, terminal, nxt, used = replay_return_window(
                scored, hindsight_mask, ended, t, w, steps, self.args.gamma)
        else:
            terminal = ended[t, w]
            nxt = torch.where(successor[t, w], t + 1, t)
        before, after = obs[t, w].clone(), obs[nxt, w].clone()
        for observation in (before, after):
            observation[:, 453:465] = goal_obs_from_pose_packet(observation[:, 442:453], optical_goal[w])
        hindsight = rows(t, w, before, after, score, terminal)
        if steps > 1:
            hindsight['return_steps'] = used
        worlds = w.unique()
        sampled_angle = angle[pick[worlds], worlds]
        return original, hindsight, dict(achieved_goals=len(worlds), hindsight_hits=int(hits[t, w].sum()),
                                         hindsight_median_angle_deg=sampled_angle.median().item(),
                                         hindsight_far_goals=int((sampled_angle >= 120.).sum()))


class TransitionBuffer:
    """A bounded device-resident ring, saved along with the optimizer state."""

    def __init__(self, capacity, device):
        self.capacity, self.device = capacity, device
        self.columns, self.length, self.cursor = {}, 0, 0

    @torch.no_grad()
    def add(self, rows):
        if rows is None:
            return
        size = min(len(rows['reward']), self.capacity)
        if not size:
            return
        for name, value in rows.items():
            dtype = torch.float16 if name in ('obs', 'next_obs') else value.dtype
            if name not in self.columns:
                self.columns[name] = torch.empty((self.capacity, *value.shape[1:]), dtype=dtype, device=self.device)
            # Explicit copies make mixed-precision replay independent of autocast.
            target = self.columns[name]
            first = min(size, self.capacity - self.cursor)
            target[self.cursor:self.cursor + first].copy_(value[-size:][:first])
            target[:size - first].copy_(value[-size:][first:])
        self.length = min(self.length + size, self.capacity)
        self.cursor = (self.cursor + size) % self.capacity

    def sample(self, count, generator):
        index = torch.randint(self.length, (count,), device=self.device, generator=generator)
        return {name: field[index] if name == 'terminal' else field[index].float()
                for name, field in self.columns.items()}

    def checkpoint(self):
        return dict(length=self.length, cursor=self.cursor,
                    columns={name: value[:self.length].cpu() for name, value in self.columns.items()})

    def restore(self, data):
        self.add(data['columns'] or None)
        self.cursor = data['cursor']
        if self.length != data['length']:
            raise ValueError('Replay capacity differs from the committed optimizer checkpoint')


class TwinQ(nn.Module):
    def __init__(self, width, actions):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(width + actions + 1, 256), nn.LayerNorm(256), nn.SiLU(),
                          nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 1))
            for _ in range(2)
        ])

    def forward(self, observation, action, remaining):
        x = torch.cat((observation, action, remaining[:, None]), dim=-1)
        return torch.cat([net(x) for net in self.heads], dim=-1)


class ActorTrustRegion:
    """Bound the Gaussian action-mean change on observations from the latest physical rollout."""

    @torch.no_grad()
    def __init__(self, controller, observations, sigma, limit):
        self.action_logits = controller.action_logits
        self.obs = observations
        self.old = self.action_logits(observations)
        self.sigma, self.limit = sigma, limit
        self.parameters = list(controller.actor.parameters())
        self.value = 0.
        self.steps_clipped = 0

    @torch.no_grad()
    def snapshot(self):
        return [parameter.clone() for parameter in self.parameters]

    @torch.no_grad()
    def kl(self):
        delta = (self.action_logits(self.obs) - self.old) / self.sigma
        return .5 * float(delta.square().sum(-1).mean())

    @torch.no_grad()
    def accept(self, before):
        """Accept the largest tested safe fraction of the last optimizer step."""
        candidate_kl = self.kl()
        if math.isfinite(candidate_kl) and candidate_kl <= self.limit:
            self.value = candidate_kl
            return True
        self.steps_clipped += 1
        after = self.snapshot()
        for i in range(1, 13):
            for parameter, old, new in zip(self.parameters, before, after, strict=True):
                parameter.copy_(old.lerp(new, .5 ** i))
            candidate_kl = self.kl()
            if math.isfinite(candidate_kl) and candidate_kl <= self.limit:
                self.value = candidate_kl
                return False
        for parameter, old in zip(self.parameters, before, strict=True):
            parameter.copy_(old)
        self.value = self.kl()
        return False


def update_td3(args, controller, critic, target_actor, target_critic, actor_opt, critic_opt,
               original, hindsight, update, audit_obs=None):
    actor = controller.actor
    generator = torch.Generator(device=args.device).manual_seed(args.seed + 9973 * update + 5987)
    losses, values = [], []
    her_count = args.batch_size // 2 if hindsight.length else 0
    actor_open = update > args.critic_warmup
    trust = ActorTrustRegion(controller, audit_obs, args.sigma, args.actor_kl_limit) if actor_open and (
        args.actor_kl_limit is not None) else None
    for step in range(args.gradient_steps):
        data = original.sample(args.batch_size - her_count, generator)
        if her_count:
            her = hindsight.sample(her_count, generator)
            data = {name: torch.cat((value, her[name])) for name, value in data.items()}
        obs, nxt = data['obs'], data['next_obs']
        time = data['remaining']
        x = controller.normalized_observation(obs)
        with torch.no_grad():
            noise = torch.randn(data['action'].shape, device=x.device, generator=generator)
            after = (target_actor(nxt) + (.1 * noise).clamp(-.2, .2)).clamp(-1., 1.)
            nx = controller.normalized_observation(nxt)
            steps = data.get('return_steps', 1)
            nt = (time - steps * controller.dt / args.seconds).clamp_min(0.)
            future = target_critic(nx, after, nt).amin(-1)
            target = data['reward'] + (args.gamma ** steps) * torch.where(data['terminal'], 0., future)
        estimate = critic(x, data['action'], time)
        loss = F.smooth_l1_loss(estimate, target[:, None].expand_as(estimate))
        critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), 5., error_if_nonfinite=True)
        critic_opt.step()
        losses.append(loss.detach())
        if step % 2 == 1 and actor_open:
            critic.requires_grad_(False)
            value = critic(x, actor(obs), time)[:, 0].mean()
            actor_opt.zero_grad(set_to_none=True)
            (-value).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            before = trust.snapshot() if trust is not None else None
            actor_opt.step()
            if trust is not None:
                actor_open = trust.accept(before)
            critic.requires_grad_(True)
            values.append(value.detach())
        with torch.no_grad():
            for target_module, source in ((target_actor, actor), (target_critic, critic)):
                for slow, fast in zip(target_module.parameters(), source.parameters(), strict=True):
                    slow.lerp_(fast, .005)
    result = dict(critic_loss=float(torch.stack(losses).mean()), critic_minibatches=len(losses),
                actor_minibatches=len(values), actor_q=float(torch.stack(values).mean()) if values else None,
                original_buffer=original.length, hindsight_buffer=hindsight.length)
    if trust is not None:
        result.update(actor_kl=trust.value, actor_bound_steps=trust.steps_clipped,
                      actor_kl_audit_observations=len(audit_obs))
    return result
