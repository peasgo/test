"""Use independent action samples from a common physical reset to estimate PPO advantages."""

import torch

from s9_finger_exploration import contact_finger_scales, project_previous, scale_finger_innovation


BRANCH_MAX_ABS_DIFFERENCE = 1e-5


class PairedEpisode:
    """Collect immutable policy inputs and actual rewards before any gradient update."""

    def __init__(self, args, update, replica):
        self.args = args
        seed = args.seed + 9973 * update + 234721
        self.generator = torch.Generator(device=args.device).manual_seed(seed + 104729 * replica)
        self.branch_tick = args.group_branch_tick or None
        self.prefix_generator = (torch.Generator(device=args.device).manual_seed(seed - 1193)
                                 if self.branch_tick is not None else None)
        self.branch_scale = None
        self.contact_role = None
        if getattr(args, 'finger_contact_exploration', False):
            slot = torch.arange(args.worlds, device=args.device)
            self.contact_role = (slot + update + replica) % 4
        self.reversal_ticks = getattr(args, 'finger_reversal_ticks', 0)
        if self.reversal_ticks:
            slot = torch.arange(args.worlds, device=args.device)
            self.reversal_phase = (slot // 24 + 3 * (slot % 24) + update) % self.reversal_ticks
        scales = getattr(args, 'finger_branch_scales', None)
        if scales:
            values = torch.tensor(scales, dtype=torch.float32, device=args.device)
            slots = (torch.arange(args.worlds, device=args.device) + update + replica) % len(scales)
            self.branch_scale = values[slots]
            self.prefix_scale = torch.ones_like(self.branch_scale)
        self.opening = None
        self.branch = None
        self.outcomes = None
        self.rows = []
        self.rewards = []
        self.active = []

    def record_opening(self, **fields):
        self.opening = {name: value.detach().cpu().clone() for name, value in fields.items()}

    def reversal_sign(self, tick):
        return torch.where((tick + self.reversal_phase) % self.reversal_ticks == 0, -1., 1.)

    def act(self, controller, obs, reset, active, remaining, tick):
        if tick == 0:
            self.opening['first_optical_observation'] = obs.detach().cpu().clone()
        base_mean = controller.action_logits(obs)
        mu = base_mean
        generator = self.prefix_generator if self.branch_tick is not None and tick < self.branch_tick else self.generator
        noise = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
        projection = getattr(controller, 'exploration_projection', None)
        basis = getattr(controller, 'exploration_finger_basis', None)
        extra = ()
        if projection is not None:
            continued = ~reset if self.rows else torch.zeros_like(reset)
            multiplier = None
            if self.branch_scale is not None:
                multiplier = self.branch_scale if tick >= self.branch_tick else self.prefix_scale
            if self.contact_role is not None:
                contact = obs[:, -controller.actor.visual_contact_width:]
                multiplier = (contact_finger_scales(contact, self.contact_role) if tick >= self.branch_tick
                              else obs.new_ones((len(obs), 7)))
            if self.rows:
                previous = self.rows[-1]
                ratio = None if multiplier is None else multiplier / previous[6]
                if self.reversal_ticks:
                    sign = self.reversal_sign(tick)
                    ratio = sign if ratio is None else ratio * sign
                mu = mu + project_previous(previous[2] - previous[4], projection, continued,
                                           self.args.exploration_rho, ratio, basis)
            noise = scale_finger_innovation(noise, projection, continued, self.args.exploration_rho,
                                           multiplier=multiplier, basis=basis)
            extra = (base_mean, continued) if multiplier is None else (base_mean, continued, multiplier)
        latent = mu + self.args.sigma * noise
        self.rows.append((obs, mu, latent, remaining, *extra))
        return latent.tanh()

    def record(self, reward, active):
        self.rewards.append(torch.where(active, reward, 0.))
        self.active.append(active)

    def record_outcomes(self, hit, drop):
        self.outcomes = torch.stack((hit, drop)).detach().cpu()

    def record_branch(self, state, proprioception, optical, contacts, hold, active):
        self.branch = tuple(x.detach().cpu().clone() for x in (state, proprioception, optical, contacts, hold, active))

    def batch(self):
        obs, mean, latent, time, *history = zip(*self.rows, strict=True)
        obs, mean, latent, time = [torch.stack(field).cpu() for field in (obs, mean, latent, time)]
        data = dict(obs=obs, mean=mean, latent=latent, times=time, reward=torch.stack(self.rewards).cpu(),
                    active=torch.stack(self.active).cpu())
        if history:
            _, continued, *scales = history
            data.update(previous_obs=obs.roll(1, dims=0), previous_latent=latent.roll(1, dims=0),
                        continued=torch.stack(continued).cpu())
            if scales:
                multiplier = torch.stack(scales[0]).cpu()
                data.update(finger_sigma_scale=multiplier, previous_finger_sigma_scale=multiplier.roll(1, dims=0))
            if self.reversal_ticks:
                ticks = torch.arange(len(obs), device=self.reversal_phase.device)[:, None]
                data['finger_reversal_sign'] = self.reversal_sign(ticks).cpu()
        return data


def group_advantages(returns, matched, critic):
    """Subtract an independent sibling baseline for exact reset matches."""
    other = (returns.sum(dim=0, keepdim=True) - returns) / (returns.shape[0] - 1)
    baseline = torch.where(matched, .5 * (other + critic), critic)
    return returns - baseline


def episode_returns(reward, gamma):
    result = torch.empty_like(reward)
    carry = torch.zeros_like(reward[:, 0])
    for tick in range(reward.shape[1] - 1, -1, -1):
        carry = reward[:, tick] + gamma * carry
        result[:, tick] = carry
    return result


def add_terminal_outcome_credit(reward, active_steps, outcomes, matched, credit):
    """Add real hit and drop credit on the last active decision of an exact branch."""
    hits, drops = outcomes.unbind(dim=1)
    if (active_steps[:, matched] <= 0).any() or (hits[:, matched] & drops[:, matched]).any():
        raise ValueError('Matched continuations require an active, unambiguous physical outcome')
    amount = credit * (hits.to(reward.dtype) - drops.to(reward.dtype)) * matched
    tick = (active_steps - 1).clamp_min(0)
    return reward.scatter_add(1, tick[:, None], amount[:, None])


def branch_outcome_order(returns, outcomes, matched):
    """Count whether the higher-return member of a physical pair had the better outcome."""
    hits, drops = outcomes[..., matched].unbind(dim=1)
    delta = returns[:, None, matched] - returns[None, :, matched]
    hit_pairs = hits[:, None] & ~hits[None, :]
    drop_pairs = ~hits[:, None] & ~hits[None, :] & ~drops[:, None] & drops[None, :]
    return {
        label: dict(pairs=int(mask.sum()), correct_order=int(((delta > 0) & mask).sum()),
                    tied=int(((delta == 0) & mask).sum()))
        for label, mask in (('hit_vs_miss', hit_pairs), ('nondrop_vs_drop_among_misses', drop_pairs))
    }


def branch_scale_outcomes(cases, branch_groups, branch_scales):
    hits, drops = cases.unbind(dim=1)
    coverage = {}
    for multiplier in branch_scales.unique():
        selected = branch_groups & (branch_scales == multiplier)
        coverage[str(float(multiplier))] = dict(attempts=int(selected.sum()),
                                                hits=int(hits[selected].sum()), drops=int(drops[selected].sum()))
    return coverage


def branch_matches(opening, points, atol=0.):
    if any(point is None for point in points):
        return torch.zeros_like(opening)
    state, proprioception, optical, contacts, hold, active = points[0]
    matched = opening & active
    for other_state, other_proprioception, other_optical, other_contacts, other_hold, other_active in points[1:]:
        matched &= other_active
        for same, other in ((state, other_state), (proprioception, other_proprioception), (optical, other_optical)):
            matched &= ((same - other).abs() <= atol).all(dim=-1)
        matched &= (contacts == other_contacts).all(dim=-1) & (hold == other_hold)
    return matched


def outcome_coverage(outcomes, matched, angles, objects, direction=None):
    """Count observed outcomes among distinct, matched starts and their repeated attempts."""
    hits, drops = outcomes.unbind(dim=1)

    def count(mask):
        keep = matched & mask
        episodes = hits[:, keep]
        any_hit = episodes.any(dim=0)
        all_hit = episodes.all(dim=0)
        return dict(starts=int(keep.sum()), attempts=episodes.numel(), hits=int(episodes.sum()),
                    starts_with_hit=int(any_hit.sum()), starts_all_hit=int(all_hit.sum()),
                    starts_with_both_hit_and_miss=int((any_hit & ~all_hit).sum()),
                    starts_with_drop=int(drops[:, keep].any(dim=0).sum()))

    bounds = (25, 60, 90, 120, 150, 180)
    bands = {f'{low}-{high}': count((angles >= low) & ((angles < high) if high < 180 else (angles <= high)))
             for low, high in zip(bounds[:-1], bounds[1:], strict=True)}
    hard = torch.isin(objects, torch.tensor([6, 17, 18, 19, 22], dtype=objects.dtype))
    report = dict(all=count(torch.ones_like(matched)), weak_five=count(hard), angle_120_to_180=count(angles >= 120),
                  weak_five_angle_120_to_180=count(hard & (angles >= 120)), by_opening_angle_deg=bands,
                  by_object={str(obj): count(objects == obj) for obj in objects.unique().tolist()})
    if direction is not None:
        axis = direction.abs().argmax(-1)
        component = direction.gather(1, axis[:, None]).squeeze(1)
        sector = axis + 3 * (component < 0)
        names = ('+x', '+y', '+z', '-x', '-y', '-z')
        wide = angles >= 120
        report['wide_by_goal_direction'] = {name: count(wide & (sector == i)) for i, name in enumerate(names)}
        report['weak_wide_by_goal_direction'] = {
            name: count(hard & wide & (sector == i)) for i, name in enumerate(names)}
    return report


def merge_stats(episodes, diagnostics):
    sample = dict(episodes[0])
    for name in ('trials', 'frames', 'hits', 'cube_fell'):
        sample[name] = sum(item[name] for item in episodes)
    for name in ('mean_return', 'mean_progress_deg'):
        sample[name] = sum(item[name] * item['trials'] for item in episodes) / sample['trials']
    sample['by_shape'] = {}
    shapes = sorted(set().union(*(item['by_shape'] for item in episodes)))
    for shape in shapes:
        values = [item['by_shape'][shape] for item in episodes if shape in item['by_shape']]
        n = sum(value['trials'] for value in values)
        sample['by_shape'][shape] = dict(trials=n, hits=sum(v['hits'] for v in values),
                                        cube_fell=sum(v['cube_fell'] for v in values),
                                        mean_progress_deg=sum(v['trials'] * v['mean_progress_deg'] for v in values) / n)
    if any('sampled_device_peak_mib' in item for item in episodes):
        sample['sampled_device_peak_mib'] = max(item.get('sampled_device_peak_mib', 0) for item in episodes)
    if 'hybrid_wrist' in sample:
        sample['hybrid_wrist_replicas'] = [item['hybrid_wrist'] for item in episodes]
        sample.pop('hybrid_wrist')
    sample['paired_rollouts'] = diagnostics
    return sample


@torch.no_grad()
def collect_group(args, collect, controller, critic, env_data, renderer, task, update, wrist_sensor, sim_cfg, value):
    trajectories, episodes, outcomes, branches = [], [], [], []
    branch_scales = []
    contact_roles = []
    opening = None
    contact_snapshot = None
    if getattr(args, 'group_branch_snapshot', False):
        from s9_contact_snapshot import ContactSnapshot
        contact_snapshot = ContactSnapshot()
    for replica in range(args.group_rollouts):
        stream = PairedEpisode(args, update, replica)
        if stream.branch_scale is not None:
            branch_scales.append(stream.branch_scale.cpu())
        if stream.contact_role is not None:
            contact_roles.append(stream.contact_role.cpu())
        stream.contact_snapshot = contact_snapshot
        if replica and contact_snapshot is not None and contact_snapshot.saved is None:
            # The shared attempt ended before the branch for every world.
            batch, stats = dict(trajectories[0]), episodes[0]
            stream.opening, stream.outcomes = opening, outcomes[0]
        else:
            batch, stats = next(collect(args, controller, critic, env_data, renderer, task, update, None, wrist_sensor,
                                        sim_cfg, decision_policy=stream))
        if stream.opening is None or stream.outcomes is None:
            raise RuntimeError('Paired rollout did not record its opening and physical outcomes')
        if opening is None:
            opening = stream.opening
            matched = {name: torch.ones(args.worlds, dtype=torch.bool) for name in opening}
            deviations = {name: torch.zeros(args.worlds) for name, field in opening.items() if field.is_floating_point()}
        else:
            for name, reference in opening.items():
                current = stream.opening[name]
                equal = reference == current
                matched[name] &= equal.reshape(args.worlds, -1).all(-1)
                if name in deviations:
                    difference = torch.where(equal, 0., (reference - current).abs())
                    difference = torch.nan_to_num(difference, nan=torch.inf)
                    deviations[name] = torch.maximum(deviations[name], difference.reshape(args.worlds, -1).amax(-1))
        trajectories.append(batch)
        episodes.append(stats)
        outcomes.append(stream.outcomes)
        branches.append(stream.branch)

    exact = torch.stack(list(matched.values())).all(0)
    roundoff_limits = {'physical_state': 1e-7, 'optical_goal': 1e-5, 'first_optical_observation': 1e-5}
    numerical_match = torch.stack([deviations[name] <= roundoff_limits[name] if name in roundoff_limits else mask
                                   for name, mask in matched.items()]).all(0)
    horizon = max(len(traj['reward']) for traj in trajectories)
    reward = torch.stack([torch.nn.functional.pad(traj['reward'], (0, 0, 0, horizon - len(traj['reward'])))
                          for traj in trajectories])
    returns = episode_returns(reward, args.gamma)
    predictions = torch.zeros_like(returns)
    for replica, trace in enumerate(trajectories):
        active = trace['active']
        obs, left = trace['obs'][active], trace['times'][active]
        pieces = [value(critic, controller, x.to(args.device), t.to(args.device)).cpu()
                  for x, t in zip(obs.split(args.batch_size), left.split(args.batch_size), strict=True)]
        predictions[replica, :len(active)][active] = torch.cat(pieces)
    branch_groups = None
    branch_order = None
    cases = torch.stack(outcomes)
    matched_for_credit = exact
    if args.group_branch_tick:
        if contact_snapshot is not None:
            branch_groups = branch_matches(exact, branches)
            if contact_snapshot.saved is not None and not torch.equal(branch_groups, branches[0][-1]):
                raise RuntimeError('Contact snapshot did not reproduce every live contact start')
        else:
            branch_groups = branch_matches(numerical_match, branches, BRANCH_MAX_ABS_DIFFERENCE)
        post_branch = torch.arange(horizon) >= args.group_branch_tick
        matched_for_credit = post_branch[:, None] & branch_groups
        if branch_groups.any():
            tick = args.group_branch_tick
            branch_order = dict(native=branch_outcome_order(returns[:, tick], cases, branch_groups))
            if args.group_terminal_outcome_credit:
                active_steps = torch.stack([trace['active'].sum(0) for trace in trajectories])
                reward = add_terminal_outcome_credit(reward, active_steps, cases, branch_groups,
                                                     args.group_terminal_outcome_credit)
                returns = episode_returns(reward, args.gamma)
                branch_order['trained'] = branch_outcome_order(returns[:, tick], cases, branch_groups)
    first_returns = returns[:, 0].clone()
    advantages = group_advantages(returns, matched_for_credit, predictions)
    if contact_snapshot is not None:
        # One real prefix action used all four independent continuations. Average its targets
        # before retaining a single optimizer sample, without changing any of the suffix targets.
        prefix = slice(0, args.group_branch_tick)
        returns[0, prefix] = returns[:, prefix].mean(0)
        advantages[0, prefix] = returns[0, prefix] - predictions[0, prefix]
    used_steps = 0
    for i, trace in enumerate(trajectories):
        active = trace.pop('active')
        trace.pop('reward')
        ticks = len(active)
        if i and args.group_branch_tick:
            # The shared exploratory prefix contributes one sample per decision.
            active = active.clone()
            active[:args.group_branch_tick] = False
        used_steps += int(active.sum())
        trace.update(returns=returns[i, :ticks], advantage=advantages[i, :ticks])
        trajectories[i] = {name: tensor[active] for name, tensor in trace.items()}
    batch = {name: torch.cat([trace[name] for trace in trajectories]).to(args.device) for name in trajectories[0]}
    diagnostics = dict(replicas=len(trajectories), matched_groups=int(exact.sum()), groups=len(exact),
                       match_counts_by_field={name: int(mask.sum()) for name, mask in matched.items()},
                       mean_exact_group_return_range=float((first_returns.amax(0)-first_returns.amin(0))[exact].mean()) if exact.any() else None,
                       hits_per_replica=[item['hits'] for item in episodes])
    if 'finger_reversal_sign' in batch:
        diagnostics['finger_reversal_ticks'] = args.finger_reversal_ticks
        diagnostics['finger_reversal_decisions'] = int(((batch['finger_reversal_sign'] < 0) & batch['continued']).sum())
    tolerances = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
    diagnostics['opening_difference_counts_at_most'] = {
        name: {str(tolerance): int((error <= tolerance).sum()) for tolerance in tolerances}
        for name, error in deviations.items() if not matched[name].all()
    }
    angles = opening['goal_angle_deg']
    objects = opening['object_id']
    direction = opening.get('goal_axis')
    diagnostics['coverage_exact_openings'] = outcome_coverage(cases, exact, angles, objects, direction)
    diagnostics['coverage_within_opening_roundoff'] = outcome_coverage(cases, numerical_match, angles, objects, direction)
    if branch_groups is not None:
        prefix_frames = 0
        if contact_snapshot is not None:
            prefix_frames = (contact_snapshot.resume['frames'] if contact_snapshot.saved is not None else episodes[0]['frames'])
        diagnostics['branch'] = dict(at_tick=args.group_branch_tick, exact_live_starts=int(branch_matches(exact, branches).sum()),
                                     matched_live_starts=int(branch_groups.sum()), physical_ticks=sum(ep['frames'] for ep in episodes),
                                     optimizer_ticks=used_steps,
                                     coverage_contact_starts=outcome_coverage(cases, branch_groups, angles, objects, direction))
        if branch_order is not None:
            diagnostics['branch']['physical_outcome_order'] = branch_order
        if branch_scales:
            diagnostics['branch']['finger_sigma_outcomes'] = branch_scale_outcomes(
                cases, branch_groups, torch.stack(branch_scales))
        if contact_roles:
            roles = torch.stack(contact_roles)
            diagnostics['branch']['finger_contact_role_outcomes'] = {
                'all': branch_scale_outcomes(cases, branch_groups, roles),
                'opening_120_to_180': branch_scale_outcomes(cases, branch_groups & (angles >= 120.), roles),
            }
        if contact_snapshot is not None:
            branch = diagnostics['branch']
            branch['shared_prefix_frames'] = prefix_frames
            branch['physical_ticks'] -= (args.group_rollouts - 1) * prefix_frames
            branch['snapshot_restores'] = args.group_rollouts - 1 if contact_snapshot.saved is not None else 0
    return batch, merge_stats(episodes, diagnostics)
