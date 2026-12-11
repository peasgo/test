"""Startup-aware learning recipe on the unchanged Revo3 v8 native plant.

Only learning data selection, critic inputs and diagnostic reporting differ.
The actor observation, reward function and native controller are inherited.
"""
from dataclasses import dataclass, asdict
import copy
import json
import random
import re

import numpy as np
import torch

from upstream_runner import Config as BaseConfig, Replay as BaseReplay, Runner as BaseRunner
from actor_observation import H_OBS
from command_governor import PROFILE
from resources import write
from active_diagnostics import DiagnosticsMixin


RECIPE_ID = 'startup_aware_yaw_v9'
ALGORITHM = 'revo3_yaw_startup_aware_v9'
CRITIC_FEATURE_CONTRACT = 'v8_physical_features_plus_hold_remaining_blend_clipped_age_target_velocity_v1'


def phase_steps(dt=.05):
    startup = PROFILE['startup']
    hold = round(startup['hold_until_seconds'] / dt)
    blend = round(startup['policy_blend_seconds'] / dt)
    return hold, hold + blend


def controller_phase_features(m, dt=.05):
    """Privileged control state; the deployed actor inputs remain unchanged."""
    hold, active = phase_steps(dt)
    age = m['age']
    remaining = (hold - age).clamp(0, hold) / max(hold, 1)
    blend = ((age - hold + 1) / max(active - hold, 1)).clamp(0, 1)
    clipped_age = (age / max(active, 1)).clamp(0, 1)
    velocity = (m['c1'] - m['c2']) / dt
    # The native governor initializes both history slots from reset_q on reset.
    velocity = torch.where(age <= 1, torch.zeros_like(velocity), velocity)
    return torch.cat((remaining, blend, clipped_age, velocity), -1)


@dataclass
class ActiveConfig(BaseConfig):
    warmup_steps: int = 512
    warmup_noise: float = .1
    action_noise: float = .1
    active_start_fraction: float = .8
    statistics_samples: int = 65536
    statistics_active_fraction: float = .5
    min_active_statistics_worlds: int = 256
    min_active_statistics_samples: int = 1024
    warmup_max_steps: int = 1024
    recipe_id: str = RECIPE_ID

    def validate(self):
        super().validate()
        assert self.recipe_id == RECIPE_ID
        assert 0 < self.active_start_fraction <= 1
        assert 0 < self.statistics_active_fraction < 1
        assert self.statistics_samples >= 4
        assert self.min_active_statistics_worlds >= 1
        assert self.min_active_statistics_samples >= 1
        assert self.warmup_max_steps >= self.warmup_steps
        if not self.diagnostic:
            assert self.warmup_steps >= phase_steps()[1] + self.wm_window


class ActiveReplayNotReady(RuntimeError):
    """No valid fully-active actor start exists; continue collecting/model fitting."""


class ActiveReplay(BaseReplay):
    def __init__(self, capacity, worlds, device, active_fraction=.8):
        super().__init__(capacity, worlds, device)
        self.active_fraction = active_fraction
        self.last_start_diagnostics = {}
        self.last_start_probe = None

    def eligible_indices(self, minimum_age=0, maximum_age=None, history=0):
        """Return absolute-time/world pairs without reading unwritten ring slots.

        Chunked selection bounds temporary CPU memory at production4096 size.
        The history boundary is deliberately the same as the v8 replay sampler.
        """
        if not self.data:
            return torch.empty((0, 2), dtype=torch.long)
        lo, hi = max(0, self.G - self.L) + history, self.G
        selected = []
        for start in range(lo, hi, 64):
            g = torch.arange(start, min(start + 64, hi))
            rows = g % self.L
            ages = self.data['age'][rows]
            ok = self.data['valid'][rows].bool() & (ages >= max(minimum_age, history))
            if maximum_age is not None:
                ok &= ages < maximum_age
            if history:
                current_episode = self.data['episode'][rows]
                # Every consumed history frame must be valid and belong to the
                # same episode. Checking only endpoints can admit a hole in a
                # replay supplied by a diagnostic or future collector.
                for offset in range(1, history + 1):
                    previous_rows = (g - offset) % self.L
                    ok &= self.data['valid'][previous_rows].bool()
                    ok &= self.data['episode'][previous_rows] == current_episode
            pair = ok.nonzero()
            if len(pair):
                selected.append(torch.stack((g[pair[:, 0]], pair[:, 1]), -1))
        return torch.cat(selected) if selected else torch.empty((0, 2), dtype=torch.long)

    @staticmethod
    def draw(pool, count):
        if count == 0:
            return pool[:0]
        if not len(pool):
            raise ActiveReplayNotReady('Requested actor/statistics phase has no valid samples')
        return pool[torch.randint(len(pool), (count,))]

    def starts(self, B):
        hold, active_age = phase_steps()
        eligible = self.eligible_indices(hold, history=H_OBS)
        ages = self.data['age'][eligible[:, 0] % self.L, eligible[:, 1]] if len(eligible) else torch.empty(0)
        active = eligible[ages >= active_age]
        if not len(active):
            raise ActiveReplayNotReady('No valid age>=5s actor start; holding starts are not a fallback')
        blend = eligible[ages < active_age]
        n_active = min(B, max(1, round(B * self.active_fraction)))
        fallback = 0
        if not len(blend):
            fallback = B - n_active
            n_active = B
        pairs = torch.cat((self.draw(active, n_active), self.draw(blend, B - n_active)))
        pairs = pairs[torch.randperm(B)]
        g, e = pairs.unbind(-1)
        out = {name: value[g % self.L, e].to(self.device) for name, value in self.data.items()}
        rows = (g[:, None] + torch.arange(-H_OBS + 1, 1)) % self.L
        out['history'] = self.data['frame'][rows, e[:, None]].to(self.device)
        out['env'] = e.to(self.device)
        age = out['age'].float()
        self.last_start_diagnostics = dict(
            start_hold_count=int((age < hold).sum()),
            start_blend_count=int(((age >= hold) & (age < active_age)).sum()),
            start_active_count=int((age >= active_age).sum()),
            start_active_fraction=float((age >= active_age).float().mean()),
            start_age_min=float(age.min()), start_age_mean=float(age.mean()),
            start_age_max=float(age.max()), start_blend_fallback_count=fallback)
        self.last_start_sampling = self.last_start_diagnostics
        self.last_start_probe = {k: out[k][:32].detach() for k in ('x', 'm', 'history', 'env')}
        return out


class ActiveRunner(DiagnosticsMixin, BaseRunner):
    def __init__(self, env, cfg, folder, status_callback=None):
        super().__init__(env, cfg, folder, status_callback)
        self.replay = ActiveReplay(cfg.replay_steps, cfg.num_envs, self.device, cfg.active_start_fraction)
        layout_path = self.folder / 'input_layout.json'
        layout = json.loads(layout_path.read_text())
        layout.update(algorithm=ALGORITHM, recipe_id=RECIPE_ID,
                      critic_feature_contract=CRITIC_FEATURE_CONTRACT,
                      critic_added_features=24)
        write(layout_path, layout)
        write(self.folder / 'learning_recipe.json', dict(
            recipe_id=RECIPE_ID, algorithm=ALGORITHM, critic_feature_contract=CRITIC_FEATURE_CONTRACT,
            critic_added_features=24, actor_observation_unchanged=True,
            reward_and_native_controller_unchanged=True, config=asdict(cfg)))

    def critic_features(self, x, m, context, bias):
        return torch.cat((super().critic_features(x, m, context, bias),
                          controller_phase_features(m, self.env.step_dt)), -1)

    def policy_update(self):
        try:
            return super().policy_update()
        except ActiveReplayNotReady:
            return dict(actor_update_skipped_active_samples=1)

    @torch.no_grad()
    def fit_statistics(self):
        """Fit once using bounded, phase-balanced samples after active coverage."""
        hold, active_age = phase_steps(self.env.step_dt)
        required_worlds = min(self.cfg.min_active_statistics_worlds, self.cfg.num_envs)
        required_samples = min(self.cfg.min_active_statistics_samples, 16 * self.cfg.num_envs)
        while True:
            active = self.replay.eligible_indices(active_age)
            worlds = int(active[:, 1].unique().numel()) if len(active) else 0
            if worlds >= required_worlds and len(active) >= required_samples:
                break
            if self.replay.G >= self.cfg.warmup_max_steps:
                raise RuntimeError(
                    f'Insufficient fully-active normalization coverage: {worlds}/{required_worlds} worlds, '
                    f'{len(active)}/{required_samples} transitions after {self.replay.G} controls. '
                    'Native safety remains active; normalization was not fitted.')
            extra = min(64, self.cfg.warmup_max_steps - self.replay.G)
            self.callback(state='warming_up', phase='collecting active normalization coverage',
                          active_statistics_worlds=worlds, active_statistics_samples=len(active))
            self.collect(extra, self.cfg.warmup_noise)
        pools = dict(hold=self.replay.eligible_indices(0, hold),
                     blend=self.replay.eligible_indices(hold, active_age), active=active)
        B = self.cfg.statistics_samples
        n_active = round(B * self.cfg.statistics_active_fraction)
        counts = dict(active=n_active, hold=(B - n_active) // 2,
                      blend=B - n_active - (B - n_active) // 2)
        for name in ('hold', 'blend'):
            if not len(pools[name]):
                counts['active'] += counts[name]
                counts[name] = 0
        pairs = torch.cat([self.replay.draw(pools[name], counts[name]) for name in ('hold', 'blend', 'active')])
        g, e = pairs.unbind(-1)
        get = lambda k: self.replay.data[k][g % self.replay.L, e]
        x, x1, u, ctx, prev, tw = (get(k) for k in ('x', 'x1', 'u', 'ctx', 'previous_target', 'tw'))
        wm, err, aux = (copy.deepcopy(mod).cpu() for mod in (self.wm, self.err, self.aux))
        wm.fit_stats(x, u, ctx, x1, prev)
        err.fit(x, x1)
        aux.fit_stats(ctx, tw)
        for master, host in ((self.wm, wm), (self.err, err), (self.aux, aux)):
            buffers = dict(master.named_buffers())
            for name, value in host.named_buffers():
                buffers[name].copy_(value)
        write(self.folder / 'fixed_statistics.json', dict(
            state='fitted_once', recipe_id=RECIPE_ID, transitions=len(pairs),
            actual_precollection_controls=self.replay.G,
            available_phase_transitions={k: len(v) for k, v in pools.items()},
            sampled_phase_transitions=counts,
            active_worlds=worlds, required_active_worlds=required_worlds,
            required_active_samples=required_samples,
            unique_sampled_transitions=int(torch.unique(pairs, dim=0).shape[0]),
            statistics_sample_budget=B, wm_statistics_fixed=True,
            state_error_scales_fixed=True, torque_work_scale=float(self.aux.scale)))

    def save(self, name):
        curriculum = getattr(getattr(self, 'env', None), '_yaw_curriculum', None)
        periodic = re.fullmatch(r'model_(\d+)\.pt', name)
        resume_iteration = int(periodic.group(1)) if periodic else self.iteration
        payload = dict(
            format_version=9, algorithm=ALGORITHM, recipe_id=RECIPE_ID,
            critic_feature_contract=CRITIC_FEATURE_CONTRACT,
            config=asdict(self.cfg), iteration=resume_iteration,
            transitions=self.transitions, updates=dict(self.updates),
            context_indices=self.context_indices.cpu(),
            joint_names=list(self.reader.robot.joint_names),
            update_schedule=dict(wm_hidden=list(self.cfg.wm_hidden), wm_window=self.cfg.wm_window,
                horizon=self.cfg.horizon, starts=self.cfg.starts, wm_batch=self.cfg.wm_batch,
                wm_only=self.cfg.wm_only, wm_steps=self.cfg.wm_steps, utd=self.cfg.utd,
                active_start_fraction=self.cfg.active_start_fraction),
            replay=dict(L=self.replay.L, N=self.replay.N, G=self.replay.G,
                data={k: v.clone() for k, v in self.replay.data.items()}),
            modules={k: v.state_dict() for k, v in self.modules().items()},
            optimizers={k: v.state_dict() for k, v in (
                ('wm', self.opt_wm), ('actor', self.opt_actor), ('critic', self.opt_critic))},
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if str(self.device).startswith('cuda') else None,
            numpy_rng=np.random.get_state(), python_rng=random.getstate())
        if curriculum is not None:
            payload['penalty_curriculum'] = dict(progress=float(curriculum.progress),
                                                 weights=dict(curriculum.weights))
        path = self.folder / name
        temporary = path.with_suffix('.tmp')
        torch.save(payload, temporary)
        temporary.replace(path)

    def _restore(self, payload, keep_replay=False):
        """HoloMotion-style recovery for this experiment's own checkpoints.

        Models, optimizers, normalized-config buffers, RNG states, the update
        clock, counters and (optionally) the replay are restored; the
        simulator and every episode always start fresh. v8 payloads are
        rejected: the +24 critic phase features and the phase-balanced
        normalization statistics have no v8 counterpart, and a half-restored
        optimizer state would invalidate every downstream claim.
        """
        if payload.get('format_version') != 9 or payload.get('algorithm') != ALGORITHM:
            raise ValueError(
                'v9 only resumes its own format-9 checkpoints; '
                'fresh initialization is required for v8 weights and any other payload')
        curriculum = getattr(getattr(self, 'env', None), '_yaw_curriculum', None)
        course = payload.get('penalty_curriculum')
        if curriculum is not None and course is None:
            raise ValueError('Checkpoint lacks penalty curriculum state; cannot resume this reward recipe')
        assert payload.get('recipe_id') == RECIPE_ID, payload.get('recipe_id')
        assert payload.get('critic_feature_contract') == CRITIC_FEATURE_CONTRACT, \
            payload.get('critic_feature_contract')
        assert list(payload['joint_names']) == list(self.reader.robot.joint_names), 'joint order mismatch'
        ctx = payload['context_indices']
        assert torch.equal(ctx.cpu(), self.context_indices.cpu()), 'context index mismatch'
        schedule = payload.get('update_schedule')
        if schedule is not None:
            current = dict(wm_hidden=list(self.cfg.wm_hidden), wm_window=self.cfg.wm_window,
                horizon=self.cfg.horizon, starts=self.cfg.starts, wm_batch=self.cfg.wm_batch,
                wm_only=self.cfg.wm_only, wm_steps=self.cfg.wm_steps, utd=self.cfg.utd,
                active_start_fraction=self.cfg.active_start_fraction)
            assert schedule == current, (
                'Update schedule mismatch; keep the original recipe when resuming', schedule, current)
        for name, mod in self.modules().items():
            mod.load_state_dict(payload['modules'][name], strict=True)
        for name, opt in [('wm', self.opt_wm), ('actor', self.opt_actor), ('critic', self.opt_critic)]:
            opt.load_state_dict(payload['optimizers'][name])
        torch.set_rng_state(payload['torch_rng'])
        if str(self.device).startswith('cuda') and payload['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(payload['cuda_rng'])
        np.random.set_state(payload['numpy_rng'])
        random.setstate(payload['python_rng'])
        self.iteration = int(payload['iteration'])
        self.transitions = int(payload['transitions'])
        self.updates = dict(payload.get('updates', dict(wm=0, actor=0, critic=0)))
        if curriculum is not None:
            from yaw_reward import CURRICULUM_INTERVALS, set_penalty_weights
            assert set(course['weights']) == set(CURRICULUM_INTERVALS), 'curriculum weight keys mismatch'
            progress = float(course['progress'])
            weights = {key: float(value) for key, value in course['weights'].items()}
            assert np.isfinite(progress) and 0 <= progress <= 1
            assert all(np.isfinite(value) and min(CURRICULUM_INTERVALS[key]) <= value <= max(CURRICULUM_INTERVALS[key])
                       for key, value in weights.items()), 'invalid curriculum weight'
            curriculum.progress = progress
            curriculum.weights = weights
            # Physical episodes start afresh on resume; per-world EMA history
            # belongs to old episodes and must be reset.
            curriculum.world.zero_()
            curriculum.seen.zero_()
            set_penalty_weights(weights)
        replay_restored = False
        rep = payload.get('replay')
        if keep_replay and rep and rep.get('data'):
            if int(rep['L']) == self.replay.L and int(rep['N']) == self.cfg.num_envs and int(rep['G']) > 0:
                self.replay.data = {k: v.clone() for k, v in rep['data'].items()}
                self.replay.G = int(rep['G'])
                replay_restored = True
                # New physical episodes must not share IDs with saved replay:
                # otherwise world-model windows can cross the restart boundary.
                largest = -1
                for start in range(max(0, self.replay.G - self.replay.L), self.replay.G, 64):
                    rows = torch.arange(start, min(start + 64, self.replay.G)) % self.replay.L
                    valid = self.replay.data['valid'][rows].bool()
                    ids = self.replay.data['episode'][rows][valid]
                    if ids.numel():
                        largest = max(largest, int(ids.max()))
                first = largest + 1
                self.episode = torch.arange(first, first + self.cfg.num_envs, device=self.device)
                self.next_episode = first + self.cfg.num_envs
            else:
                print('resume: replay dropped (capacity/worlds mismatch); it will be re-collected', flush=True)
        # Normalization buffers (including the phase-balanced statistics) are
        # restored with the modules and must not be refitted.
        return self.iteration, replay_restored
