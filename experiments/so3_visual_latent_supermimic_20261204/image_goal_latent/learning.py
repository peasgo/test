"""Sequence replay, latent dynamics fitting, and differentiable policy optimization."""
from contextlib import contextmanager
from math import radians, sin

import torch
from torch import nn
from torch.nn import functional as F


def pack_image(image):
    return torch.cat((image[:, :3] * 255, image[:, 3:] * 127 + 128), dim=1).round().clamp(0, 255).byte()


def unpack_image(image):
    rgb, depth = image.float().split((3, 1), dim=-3)
    return torch.cat((rgb / 255, (depth - 128) / 127), dim=-3).clamp(-1, 1)


AXIS_NAMES = ("x_positive", "x_negative", "y_positive", "y_negative", "z_positive", "z_negative")


def signed_dominant_axis(rotations):
    """Label the dominant signed coordinate of a batch of rotation vectors."""
    axis = rotations.abs().argmax(dim=-1, keepdim=True)
    value = rotations.gather(-1, axis).squeeze(-1)
    return 2 * axis.squeeze(-1) + (value < 0).long()


def rotation_window_buckets(initial, terminal, held):
    """Classify the largest two-tick measured turn by signed dominant axis."""
    from so3_task import quat_conj, quat_mul

    if terminal.size(1) < 2:
        return torch.full((len(initial),), -1, dtype=torch.long, device=initial.device)
    relative = quat_mul(terminal, quat_conj(initial[:, None]))
    vector = torch.where(relative[..., :1] < 0, -relative[..., 1:], relative[..., 1:])
    strength, axis = vector.abs().max(dim=-1)
    signed_axis = 2 * axis + (vector.gather(-1, axis.unsqueeze(-1)).squeeze(-1) < 0).long()
    stable = held[:, :-1] & held[:, 1:] & (signed_axis[:, :-1] == signed_axis[:, 1:])
    sustained = torch.minimum(strength[:, :-1], strength[:, 1:]).masked_fill(~stable, 0.)
    peak, index = sustained.max(dim=1)
    bucket = signed_axis[:, :-1].gather(1, index[:, None]).squeeze(1)
    return bucket.masked_fill(peak < sin(radians(10.)), -1)


class SequenceReplay:
    def __init__(self, capacity, storage_device=None, deduplicate_goals=False):
        self.capacity = capacity
        self.total = 0
        self.data = {}
        self.storage_device = storage_device
        self.deduplicate_goals = deduplicate_goals
        self.goal_frames = {}
        self.goal_uses = {}
        self.turn_buckets = None

    def add(self, **row):
        if not self.data:
            self.training_device = (row["image"] if "image" in row else next(iter(row.values()))).device
            self.goal_fields = tuple(key for key in ("goal_image", "other_goal_image") if key in row)
            fields = self.goal_fields if self.deduplicate_goals else ()
            self.data = {key: torch.empty((self.capacity, *value.shape), dtype=value.dtype,
                                         device=self.storage_device or value.device)
                         for key, value in row.items() if key not in fields}
            if self.deduplicate_goals:
                envs = len(row["age"])
                self.goal_slots = torch.empty((self.capacity, envs), dtype=torch.long)
                self.current_goals = [-1] * envs
                self.empty_goals = {key: row[key].new_empty((0, *row[key].shape[1:]),
                                                           device=self.data["age"].device)
                                    for key in self.goal_fields}
        slot = self.total % self.capacity
        if self.deduplicate_goals:
            self._store_goals(slot, row)
        for key, dest in self.data.items():
            dest[slot].copy_(row[key])
        self.total += 1

    def _store_goals(self, slot, row):
        # A lane's goal changes only when its age resets. Keep its image until
        # the last replay row for that episode is overwritten.
        envs = len(self.current_goals)
        changed = (row["age"] == 0) if self.total else torch.ones_like(row["age"], dtype=torch.bool)
        indices = changed.nonzero().flatten()
        if indices.numel():
            frames = [row[key].index_select(0, indices).to(self.data["age"].device) for key in self.goal_fields]
            for offset, env in enumerate(indices.tolist()):
                key = self.total * envs + env
                self.current_goals[env] = key
                self.goal_frames[key] = tuple(frame[offset].clone() for frame in frames)
                self.goal_uses[key] = 0
        for key in self.current_goals:
            self.goal_uses[key] += 1
        if self.total >= self.capacity:
            for key in self.goal_slots[slot].tolist():
                self.goal_uses[key] -= 1
                if self.goal_uses[key] == 0:
                    del self.goal_frames[key]
                    del self.goal_uses[key]
        self.goal_slots[slot] = torch.tensor(self.current_goals)

    def goals(self, rows, envs):
        if not self.deduplicate_goals:
            return {key: self.data[key][rows, envs] for key in self.goal_fields}
        keys = self.goal_slots[rows.cpu(), envs.cpu()].tolist()
        if not keys:
            return self.empty_goals.copy()
        return {field: torch.stack([self.goal_frames[key][index] for key in keys])
                for index, field in enumerate(self.goal_fields)}

    def _to_training_device(self, batch):
        if self.training_device.type != "cuda":
            return {key: value.to(self.training_device) for key, value in batch.items()}
        # Pin only gathered samples. The ring itself can use pageable RAM.
        return {key: value.pin_memory().to(self.training_device, non_blocking=True) if value.device.type == "cpu"
                else value.to(self.training_device) for key, value in batch.items()}

    def future_hits(self, ticks, envs, horizon):
        # A later success belongs to this start only before its first reset.
        return self.future_events(ticks, envs, horizon, "reached", min_offset=3)

    def future_events(self, ticks, envs, horizon, event, min_offset=0):
        offsets=torch.arange(horizon,device=ticks.device)
        absolute=ticks[:,None]+offsets
        slots=absolute.remainder(self.capacity)
        before_reset=masks(self.data["done"][slots,envs[:,None]])
        observed=absolute<self.total
        return (self.data[event][slots,envs[:,None]] & before_reset & observed & (offsets[None]>=min_offset)).any(1)

    def window_starts(self, k):
        age = self.data["age"]
        earliest = max(0, self.total - self.capacity)
        candidates = torch.arange(earliest, self.total - k, device=age.device)
        starts, envs = ((candidates[:, None] - age[candidates % self.capacity]) >= earliest).nonzero(as_tuple=True)
        return candidates[starts], envs

    def measured_turn_buckets(self, starts, envs, k):
        steps = torch.arange(k, device=starts.device)
        slots = (starts[:, None] + steps) % self.capacity
        held = masks(self.data["done"][slots, envs[:, None]]) & ~self.data["drop"][slots, envs[:, None]]
        initial = self.data["raw"][..., 66:70][starts % self.capacity, envs]
        terminal = self.data["raw_terminal"][..., 66:70][slots, envs[:, None]]
        return rotation_window_buckets(initial, terminal, held)

    def continuous_windows(self, starts, envs, k):
        steps = torch.arange(k, device=starts.device)
        slots = (starts[:, None] + steps) % self.capacity
        return ~self.data["done"][slots, envs[:, None]].any(dim=1)

    def sample(self, count, k, command_targets=False, success_fraction=0., achieved_goal_horizon=49,
               drop_fraction=0., turn_fraction=0., late_fraction=0., late_age=30, age_diagnostics=None):
        starts, envs = self.window_starts(k)
        device = starts.device
        if not len(starts):
            raise RuntimeError("Replay has no segment with a retained episode start")
        ages = late = None
        if late_fraction or age_diagnostics is not None:
            ages = self.data["age"][starts % self.capacity, envs]
            late = ages >= late_age
        late_starts = late.nonzero().flatten() if late_fraction else None

        def draw(size, candidates=None):
            if candidates is None:
                pick = torch.randint(len(starts), (size,), device=device)
                eligible = late_starts
            else:
                pick = candidates[torch.randint(len(candidates), (size,), device=device)]
                eligible = candidates[late[candidates]] if late_fraction else None
            quota = round(size * late_fraction)
            if quota and len(eligible):
                pick[:quota] = eligible[torch.randint(len(eligible), (quota,), device=device)]
            return pick

        pick = draw(count)
        prioritized = 0
        if success_fraction:
            good=self.future_hits(starts,envs,k).nonzero().flatten()
            if len(good):
                prioritized=round(count*success_fraction)
                pick[:prioritized] = draw(prioritized, good)
        if drop_fraction:
            dropped = self.future_events(starts, envs, k, "drop").nonzero().flatten()
            quota = min(round(count * drop_fraction), count - prioritized)
            if len(dropped) and quota:
                pick[prioritized:prioritized + quota] = draw(quota, dropped)
                prioritized += quota
        if turn_fraction:
            if self.turn_buckets is None or self.turn_buckets[:2] != (self.total, k):
                self.turn_buckets = (self.total, k, self.measured_turn_buckets(starts, envs, k))
            buckets = self.turn_buckets[2]
            eligible = (buckets >= 0).nonzero().flatten()
            quota = min(round(count * turn_fraction), count - prioritized)
            if len(eligible) and quota:
                groups = buckets[eligible]
                available = groups.unique()
                order = available[torch.randperm(len(available), device=device)]
                reserved = pick[prioritized:prioritized + quota]
                for offset, group in enumerate(order[:quota]):
                    candidates_in_group = eligible[groups == group]
                    destination = reserved[offset::len(available)]
                    destination.copy_(draw(len(destination), candidates_in_group))
        if age_diagnostics is not None:
            age_diagnostics["model_start_age_mean"] = ages[pick].float().mean()
            age_diagnostics["model_late_window_fraction"] = late[pick].float().mean()
        batch = self.sequence_batch(starts[pick], envs[pick], k, command_targets, achieved_goal_horizon)
        if turn_fraction:
            batch["model_rotation_bucket"] = buckets[pick].to(self.training_device)
        return batch

    def sequence_batch(self, starts, envs, k, command_targets=False, achieved_goal_horizon=49):
        age = self.data["age"]
        ages = age[starts % self.capacity, envs]
        prefix = torch.arange(-int(ages.max()), 0, device=age.device)
        prefix_rows = (starts[:, None] + prefix) % self.capacity
        rows = (starts[:, None] + torch.arange(k + 1, device=age.device)) % self.capacity
        batch = {key: self.data[key][rows, envs[:, None]] for key in
                 ("image", "prop", "state", "target", "action", "done", "drop", "reached", "reward")}
        batch.update(self.goals(starts % self.capacity, envs))
        for key in ("goal_q", "info", "hold"):
            batch[key] = self.data[key][starts % self.capacity, envs]
        batch["hold_sequence"]=self.data["hold"][rows,envs[:,None]]
        if "servo" in self.data:
            batch["servo"]=self.data["servo"][rows,envs[:,None]]
        if "contact" in self.data:
            batch["contact"]=self.data["contact"][rows,envs[:,None]]
        if "contact_angular_impulse" in self.data:
            batch["contact_angular_impulse"] = self.data["contact_angular_impulse"][rows, envs[:, None]]
        if command_targets:
            current=self.data["raw"][rows,envs[:,None]]
            terminal=self.data["raw_terminal"][rows,envs[:,None]]
            bias=batch["prop"][...,:21]-current[...,:21]
            batch["command"]=current[...,42:63]
            batch["command_error"]=batch["command"]-batch["prop"][...,:21]
            batch["next_command"]=terminal[...,42:63]
            batch["next_command_error"]=batch["next_command"]-terminal[...,:21]-bias
        if "other_goal_q" in self.data:
            batch["other_goal_q"] = self.data["other_goal_q"][starts % self.capacity, envs]
        batch["prefix_image"] = self.data["image"][prefix_rows, envs[:, None]]
        batch["prefix_prop"] = self.data["prop"][prefix_rows, envs[:, None]]
        batch["prefix_valid"] = prefix[None, :] >= -ages[:, None]
        if self.training_device.type == "cpu":
            nlanes = age.size(1)
            batch["image_replay_ids"] = rows * nlanes + envs[:, None]
            batch["prefix_image_replay_ids"] = prefix_rows * nlanes + envs[:, None]
        if "goal_camera_pos" in self.data:
            batch.update(self.achieved_goals(starts, envs, achieved_goal_horizon))
        return self._to_training_device(batch)

    def _achieved_windows(self, starts, envs, horizon):
        # An achieved target is useful only while the same object is still grasped.
        ticks = starts[:, None] + torch.arange(min(horizon, max(2, self.capacity)), device=starts.device)
        slots = ticks % self.capacity
        limit = ticks < self.total
        done = self.data["done"][slots, envs[:, None]]
        live = masks(done) & ~self.data["drop"][slots, envs[:, None]] & limit
        future = self.data["raw_terminal"][..., 66:70][slots, envs[:, None]]
        initial = self.data["raw"][starts % self.capacity, envs, 66:70]
        cos_half = (future[:, :-1] * initial[:, None]).sum(-1).abs()
        # 18--65 degrees away, stable for two frames, within 35 mm of the window's starting grasp.
        pos = self.data["target"][..., 42:45][slots, envs[:, None]]
        pos0 = self.data["state"][starts % self.capacity, envs, 42:45]
        close = (pos - pos0[:, None]).norm(dim=-1) < .035
        steady = (future[:, :-1] * future[:, 1:]).sum(-1).abs() > .99875
        eligible = (live[:, :-1] & live[:, 1:] & close[:, :-1] & close[:, 1:]
                    & (cos_half < .98769) & (cos_half > .84339) & steady)
        return eligible, initial, future

    def achieved_goals(self, starts, envs, horizon=49):
        eligible, initial, future = self._achieved_windows(starts, envs, horizon)
        score = torch.rand(eligible.shape, device=starts.device).masked_fill(~eligible, -1.)
        ix = score.argmax(1)
        row = torch.arange(len(starts), device=starts.device)
        data = {key: self.data[key][starts % self.capacity, envs] for key in (
            "goal_object", "goal_material", "goal_camera_pos", "goal_camera_quat", "goal_rgba")}
        return dict(data, start_quat=initial, achieved_valid=eligible.any(1), achieved_quat=future[row, ix],
                    achieved_rot6=self.data["target"][(starts + ix) % self.capacity, envs, -6:])

    def sample_resets(self, count):
        age = self.data["age"]
        earliest = max(0, self.total - self.capacity)
        rows = torch.arange(earliest,self.total,device=age.device).remainder(self.capacity)
        ticks, envs = (age[rows] == 0).nonzero(as_tuple=True)
        if not len(ticks):
            return None
        chosen = torch.randint(len(ticks),(count,),device=age.device)
        return self._to_training_device(
            {key: self.data[key][rows[ticks[chosen]], envs[chosen]] for key in ("image", "prop", "state")})

    def sample_actor_starts(self, count, reset_fraction, recent_ticks=64, public_only=False, relabel_goal=None,
                            reward_reference=False,success_fraction=0.,success_horizon=20,achieved_start_fraction=0.,
                            achieved_goal_horizon=49, history_encoder=None, history_steps=0,
                            history_diagnostics=None, late_start_fraction=0., late_start_age=30):
        """Sample recent individual observations, retaining their actual causal pre-observation memory."""
        age=self.data["age"]
        times=torch.arange(max(0,self.total-min(self.capacity,recent_ticks)),self.total,device=age.device)
        time_grid,envs=torch.meshgrid(times,torch.arange(age.size(1),device=age.device),indexing="ij")
        time_grid,envs=time_grid.flatten(),envs.flatten()
        rows=time_grid.remainder(self.capacity)
        order=torch.randperm(len(rows),device=age.device)
        reset_order=order[age[rows[order],envs[order]]==0][:round(count*reset_fraction)]
        keep=torch.ones_like(order,dtype=torch.bool)
        keep[reset_order]=False
        favored=order[:0]
        if success_fraction:
            good=self.future_hits(time_grid,envs,success_horizon)
            want=min(round(count*success_fraction),count-len(reset_order))
            favored=order[(keep & good)[order]][:want]
            keep[favored]=False
        achieved = order[:0]
        remaining = count - len(reset_order) - len(favored)
        ages = age[rows, envs]
        late = ages >= late_start_age
        needed = (round(count * late_start_fraction) - int(late[favored].sum())) if late_start_fraction else 0

        def choose(pool, size, minimum):
            if minimum <= 0:
                return pool[:size]
            eligible = late[pool]
            reserved = eligible & (eligible.cumsum(0) <= min(size, minimum))
            return torch.cat((pool[reserved], pool[~reserved]))[:size]

        if achieved_start_fraction and remaining:
            pool = order[keep[order]]
            eligible, _, _ = self._achieved_windows(time_grid[pool], envs[pool], achieved_goal_horizon)
            want = min(round(count * achieved_start_fraction), remaining)
            achieved = choose(pool[eligible.any(1)], want, needed)
            keep[achieved] = False
            if needed > 0:
                needed -= int(late[achieved].sum())
        ordinary = choose(order[keep[order]], remaining - len(achieved), needed)
        take = torch.cat((reset_order, favored, achieved, ordinary))
        if history_diagnostics is not None:
            history_diagnostics["actor_start_age_mean"] = ages[take].float().mean()
            history_diagnostics["actor_late_start_fraction"] = late[take].float().mean()
        row,env=rows[take],envs[take]
        batch = self.goals(row, env)
        if public_only:
            batch.update({key: self.data[key][row, env] for key in ("collected_memory", "public_reset_latent")})
            for key in ("image","prop"):
                batch[key]=self.data[key][row,env].unsqueeze(1)
            batch = self._to_training_device(batch)
            if history_steps:
                self.refresh_actor_memory(batch, history_encoder, time_grid[take], env,
                                          history_steps, history_diagnostics)
            refs=None
            if reward_reference:
                # The commanded rotation defines the desired goal. It never enters the sensor batch.
                refs = list(self._to_training_device(
                    {key: self.data[key][row, env] for key in ("reward_reference", "other_reward_reference")}).values())
            if relabel_goal is not None:
                targets = self.achieved_goals(time_grid[take], env, achieved_goal_horizon)
                relabel_goal(batch, self._to_training_device(targets), refs)
            if refs is not None:
                return batch,torch.cat(refs)
            return batch
        direct=("goal_q","info","hold","collected_memory","other_goal_q")
        batch.update({key:self.data[key][row,env] for key in direct if key in self.data})
        for key in ("image","prop","state","servo"):
            if key in self.data:
                batch[key]=self.data[key][row,env].unsqueeze(1)
        if "goal_camera_pos" in self.data:
            batch.update(self.achieved_goals(time_grid[take], env, achieved_goal_horizon))
        return self._to_training_device(batch)

    @torch.no_grad()
    def refresh_actor_memory(self, batch, encoder, starts, envs, steps, diagnostics=None):
        """Re-encode causal observations under the current encoder before latent imagination."""
        earliest = max(0, self.total - self.capacity)
        ages = self.data["age"][starts % self.capacity, envs]
        resets = starts - ages
        begins = (starts - steps).maximum(resets).clamp_min(earliest)
        offsets = torch.arange(-steps, 0, device=starts.device)
        history = starts[:, None] + offsets
        valid = history >= begins[:, None]
        lanes = envs[:, None].expand_as(history)
        rows = history[valid] % self.capacity
        retained = resets >= earliest
        reset_rows = resets[retained] % self.capacity
        reset_lanes = envs[retained]
        nlanes = self.data["age"].size(1)
        # Starts from the same lane often share past frames and the episode reset.
        frame_keys = torch.cat((rows * nlanes + lanes[valid], reset_rows * nlanes + reset_lanes))
        unique_frames, inverse = torch.unique(frame_keys, return_inverse=True)
        frame_rows, frame_lanes = unique_frames // nlanes, unique_frames % nlanes
        history_count = len(rows)
        data = self._to_training_device(dict(
            seed=self.data["collected_memory"][begins % self.capacity, envs],
            image=self.data["image"][frame_rows, frame_lanes],
            prop=self.data["prop"][frame_rows, frame_lanes],
            valid=valid, retained=retained, begins_at_reset=begins == resets,
            history_index=inverse[:history_count], reset_index=inverse[history_count:],
        ))
        memory = data["seed"].masked_fill(data["begins_at_reset"][:, None], 0.)
        if len(unique_frames):
            visual = encode_replay_frames(encoder, data["image"], image_batch_size=64)
        else:
            visual = memory.new_empty((0, encoder.memory.input_size - 63))
        if history_count:
            features = memory.new_zeros(len(starts), steps, encoder.memory.input_size - 63)
            features[data["valid"]] = visual[data["history_index"]]
            proprio = memory.new_zeros(len(starts), steps, 63)
            proprio[data["valid"]] = data["prop"][data["history_index"]]
            for tick in range(steps):
                updated = encoder.fuse(features[:, tick], proprio[:, tick], memory)
                memory = torch.where(data["valid"][:, tick, None], updated, memory)
        reset = batch["public_reset_latent"].clone()
        if len(reset_rows):
            index = data["reset_index"]
            reset[data["retained"]] = encoder.fuse(visual[index], data["prop"][index],
                                                    torch.zeros_like(reset[data["retained"]]))
        if diagnostics is not None:
            for name, refreshed, cached in (("actor_memory_refresh_rms", memory, batch["collected_memory"]),
                                            ("actor_reset_refresh_rms", reset, batch["public_reset_latent"])):
                diagnostics[name] = (refreshed - cached).square().mean().sqrt()
            diagnostics["actor_history_frames"] = data["valid"].float().sum(dim=1).mean()
            diagnostics["actor_refresh_encoded_frames"] = memory.new_tensor(float(len(unique_frames)))
        batch.update(collected_memory=memory, public_reset_latent=reset)


class RecordedTurnReplay:
    """Read measured public trajectories for Stage 2 after their online buffers expire."""

    def __init__(self, directory, horizon, device):
        self.shards = []
        self.horizon = horizon
        seeds = set()
        for path in sorted(directory.glob("motion_*.pt")):
            archive = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            meta, data, windows = archive["meta"], archive["data"], archive["windows"]
            if (meta["horizon"] != horizon or meta["seed"] in seeds or meta["nominal_dynamics"]
                    or meta["object_name"] is not None or meta["goal_range_deg"] != [25., 55.]):
                raise ValueError(f"Incompatible turn recording {path}")
            seeds.add(meta["seed"])
            if not len(windows):
                continue
            if windows.ndim != 2 or windows.size(1) != 3 or windows.dtype != torch.long:
                raise ValueError(f"Expected start, lane and signed axis in {path}")
            steps, lanes = data["age"].shape
            ticks, envs, axes = windows.unbind(1)
            if ((envs < 0) | (envs >= lanes) | (ticks < 0) | (ticks + horizon >= steps)
                    | (axes < 0) | (axes >= 6)).any() or (data["age"][ticks, envs] > ticks).any():
                raise ValueError(f"Missing current state or public reset history in {path}")
            replay = SequenceReplay(steps, storage_device="cpu")
            replay.total, replay.data = steps, data
            replay.training_device = torch.device(device)
            replay.goal_fields = ()
            windows = windows[replay.continuous_windows(ticks, envs, horizon)]
            if len(windows):
                self.shards.append((replay, windows, windows[:, 2].unique()))
        if not self.shards:
            raise ValueError(f"No measured signed turn windows in {directory}")

    def sample(self, count):
        replay, windows, present = self.shards[int(torch.randint(len(self.shards), ()))]
        order = present[torch.randperm(len(present))]
        selected = windows.new_empty((count, 3))
        for offset, axis in enumerate(order[:count]):
            source = windows[windows[:, 2] == axis]
            destination = selected[offset::len(present)]
            destination.copy_(source[torch.randint(len(source), (len(destination),))])
        ticks, lanes, _ = selected.unbind(1)
        return replay.sequence_batch(ticks, lanes, self.horizon)


class ClippedActuation(nn.Module):
    """Project a requested action through the encoder-frame servo rule using decoded latent estimates."""

    def __init__(self, head, delta_min, delta_max, lead, lower, upper, mix, projection=0.):
        super().__init__()
        self.head = head
        self.project_commands = float(projection) > 0.
        for name, value in (("delta_min", delta_min), ("delta_max", delta_max), ("lead", lead),
                            ("lower", lower), ("upper", upper), ("mix", mix), ("projection", projection)):
            self.register_buffer(name, torch.as_tensor(value).detach().float().clone())

    def action_and_target(self, latent, action, center, scale):
        estimate = self.head(latent)
        decoded_target = estimate[..., :21] * scale + center
        measured_angle = decoded_target - .05 * estimate[..., 21:]
        previous = decoded_target.clamp(self.lower, self.upper)
        span = self.delta_max - self.delta_min
        candidate = previous + self.delta_min + .5 * (action.clamp(-1., 1.) + 1.) * span
        bounded = candidate.clamp(measured_angle - self.lead, measured_angle + self.lead)
        bounded = bounded.clamp(self.lower, self.upper)
        effective = (2. * (bounded - previous - self.delta_min) / span - 1.).clamp(-1., 1.)
        return torch.lerp(action, effective, self.mix), (bounded - center) / scale

    def forward(self, latent, action, center, scale):
        return self.action_and_target(latent, action, center, scale)[0]

    def carry_target(self, latent, target, editable, integrated_rotation):
        # Correct only the component of the latent that changes the known command readout.
        weight = self.head.weight[:21].detach() * editable
        if integrated_rotation:
            weight[:, -9:] = 0.
        gram = weight @ weight.mT
        gram = gram + .001 * torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
        error = target - self.head(latent)[..., :21]
        coefficients = torch.linalg.solve_ex(gram, error.reshape(-1, 21).mT).result.mT.reshape_as(error)
        return latent + self.projection * (coefficients @ weight)


def normalized_mlp(input_size, hidden, output_size):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_size, width), nn.LayerNorm(width), nn.SiLU()))
        input_size = width
    return nn.Sequential(*layers, nn.Linear(input_size, output_size))


def hidden_widths(weights, prefix=""):
    layers = []
    for name, value in weights.items():
        if not name.startswith(prefix):
            continue
        index, _, field = name[len(prefix):].partition(".")
        if index.isdigit() and field == "weight" and value.ndim == 2:
            layers.append((int(index), value.size(0)))
    return tuple(width for _, width in sorted(layers)[:-1])


class ActionResponse(nn.Module):
    """A state-dependent action residual in a fixed latent subspace."""

    def __init__(self, basis, hidden=96, action_dim=21):
        super().__init__()
        self.register_buffer("basis", basis.detach().clone())
        self.state = nn.Sequential(nn.Linear(basis.size(1), hidden), nn.LayerNorm(hidden), nn.Tanh())
        self.action = nn.Linear(action_dim, hidden, bias=False)
        self.output = nn.Linear(hidden, basis.size(0), bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, state, action):
        response = self.action(action) * (1. + self.state(state))
        return self.output(response) @ self.basis


class ActionHistoryProjection(nn.Module):
    """Carry the scheduled public commands inside the predicted latent state."""

    def __init__(self, readout, bias, correction, gain, retention=None):
        super().__init__()
        self.register_buffer("readout", readout.detach().clone())
        self.register_buffer("bias", bias.detach().clone())
        self.register_buffer("correction", correction.detach().clone())
        self.register_buffer("gain", readout.new_tensor(float(gain)))
        if retention is not None:
            self.register_buffer("retention", retention.detach().clone())

    def expected(self, state, action):
        previous = (state @ self.readout + self.bias).clamp(-1., 1.)
        if hasattr(self, "retention"):
            traces = previous.unflatten(-1, (-1, 21))
            return torch.lerp(action.unsqueeze(-2), traces, self.retention[:, None]).flatten(-2)
        return torch.cat((action, previous[..., :-21]), dim=-1)

    def forward(self, state, future, action, expected=None):
        if expected is None:
            expected = self.expected(state, action)
        predicted = future @ self.readout + self.bias
        return future + self.gain * ((expected - predicted) @ self.correction)


class LatentWorld(nn.Module):
    def __init__(self, contact_conditioned=False, *, latent_dim=256, transition_hidden=(384,),
                 decoder_hidden=(256,), unbounded_residual=False):
        super().__init__()
        self.latent_dim = latent_dim
        self.transition = normalized_mlp(latent_dim + 21, transition_hidden, latent_dim)
        self.decoder = normalized_mlp(latent_dim, decoder_hidden, 58)
        if unbounded_residual:
            self.register_buffer("linear_residual", torch.empty(0))
            nn.init.zeros_(self.transition[-1].weight)
            nn.init.zeros_(self.transition[-1].bias)
        nn.init.constant_(self.decoder[-1].bias[-1:], -4)
        self.register_buffer("center", torch.zeros(57))
        self.register_buffer("scale", torch.ones(57))
        self.register_buffer("evolving",torch.ones(latent_dim))
        self.contact_conditioned=contact_conditioned
        if contact_conditioned:
            self.contact_logits=nn.Linear(latent_dim,6)
            self.action_embed=nn.Linear(21,128,bias=False)
            self.state_gain=nn.Linear(latent_dim,128)
            self.action_effect=nn.Linear(128,latent_dim,bias=False)
            nn.init.zeros_(self.action_effect.weight)
            self.register_buffer("finger",torch.tensor([0]*5+[1]*4+[2]*4+[3]*4+[4]*4))

    @classmethod
    def from_weights(cls, weights, *, contact_conditioned=None):
        saved_contact = "contact_logits.weight" in weights
        model = cls(saved_contact if contact_conditioned is None else contact_conditioned,
                    latent_dim=weights["decoder.0.weight"].size(1),
                    transition_hidden=hidden_widths(weights, "transition."),
                    decoder_hidden=hidden_widths(weights, "decoder."),
                    unbounded_residual="linear_residual" in weights)
        if "residual_step_gain" in weights:
            model.set_residual_step_gain(float(weights["residual_step_gain"]))
        model.load_state_dict(weights, strict=not (contact_conditioned and not saved_contact))
        return model

    @torch.no_grad()
    def set_residual_step_gain(self, value):
        """Set a diagnostic residual step bound while retaining legacy checkpoint defaults."""
        if not 0. < value <= 1.:
            raise ValueError("The residual step gain must be in (0, 1]")
        if hasattr(self, "residual_step_gain"):
            self.residual_step_gain.fill_(value)
        else:
            self.register_buffer("residual_step_gain", self.center.new_tensor(value))

    def integrate_rotation(self, dt):
        """Give nine recurrent coordinates an angular-velocity and rotation interpretation."""
        if dt <= 0 or not (self.evolving[-9:] == 1).all():
            raise ValueError("Rotation integration needs a positive period and nine evolving coordinates")
        self.register_buffer("rotation_dt", self.center.new_tensor(dt))

    def rotation_columns(self, z):
        identity = z.new_tensor([1., 0., 0., 0., 1., 0.])
        return identity + 2 * z[..., -6:]

    def configure_actuation(self, head, calibration, mix, projection=0.):
        if (calibration["frame"] != "EncoderFrameDeltaAction" or not calibration["clip_to_joint_limits"]
                or calibration["lead"] is None or not all(value == 1. for value in calibration["ema_alpha"])):
            raise ValueError("The bounded latent transition requires encoder-frame clipping without an action EMA")
        keys = ("delta_min", "delta_max", "lead", "lower", "upper")
        values = {key: self.center.new_tensor(calibration[key]).reshape(-1) for key in keys}
        if (not 0. < mix <= 1. or not 0. <= projection <= 1.
                or any(value.numel() not in (1, 21) or not torch.isfinite(value).all()
                                     for value in values.values())
                or (values["delta_max"] <= values["delta_min"]).any() or (values["lead"] <= 0).any()
                or (values["upper"] <= values["lower"]).any()):
            raise ValueError("Invalid static joint actuator calibration")
        self.actuation = ClippedActuation(head, **values, mix=mix, projection=projection).to(self.center)

    def enable_contact_impulse(self):
        """Predict per-finger angular impulse from latent state and action."""
        if hasattr(self, "impulse_head"):
            return
        self.impulse_head = nn.Sequential(nn.Linear(self.latent_dim + 21, 192), nn.SiLU(), nn.Linear(192, 18)).to(self.center)
        self.impulse_effect = nn.Linear(18, self.latent_dim, bias=False).to(self.center)
        nn.init.zeros_(self.impulse_head[-1].weight)
        nn.init.zeros_(self.impulse_head[-1].bias)
        nn.init.zeros_(self.impulse_effect.weight)

    def enable_contact_geometry(self):
        if not hasattr(self, "contact_geometry_readout"):
            from contact_geometry import ContactGeometryReadout
            self.contact_geometry_readout = ContactGeometryReadout(self.latent_dim).to(self.center)

    def enable_contact_action(self, basis):
        """Install an action response using only contacts predicted from the latent."""
        if (basis.ndim != 2 or basis.size(1) != self.latent_dim or not 0 < basis.size(0) <= self.latent_dim
                or not torch.isfinite(basis).all()):
            raise ValueError("Expected a finite rotation subspace with the world model's latent width")
        from contact_geometry import ContactActionResidual
        self.enable_contact_geometry()
        self.contact_action = ContactActionResidual(basis.to(self.center)).to(self.center)

    def enable_action_response(self, basis, action_dim=21):
        if (basis.ndim != 2 or basis.size(1) != self.latent_dim or not 0 < basis.size(0) <= self.latent_dim
                or not torch.isfinite(basis).all()):
            raise ValueError("Expected a finite action subspace with the world model's latent width")
        if action_dim != 21 and (not hasattr(self, "action_history_projection")
                or not hasattr(self.action_history_projection, "retention")
                or action_dim != 21 + self.action_history_projection.readout.size(1)):
            raise ValueError("An expanded action response requires its exponential action traces")
        self.action_response = ActionResponse(basis.to(self.center), action_dim=action_dim).to(self.center)

    def enable_action_history_projection(self, readout, bias, correction, gain, retention=None):
        if (readout.ndim != 2 or readout.size(0) != self.latent_dim or not readout.size(1)
                or readout.size(1) % 21 or correction.shape != readout.mT.shape
                or bias.shape != (readout.size(1),) or not 0. < float(gain) <= 1.
                or not all(torch.isfinite(value).all() for value in (readout, bias, correction))):
            raise ValueError("Expected a finite action history readout and latent correction")
        if retention is not None:
            retention = torch.as_tensor(retention, device=self.center.device, dtype=self.center.dtype)
            if (retention.shape != (readout.size(1) // 21,) or not torch.isfinite(retention).all()
                    or not ((0. < retention) & (retention < 1.)).all()):
                raise ValueError("Each exponential action trace requires a retention strictly between zero and one")
        self.action_history_projection = ActionHistoryProjection(readout.to(self.center), bias.to(self.center),
                                                                 correction.to(self.center), gain, retention)

    def step(self, state, action, *, return_impulse=False, return_net_impulse=False):
        if return_impulse and return_net_impulse:
            raise ValueError("Select per-group or net impulse output")
        scheduled = action
        target = None
        if hasattr(self, "actuation"):
            action, target = self.actuation.action_and_target(state, action, self.center[:21], self.scale[:21])
        inputs = torch.cat((state,action),dim=-1)
        delta = self.transition(inputs)
        traces = None
        if hasattr(self, "action_response"):
            response_action = action
            if self.action_response.action.in_features != action.size(-1):
                traces = self.action_history_projection.expected(state, scheduled)
                response_action = torch.cat((action, traces), dim=-1)
            delta = delta + self.action_response(state, response_action)
        if self.contact_conditioned:
            gate=self.contact_logits(state).sigmoid().index_select(-1,self.finger)
            drive=self.action_embed(action*gate)*(1+self.state_gain(state).tanh())
            delta=delta+self.action_effect(drive.tanh())
        net_impulse = None
        if hasattr(self, "contact_action"):
            contact_delta, net_impulse = self.contact_action(state, action, self.contact_geometry_readout(state))
            delta = delta + contact_delta
        impulse = None
        if hasattr(self, "impulse_head"):
            impulse = self.impulse_head(inputs)
            delta = delta + self.impulse_effect(impulse.tanh())
        residual = delta.tanh()
        movement = delta if hasattr(self, "linear_residual") else residual
        step_gain = self.residual_step_gain if hasattr(self, "residual_step_gain") else 0.15
        next_state = state + step_gain * movement * self.evolving
        if hasattr(self, "action_history_projection"):
            next_state = self.action_history_projection(state, next_state, scheduled, traces)
        integrated = hasattr(self, "rotation_dt")
        if integrated:
            from in_hand_rotation_mjlab.world_model.model import quat_exp
            omega = state[..., -9:-6]
            next_omega = .75 * omega + .5 * residual[..., -9:-6]
            # Six rad/s per latent unit. Learn the sub-tick correction to the trapezoidal integral.
            turn = self.rotation_dt * (3 * (omega + next_omega) + 2 * residual[..., -6:-3])
            quat = quat_exp(turn).unsqueeze(-2)
            columns = self.rotation_columns(state).unflatten(-1, (2, 3))
            v = quat[..., 1:].expand_as(columns)
            cross = 2 * torch.linalg.cross(v, columns)
            change = quat[..., :1] * cross + torch.linalg.cross(v, cross)
            rotation = state[..., -6:] + .5 * change.flatten(-2)
            next_state = torch.cat((next_state[..., :-9], next_omega, rotation), dim=-1)
        if target is not None and self.actuation.project_commands:
            next_state = self.actuation.carry_target(next_state, target, self.evolving, integrated)
        if return_impulse:
            if impulse is None:
                raise ValueError("Contact impulse supervision requires the latent impulse head")
            return next_state, impulse.unflatten(-1, (6, 3))
        if return_net_impulse:
            if net_impulse is None:
                raise ValueError("Net impulse output requires the contact action residual")
            return next_state, net_impulse
        return next_state

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        # Earlier checkpoints predict all channels. A reset reference has a zero residual.
        key=prefix+"evolving"
        if key not in state_dict:
            state_dict[key]=torch.ones_like(self.evolving)
        dt_key = prefix + "rotation_dt"
        if dt_key in state_dict and not hasattr(self, "rotation_dt"):
            self.register_buffer("rotation_dt", self.center.new_zeros(()))
        if prefix + "impulse_head.0.weight" in state_dict and not hasattr(self, "impulse_head"):
            with torch.random.fork_rng(devices=[]):
                self.enable_contact_impulse()
        if prefix + "contact_geometry_readout.geometry.0.weight" in state_dict:
            with torch.random.fork_rng(devices=[]):
                self.enable_contact_geometry()
        contact_key = prefix + "contact_action.basis"
        if contact_key in state_dict and not hasattr(self, "contact_action"):
            with torch.random.fork_rng(devices=[]):
                self.enable_contact_action(state_dict[contact_key])
        history_prefix = prefix + "action_history_projection."
        if history_prefix + "readout" in state_dict and not hasattr(self, "action_history_projection"):
            self.enable_action_history_projection(*(state_dict[history_prefix + key]
                                                    for key in ("readout", "bias", "correction", "gain")),
                                                  retention=state_dict.get(history_prefix + "retention"))
        response_key = prefix + "action_response.basis"
        if response_key in state_dict and not hasattr(self, "action_response"):
            with torch.random.fork_rng(devices=[]):
                width = state_dict[prefix + "action_response.action.weight"].size(1)
                self.enable_action_response(state_dict[response_key], action_dim=width)
        actuator_prefix = prefix + "actuation."
        if actuator_prefix + "mix" in state_dict:
            projection_key = actuator_prefix + "projection"
            if projection_key not in state_dict:
                state_dict[projection_key] = self.center.new_zeros(())
            if not hasattr(self, "actuation"):
                values = {key: state_dict[actuator_prefix + key]
                          for key in ("delta_min", "delta_max", "lead", "lower", "upper", "mix", "projection")}
                with torch.random.fork_rng(devices=[]):
                    self.actuation = ClippedActuation(nn.Linear(self.latent_dim, 42), **values).to(self.center)
            else:
                self.actuation.project_commands = float(state_dict[projection_key]) > 0.
        super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)

    def preserve_reference(self,memory):
        channels=(self.evolving==0).nonzero().flatten()
        if not channels.numel():
            return None
        gates=torch.cat([channels+i*memory.hidden_size for i in range(3)])
        rows=[(p,p.detach().index_select(0,gates).clone()) for p in memory.parameters()]
        @torch.no_grad()
        def restore():
            for p,original in rows:
                p.index_copy_(0,gates,original)
        return restore

    def decode(self, z):
        value = self.decoder(z)
        physical = value[..., :57] * self.scale + self.center
        if hasattr(self, "rotation_dt"):
            physical = torch.cat((physical[..., :48], 6*z[..., -9:-6], self.rotation_columns(z)), dim=-1)
        return physical, value[..., 57]

    @torch.no_grad()
    def calibrate(self, samples):
        floor = samples.new_tensor([0.10]*21 + [0.5]*21 + [0.01]*3 + [0.05]*3 + [0.3]*3 + [0.15]*6)
        self.center.copy_(samples.mean(0))
        self.scale.copy_(samples.std(0, unbiased=False).maximum(floor))


def critic_network(goal_dim=128, *, latent_dim=256, hidden=(192,)):
    return normalized_mlp(latent_dim + goal_dim, hidden, 1)


def encode_replay_frames(encoder, frames, replay_ids=None, image_batch_size=None):
    """Share visual features for repeated visits to the same recorded frame in this batch."""
    restore = None
    if replay_ids is not None:
        keys, inverse = torch.unique(replay_ids.flatten(), return_inverse=True)
        if len(keys) < len(frames):
            positions = torch.arange(len(frames), device=frames.device)
            last = positions.new_zeros(len(keys))
            last.scatter_reduce_(0, inverse, positions, reduce="amax")
            frames = frames.index_select(0, last)
            restore = inverse
    if image_batch_size is None:
        features = encoder.encode_image(unpack_image(frames))
    else:
        features = torch.cat([encoder.encode_image(unpack_image(chunk)) for chunk in frames.split(image_batch_size)])
    return features if restore is None else features.index_select(0, restore)


@torch.no_grad()
def initial_memory(encoder, batch):
    if "collected_memory" in batch:
        return batch["collected_memory"]
    valid = batch["prefix_valid"]
    b, n = valid.shape
    h = batch["prop"].new_zeros((b, encoder.memory.hidden_size))
    if not n:
        return h
    features = h.new_zeros(b, n, encoder.memory.input_size - 63)
    inputs = batch["prefix_image"][valid]
    replay_ids = batch.get("prefix_image_replay_ids")
    if replay_ids is not None:
        replay_ids = replay_ids[valid]
    features[valid] = encode_replay_frames(encoder, inputs, replay_ids, image_batch_size=64)
    for t in range(n):
        candidate = encoder.fuse(features[:, t], batch["prefix_prop"][:, t], h)
        h = torch.where(valid[:, t, None], candidate, h)
    return h


def sequence_states(encoder, batch, *, image_batch_size=None):
    image = batch["image"]
    b, length = image.shape[:2]
    h = initial_memory(encoder, batch)
    features = encode_replay_frames(encoder, image.flatten(0, 1), batch.get("image_replay_ids"), image_batch_size)
    features = features.reshape(b, length, -1)
    states = []
    for feat, prop in zip(features.unbind(1), batch["prop"].unbind(1)):
        h = encoder.fuse(feat, prop, h)
        states.append(h)
    return torch.stack(states, dim=1)


def masks(done):
    return torch.cat((torch.ones_like(done[:, :1]), (~done[:, :-1]).cumprod(1).bool()), 1)


def sensor_action_consistency(reference, encoder, observed, batch):
    """Keep the warm-start motor response stable as Stage 2 refines what the GRU encodes."""
    goal_image = unpack_image(batch["goal_image"])
    def commands(states, goal):
        goals=goal[:,None].expand(-1,states.size(1),-1)
        return reference.actor(states,goals)[0]
    with torch.no_grad():
        old_states=sequence_states(reference.encoder,batch)
        target=commands(old_states,reference.encode_goal(goal_image))
    prediction=commands(observed,encoder.encode_goal(goal_image))
    return average((target-prediction).square().mean(-1),masks(batch["done"]))


def average(value, mask):
    return torch.where(mask, value, 0.).sum() / mask.sum().clamp_min(1)


def angular_velocity_rollout_loss(initial,future,truth_initial,truth_future,valid,dt):
    """The decoder's palm-frame angular velocity integrates to its change of orientation."""
    from in_hand_rotation_mjlab.world_model.model import quat_exp
    from so3_task import quat_mul
    from task_adapter import geodesic_error, matrix_to_quat, relative_quat, rot6d_to_matrix
    def orient(state):
        return matrix_to_quat(rot6d_to_matrix(state[...,-6:]))
    speeds=torch.cat((initial[:,:1,48:51],future[...,48:51]),1)
    increments=quat_exp(.5*dt*(speeds[:,1:]+speeds[:,:-1]))
    integrated=torch.zeros_like(increments[:,0])
    integrated[:,0]=1.
    trajectory=[]
    for step in increments.unbind(1):
        integrated=quat_mul(step,integrated)
        trajectory.append(integrated)
    integrated=torch.stack(trajectory,1)
    measured=relative_quat(orient(truth_initial),orient(truth_future))
    predicted=relative_quat(orient(initial),orient(future))
    truth_error=geodesic_error(integrated,measured)
    consistency=geodesic_error(integrated,predicted)
    return average(truth_error+.5*consistency,valid)


def subtick_rotation_loss(initial, future, truth_initial, truth_future, valid, dt):
    from in_hand_rotation_mjlab.world_model.model import quat_log
    from task_adapter import matrix_to_quat, rot6d_to_matrix

    def correction(start, trajectory):
        previous = torch.cat((start[:, :1], trajectory[:, :-1]), dim=1)
        turn = rot6d_to_matrix(trajectory[..., -6:]) @ rot6d_to_matrix(previous[..., -6:]).mT
        mean_omega = .5 * (previous[..., 48:51] + trajectory[..., 48:51])
        return quat_log(matrix_to_quat(turn)) / dt - mean_omega

    diff = F.smooth_l1_loss(correction(initial, future), correction(truth_initial, truth_future),
                            beta=.35, reduction="none")
    return average(diff.mean(-1), valid)


def state_loss(world, z, target, drop, valid):
    pred, logit = world.decode(z)
    diff = (pred - target) / world.scale
    groups = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none").split((21, 21, 3, 3, 3, 6), -1)
    physical = torch.stack([g.mean(-1) for g in groups]).mean(0)
    termination = F.binary_cross_entropy_with_logits(logit, drop.float(), reduction="none")
    return average(physical + 0.2 * termination, valid)


def reset_anchor_loss(encoder, world, sample):
    prop = sample["prop"]
    z = encoder(unpack_image(sample["image"]),prop,prop.new_zeros(len(prop),encoder.memory.hidden_size))
    state, _ = world.decode(z)
    diff = (state - sample["state"]) / world.scale
    joints = F.smooth_l1_loss(diff[:,:21],torch.zeros_like(diff[:,:21]))
    palm = F.smooth_l1_loss(diff[:,42:45],torch.zeros_like(diff[:,42:45]))
    return .5*(joints+palm)


def command_memory_loss(head, world, observed, predictions, batch):
    """Supervise recoverable servo history on real states and blind action rollouts in Stage 2."""
    def target(cmd, error):
        return torch.cat(((cmd-world.center[:21])/world.scale[:21],error/.05),-1)
    valid=masks(batch["done"])
    present=target(batch["command"],batch["command_error"])
    future=target(batch["next_command"][:,:-1],batch["next_command_error"][:,:-1])
    def loss(z, expected, keep):
        error=F.smooth_l1_loss(head(z),expected,reduction="none").mean(-1)
        return average(error,keep)
    return .5*(loss(observed,present,valid)+loss(predictions,future,valid[:,:-1]))


def relative_rotation_loss(start, end, measured_start, measured_end, valid):
    from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix

    def turn(before, after):
        before = rot6d_to_matrix(before[..., -6:])
        after = rot6d_to_matrix(after[..., -6:])
        return matrix_to_quat(after @ before.mT)

    return average(geodesic_error(turn(start, end), turn(measured_start, measured_end)), valid)


class LatentTurnHead(nn.Module):
    """Stage 2 readout of ordered motion from two public or imagined latents."""

    def __init__(self, latent_dim, motion_dim=24):
        super().__init__()
        self.projection = nn.Linear(latent_dim, motion_dim, bias=False)
        self.linear = nn.Linear(latent_dim, 3, bias=False)
        pairs = torch.triu_indices(motion_dim, motion_dim, offset=1)
        self.register_buffer("pairs", pairs, persistent=False)
        self.interaction = nn.Linear(pairs.size(1), 3, bias=False)

    def forward(self, start, end):
        before, after = self.projection(start), self.projection(end)
        left, right = self.pairs
        motion = before[..., left] * after[..., right] - before[..., right] * after[..., left]
        return self.linear(end - start) + self.interaction(motion)


def measured_turn_vectors(start, end):
    from task_adapter import matrix_to_quat, quat_log, rot6d_to_matrix

    relative = rot6d_to_matrix(end[..., -6:]) @ rot6d_to_matrix(start[..., -6:]).mT
    return quat_log(matrix_to_quat(relative))


def latent_turn_losses(head, observed, imagined, measured, keep):
    """Fit the same signed relative rotation from observation and action-only branches."""
    steps = [tick for tick in (4, 8, 17) if tick <= imagined.size(1)]
    target = measured_turn_vectors(measured[:, :1], measured[:, steps])
    valid = keep[:, [tick - 1 for tick in steps]]
    weight = 1. + 3. * (target.norm(dim=-1) >= radians(20.)).to(target.dtype)
    start = observed[:, :1]

    def loss(ending):
        error = (head(start, ending) - target) / .25
        huber = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(-1)
        weighted_mask = torch.where(valid, weight, 0.)
        return (huber * weighted_mask).sum() / weighted_mask.sum().clamp_min(1)

    return loss(observed[:, steps]), loss(imagined[:, [tick - 1 for tick in steps]])


def angular_increment_loss(start, future, before, after, valid):
    """Compare each predicted turn and change in angular velocity to its measured increment."""
    from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix

    def turn(a, b):
        return matrix_to_quat(rot6d_to_matrix(b[..., -6:]) @ rot6d_to_matrix(a[..., -6:]).mT)

    previous = torch.cat((start, future[:, :-1]), dim=1)
    measured_turn = turn(before, after)
    angle = geodesic_error(turn(previous, future), measured_turn)
    identity = measured_turn.new_tensor([1., 0., 0., 0.])
    turn_scale = average(geodesic_error(identity, measured_turn).square(), valid).detach().sqrt().clamp_min(.015)
    measured_dw = after[..., 48:51] - before[..., 48:51]
    predicted_dw = future[..., 48:51] - previous[..., 48:51]
    speed_scale = average(measured_dw.square().mean(-1), valid).detach().sqrt().clamp_min(.30)
    rotation = F.smooth_l1_loss(angle / turn_scale, torch.zeros_like(angle), reduction="none")
    speed = F.smooth_l1_loss((predicted_dw - measured_dw) / speed_scale, torch.zeros_like(measured_dw),
                             reduction="none").mean(-1)
    return average(.5 * (rotation + speed), valid)


def quiet_rotation_loss(start, future, measured_start, measured_future, held):
    """Fit relative orientation in complete windows of measured near-zero rotation."""
    limit = radians(2.)
    with torch.no_grad():
        measured = measured_turn_vectors(measured_start, measured_future)
        quiet = (measured.norm(dim=-1) < limit).all(dim=-1) & held.all(dim=-1)
    loss = relative_rotation_loss(start, future, measured_start, measured_future,
                                  quiet[:, None].expand_as(held))
    return loss / limit, quiet.float().mean()


def goal_distance_loss(start, future, measured_start, measured_future, goal, held, tolerance):
    """Fit decoded motion near the task's measured orientation tolerance."""
    from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix

    start_rotation = rot6d_to_matrix(start[..., -6:])
    future_rotation = rot6d_to_matrix(future[..., -6:])
    measured_start_rotation = rot6d_to_matrix(measured_start[..., -6:])
    measured_rotation = rot6d_to_matrix(measured_future[..., -6:])
    predicted_rotation = future_rotation @ start_rotation.mT @ measured_start_rotation
    measured_distance = geodesic_error(matrix_to_quat(measured_rotation), goal[:, None])
    predicted_distance = geodesic_error(matrix_to_quat(predicted_rotation), goal[:, None])
    band = (1. - (2. / tolerance) * (measured_distance - tolerance).abs()).clamp_min(0.)
    weight = band * held
    error = (predicted_distance - measured_distance) / tolerance
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
    return (weight * loss).sum() / weight.sum().clamp_min(1.), (weight > 0.).float().mean()


def model_objective(encoder, world, batch, *, return_live=False, motion_weight=0., return_predictions=False,
                    displacement_weight=0.,kinematic_weight=0.,dt=.05,latent_mse_weight=.1,
                    observed_rotation_weight=0., visual_alignment_weight=.05, angular_increment_weight=0.,
                    diagnostics=None, latent_turn_head=None, latent_turn_weight=0., quiet_rotation_weight=0.,
                    model_goal_distance_weight=0., goal_tolerance=.25, online_contact_impulse_weight=0.):
    observed = sequence_states(encoder, batch)
    valid = masks(batch["done"])
    recon = state_loss(world, observed, batch["state"], torch.zeros_like(valid), valid)
    imagined = observed[:, 0]
    predictions = []
    impulses = []
    for action in batch["action"][:, :-1].unbind(1):
        if online_contact_impulse_weight:
            imagined, impulse = world.step(imagined, action, return_impulse=True)
            impulses.append(impulse)
        else:
            imagined = world.step(imagined, action)
        predictions.append(imagined)
    predictions = torch.stack(predictions, 1)
    pred = state_loss(world, predictions, batch["target"][:, :-1], batch["drop"][:, :-1], valid[:, :-1])
    align = average((predictions - observed[:, 1:].detach()).square().mean(-1), valid[:, 1:])
    latent_loss = latent_mse_weight * align
    if visual_alignment_weight and encoder.memory.input_size == 255:
        # For the transferred GRU, preserve the observable feature direction used by the goal comparator.
        width=getattr(encoder,"retained_visual_width",192)
        visual_alignment = 1-F.cosine_similarity(predictions[...,:width],observed[:,1:,:width].detach(),dim=-1)
        visual_loss = average(visual_alignment, valid[:,1:])
        latent_loss = latent_loss + visual_alignment_weight * visual_loss
        align = align + .5 * visual_loss
    motion = recon.new_zeros(())
    displacement = recon.new_zeros(())
    if motion_weight or displacement_weight:
        future = world.decode(predictions)[0][...,-6:]
        current = world.decode(observed[:,:1])[0][...,-6:]
    if motion_weight:
        delta = future - torch.cat((current,future[:,:-1]),1)
        actual = batch["target"][:,:-1,-6:] - batch["state"][:,:-1,-6:]
        motion = average(F.smooth_l1_loss(5*delta,5*actual,reduction="none",beta=.1).mean(-1),valid[:,:-1])
    if displacement_weight:
        displacement=relative_rotation_loss(current,future,batch["state"][:,:1],batch["target"][:,:-1],
                                            valid[:,:-1] & ~batch["drop"][:,:-1])
    observed_rotation=recon.new_zeros(())
    if observed_rotation_weight:
        sensed=world.decode(observed)[0]
        measured=batch["state"]
        observed_rotation=relative_rotation_loss(sensed[:,:1],sensed[:,1:],measured[:,:1],measured[:,1:],valid[:,1:])
        if diagnostics is not None:
            diagnostics["observed_relative_rotation_loss"] = observed_rotation.detach()
    contact=recon.new_zeros(())
    if world.contact_conditioned:
        def contact_error(z,target,keep):
            loss=F.binary_cross_entropy_with_logits(world.contact_logits(z),target.float(),reduction="none")
            return average(loss.mean(-1),keep)
        contact=(contact_error(observed,batch["contact"],valid)
                 +contact_error(predictions,batch["contact"][:,1:],valid[:,1:]))
    impulse_loss = recon.new_zeros(())
    if impulses:
        from fork_loss import contact_impulse_error

        # Online replay provides one measured action sequence per sensory start.
        held = valid[:, :-1] & ~batch["drop"][:, :-1]
        predicted_impulses = torch.stack(impulses, dim=1)
        measured_impulses = batch["contact_angular_impulse"][:, :-1]
        impulse_loss = contact_impulse_error(predicted_impulses[:, None], measured_impulses[:, None], held[:, None])
        if diagnostics is not None:
            diagnostics["online_contact_impulse_loss"] = impulse_loss.detach()
    kinematic=recon.new_zeros(())
    if kinematic_weight:
        objective = subtick_rotation_loss if hasattr(world, "rotation_dt") else angular_velocity_rollout_loss
        kinematic=objective(world.decode(observed[:,:1])[0],world.decode(predictions)[0],
            batch["state"][:,:1],batch["target"][:,:-1],valid[:,:-1]&~batch["drop"][:,:-1],dt)
    increment = recon.new_zeros(())
    if angular_increment_weight or quiet_rotation_weight or model_goal_distance_weight:
        decoded_start = world.decode(observed[:, :1])[0]
        decoded_future = world.decode(predictions)[0]
        held = valid[:, :-1] & ~batch["drop"][:, :-1]
    if angular_increment_weight:
        increment = angular_increment_loss(decoded_start, decoded_future, batch["state"][:, :-1],
                                           batch["target"][:, :-1], held)
    quiet_rotation = recon.new_zeros(())
    if quiet_rotation_weight:
        quiet_rotation, quiet_fraction = quiet_rotation_loss(
            decoded_start, decoded_future, batch["state"][:, :1], batch["target"][:, :-1], held)
        if diagnostics is not None:
            diagnostics.update(quiet_rotation_loss=quiet_rotation.detach(), quiet_rotation_fraction=quiet_fraction)
    goal_distance = recon.new_zeros(())
    if model_goal_distance_weight:
        goal_distance, goal_band_fraction = goal_distance_loss(
            decoded_start, decoded_future, batch["state"][:, :1], batch["target"][:, :-1],
            batch["goal_q"], held, goal_tolerance)
        if diagnostics is not None:
            diagnostics.update(model_goal_distance_loss=goal_distance.detach(), model_goal_band_fraction=goal_band_fraction)
    turn_loss = recon.new_zeros(())
    if latent_turn_head is not None:
        observed_turn, imagined_turn = latent_turn_losses(
            latent_turn_head, observed, predictions, batch["state"], valid[:, 1:] & ~batch["drop"][:, :-1])
        turn_loss = .5 * (observed_turn + imagined_turn)
        if diagnostics is not None:
            diagnostics["latent_observed_turn_loss"] = observed_turn.detach()
            diagnostics["latent_imagined_turn_loss"] = imagined_turn.detach()
    result = (recon + pred + latent_loss + motion_weight * motion + displacement_weight*displacement
              + observed_rotation_weight*observed_rotation + kinematic_weight*kinematic + .35*contact
              + online_contact_impulse_weight * impulse_loss
              + angular_increment_weight*increment + latent_turn_weight*turn_loss
              + quiet_rotation_weight*quiet_rotation + model_goal_distance_weight*goal_distance,
              recon.detach(), pred.detach(),
              align.detach(), observed if return_live else observed.detach())
    return (*result,predictions) if return_predictions else result


class RelativeGoalHead(nn.Module):
    """Training-only angular supervision for the shared visual features."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(384, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 6))

    def forward(self, z, goal_feature):
        return self.net(torch.cat((z, goal_feature), -1))


def cross_goal_rotation_loss(predicted, goals, valid):
    """Compare the two goal rotations with the common current orientation canceled."""
    from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix

    first, second = rot6d_to_matrix(predicted).chunk(2, dim=0)
    wanted_first, wanted_second = goals.chunk(2, dim=0)
    expected = matrix_to_quat(wanted_first @ wanted_second.mT)[:, None]
    estimated = matrix_to_quat(first @ second.mT)
    radians = geodesic_error(estimated, expected)
    robust = F.smooth_l1_loss(radians, torch.zeros_like(radians), beta=.1, reduction="none")
    return average(robust, valid)


def paired_supervision(encoder, head, batch, observed, predictions=None, angular_weight=0.,return_both_goals=False,
                       embedding_weight=0., pair_rotation_weight=0.):
    from task_adapter import geodesic_error, matrix_to_quat, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix
    features = encoder.encode_goal(unpack_image(torch.cat((batch["goal_image"], batch["other_goal_image"]))))
    goal = quat_to_matrix(torch.cat((batch["goal_q"], batch["other_goal_q"])))
    valid = masks(batch["done"])
    distinct_goal = None
    if pair_rotation_weight:
        distinct_goal = (batch["goal_image"] != batch["other_goal_image"]).flatten(1).any(dim=1)

    def error(latent, labels, active):
        current = rot6d_to_matrix(labels[...,-6:])
        relative = goal[:,None] @ current.repeat(2,1,1,1).transpose(-1,-2)
        target = matrix_to_rot6d(relative)
        repeated = latent.repeat(2,1,1)
        expanded = features[:,None].expand(-1,latent.size(1),-1)
        pred = head(repeated,expanded)
        per_step = F.smooth_l1_loss(pred,target,reduction="none",beta=.2).mean(-1)
        if angular_weight:
            radians=geodesic_error(matrix_to_quat(rot6d_to_matrix(pred)), matrix_to_quat(rot6d_to_matrix(target)))
            per_step=per_step+angular_weight*F.smooth_l1_loss(radians,torch.zeros_like(radians),beta=.1,reduction="none")
        valid_pairs=active.repeat(2,1)
        loss=average(per_step,valid_pairs)
        if pair_rotation_weight:
            loss = loss + pair_rotation_weight * cross_goal_rotation_loss(pred, goal, active & distinct_goal[:, None])
        if embedding_weight:
            cosine=F.cosine_similarity(repeated[...,:features.size(-1)],expanded,dim=-1)
            expected=(relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5
            residual=cosine-expected
            absolute=F.smooth_l1_loss(residual,torch.zeros_like(residual),beta=.15,reduction="none")
            positive,negative=residual.chunk(2)
            gap=F.smooth_l1_loss(positive,negative,beta=.15,reduction="none")
            loss=loss+embedding_weight*(average(absolute,valid_pairs)+.5*average(gap,active))
        return loss

    loss = error(observed,batch["state"],valid)
    if predictions is not None:
        loss = loss + .5 * error(predictions,batch["target"][:,:-1],valid[:,:-1])
    return loss, features.detach() if return_both_goals else features.detach().chunk(2)[0]


def critic_targets(reward, bootstrap, done, drop, reached, gamma):
    valid = masks(done) & (~done | drop | reached)
    return reward + gamma * (~done) * bootstrap, valid


def lambda_targets(reward, slow, done, valid, gamma, lam):
    following=slow[:,-1]
    targets=[]
    for t in reversed(range(reward.size(1))):
        tail=(1-lam)*slow[:,t+1]+lam*following
        step=reward[:,t]+gamma*(~done[:,t])*tail
        targets.append(step)
        following=torch.where(valid[:,t],step,slow[:,t])
    return torch.stack(targets[::-1],1)


def fit_critic(values, target_values, optimizer, z, goal, batch, gamma, lam=0., value_limit=None):
    goal = goal[:, None].expand(-1, z.size(1), -1)
    feats = torch.cat((z, goal), -1).detach()
    done, drop = batch["done"][:, :-1], batch["drop"][:, :-1]
    with torch.no_grad():
        slow = target_values(feats).squeeze(-1)
        reward = batch["reward"][:, :-1]
        target, valid = critic_targets(reward, slow[:,1:], done, drop, batch["reached"][:, :-1], gamma)
        if lam:
            target=lambda_targets(reward,slow,done,valid,gamma,lam)
        if value_limit is not None:
            target=target.clamp(-value_limit,value_limit)
    # At administrative cutoffs the next image belongs to the new episode.
    loss = average(F.smooth_l1_loss(values(feats[:, :-1]).squeeze(-1), target, reduction="none"),
                   valid)
    optimize(loss, optimizer)
    with torch.no_grad():
        for slow, live in zip(target_values.parameters(), values.parameters()):
            slow.lerp_(live, 0.02)
    return loss.detach()


@contextmanager
def frozen(*modules):
    params = [(p, p.requires_grad) for module in modules for p in module.parameters()]
    for p, _ in params:
        p.grad = None
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in params:
            p.requires_grad_(flag)


def pulse_direction(actor, world, z, goal, center, horizon, pulse, amplitude):
    """Choose a symmetric action pair from the frozen visual model's goal-angle gradient."""
    from task_adapter import rot6d_to_matrix, matrix_to_quat, geodesic_error
    start = rot6d_to_matrix(world.decode(z)[0][:, -6:])
    desired = (rot6d_to_matrix(actor.comparator(z, goal)) @ start).detach()

    def forecast(offset):
        latent = z
        for tick in range(horizon):
            command = center + offset if tick < pulse else actor(latent, goal)[0]
            latent = world.step(latent, command)
        return rot6d_to_matrix(world.decode(latent)[0][:, -6:])

    with torch.enable_grad():
        offset = torch.zeros_like(center, requires_grad=True)
        # Trace(R_goal.T @ R) increases as the geodesic angle decreases.
        similarity = (desired * forecast(offset)).sum()
        gradient, = torch.autograd.grad(similarity, offset)
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Nonfinite imagined pulse gradient")
    room = (1 - center.abs()).clamp(0, amplitude)
    scaled = gradient * room
    delta = room * scaled / scaled.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    with torch.no_grad():
        target = matrix_to_quat(desired)
        plus = geodesic_error(matrix_to_quat(forecast(delta)), target)
        minus = geodesic_error(matrix_to_quat(forecast(-delta)), target)
    return delta.detach(), (minus - plus).rad2deg()


def paired_goal_preference(rotation, goals, margin):
    """Reward each predicted trajectory for approaching its own image-inferred goal."""
    from task_adapter import geodesic_error

    other = rotation.roll(len(rotation) // 2, dims=0)
    advantage = geodesic_error(other, goals) - geodesic_error(rotation, goals)
    temperature = .05
    # Equal trajectories have zero contribution. Beyond the margin the benefit saturates.
    return temperature * (F.softplus(margin / temperature) - F.softplus((margin - advantage) / temperature))


def imagine(actor, world, z, goal_feature, batch, reward_fn, horizon, gamma, reference_actor=None, reference_weight=0.,
            early_reward_steps=0, goal_preference_weight=0.):
    discounts = [gamma ** k for k in range(horizon)]
    if early_reward_steps:
        if not 0 < early_reward_steps <= horizon:
            raise ValueError("Early reward steps must fit within the imagination horizon")
        # Average the full return and a prefix with the same total discounted weight.
        prefix_scale = sum(discounts) / sum(discounts[:early_reward_steps])
        discounts = [discount * 0.5 * (1 + (prefix_scale if k < early_reward_steps else 0.0))
                     for k, discount in enumerate(discounts)]
    state, _ = world.decode(z)
    if "reward_offset" in batch:
        state=state+batch["reward_offset"]
    hold = batch["hold"]
    prev_action = batch["prop"][:, 0, -21:]
    survival = torch.ones_like(hold)
    total = torch.zeros_like(hold)
    if goal_preference_weight:
        from task_adapter import geodesic_error, matrix_to_quat, rot6d_to_matrix

        goals = batch["goal_q"]
        goal_shift = len(goals) // 2
        goal_gap = geodesic_error(goals, goals.roll(goal_shift, dims=0))
        preference_margin = .15 * goal_gap.clamp_max(.8)
        preference_scale = goal_preference_weight * goal_gap.clamp_max(.7) / (.7 * sum(discounts))
    if "servo" in batch:
        cmd,filtered,context=batch["servo"][:,0].split([21,21,147],dim=-1)
    for k, discount in enumerate(discounts):
        action, pre = actor(z, goal_feature)
        if reference_actor is not None:
            with torch.no_grad():
                reference_action=reference_actor(z,goal_feature)[0]
        if k == 0:
            first_action = action
        z = world.step(z, action)
        future, logit = world.decode(z)
        if "reward_offset" in batch:
            future=future+batch["reward_offset"]
        drop = logit.sigmoid()
        reward, hold, reached = reward_fn(state, future, batch["info"], batch["goal_q"], hold, action, prev_action, pre, drop)
        if reference_actor is not None:
            reward=reward-reference_weight*(action-reference_action).square().mean(-1)
        if "servo" in batch:
            cmd,filtered=reward_fn.servo.command(cmd,filtered,action,state[:,:21],context)
            reward=reward+reward_fn.dt*reward_fn.servo.rate(state,future,cmd,context)
        total = total + discount * survival * reward
        if goal_preference_weight:
            rotation = matrix_to_quat(rot6d_to_matrix(future[..., -6:]))
            paired_survival = torch.minimum(survival, survival.roll(goal_shift, dims=0)).detach()
            preference = paired_goal_preference(rotation, goals, preference_margin)
            total = total + discount * paired_survival * preference_scale * preference
        survival = survival * (1 - drop) * (~reached)
        state, prev_action = future, action
    return total, z, survival, first_action


@torch.no_grad()
def observed_actor_starts(policy, batch, max_starts):
    # A start at tick k contains only the real history through k and a static goal image.
    if max_starts:
        trajectory=sequence_states(policy.encoder,batch)
        indexes=masks(batch["done"]).nonzero()
        indexes=indexes[torch.randperm(len(indexes),device=indexes.device)[:max_starts]]
        row,tick=indexes.unbind(1)
        z=trajectory[row,tick]
        changed={key:batch[key][row] for key in ("goal_q","info")}
        changed.update(hold=batch["hold_sequence"][row,tick],prop=batch["prop"][row,tick,None],
                       state=batch["state"][row,tick,None])
        if "servo" in batch:
            changed["servo"]=batch["servo"][row,tick,None]
        if "other_goal_q" in batch:
            changed["other_goal_q"]=batch["other_goal_q"][row]
    else:
        z=policy.encoder(unpack_image(batch["image"][:,0]),batch["prop"][:,0],initial_memory(policy.encoder,batch))
        changed=batch
        row=torch.arange(len(z),device=z.device)
    keys=("goal_image","other_goal_image") if "other_goal_image" in batch else ("goal_image",)
    images=torch.cat([batch[key] for key in keys])
    cached=policy.encode_goal(unpack_image(images)).chunk(len(keys))
    return z,changed,torch.cat([features[row] for features in cached])


def clamped_critic_return(reward,last,goal,survival,critic,horizon,gamma,ratio):
    value=critic(torch.cat((last,goal),-1)).squeeze(-1)
    discount=gamma**horizon
    g_boot=torch.autograd.grad((discount*survival.detach()*value).sum(),last,retain_graph=True)[0]
    g_reward=torch.autograd.grad(reward.sum(),last,retain_graph=True)[0]
    cap=ratio*g_reward.detach().norm(dim=-1).clamp_min(1e-4)
    scale=(cap/g_boot.detach().norm(dim=-1).clamp_min(1e-6)).clamp_max(1)
    objective=reward+discount*survival*value.detach()+((last-last.detach())*(g_boot*scale[:,None]).detach()).sum(-1)
    return objective,(scale<1).float().mean().detach()


def actor_update(policy, world, critic, optimizer, batch, reward_fn, horizon, gamma, ratio, anchor_rotation=False,
                 anchor_position=False,max_starts=0,reference_actor=None,reference_weight=0.,visual_reward_goal=False,
                 early_reward_steps=0,public_reward_anchors=False,reward_goal_head=None,reward_reference=None,
                 local_reward_reference=None,visual_goal_at_reset=False,goal_preference_weight=0.,
                 axis_diagnostics=None):
    if reward_reference is not None and not public_reward_anchors:
        raise ValueError("A task-command reference requires sensor-only imagination inputs")
    if visual_goal_at_reset and (not public_reward_anchors or reward_reference is not None):
        raise ValueError("A reset goal requires an image-only public reward reference")
    if local_reward_reference is not None and (reward_reference is None or
                                                local_reward_reference.shape!=reward_reference.shape[:1] or
                                                local_reward_reference.dtype!=torch.bool):
        raise ValueError("Local commands must match the requested rotations")
    if goal_preference_weight and (not public_reward_anchors or "other_goal_image" not in batch or reward_reference is not None):
        raise ValueError("Goal preference requires paired goals inferred from public images")
    if public_reward_anchors:
        allowed={"image","prop","goal_image","other_goal_image","collected_memory","public_reset_latent"}
        if batch.keys()-allowed or not visual_reward_goal or anchor_position or anchor_rotation or max_starts:
            raise ValueError("Sensor-only imagination requires independent public observations and image goals")
    if reward_goal_head is None:
        reward_goal_head = getattr(policy.actor, "comparator", None)
    if visual_reward_goal and reward_goal_head is None and reward_reference is None:
        raise ValueError("Visual goal rewards require a frozen image-pair readout")
    optics = [reward_goal_head] if reward_goal_head is not None else []
    with frozen(policy.encoder, world, critic, *optics):
        with torch.no_grad():
            z,batch,goal=observed_actor_starts(policy,batch,max_starts)
            if public_reward_anchors:
                from task_adapter import matrix_to_quat, quat_to_matrix, reward_state, rot6d_to_matrix
                copies = 2 if "other_goal_image" in batch else 1
                reset_latent = batch["public_reset_latent"]
                first = world.decode(reset_latent)[0]
                anchor = torch.cat((first[:,:21],reward_fn.task.world_pos(reward_state(first))),-1)
                z = z.repeat(copies,1)
                if reward_reference is None:
                    source = reset_latent.repeat(copies, 1) if visual_goal_at_reset else z
                    reference_rotation = (first[:, -6:].repeat(copies, 1) if visual_goal_at_reset
                                          else world.decode(z)[0][:, -6:])
                    change = rot6d_to_matrix(reward_goal_head(source,goal))
                    goal_q = matrix_to_quat(change @ rot6d_to_matrix(reference_rotation))
                else:
                    if reward_reference.shape != (len(z),4):
                        raise ValueError("One commanded rotation must match each goal image")
                    goal_q = reward_reference.detach()
                    if local_reward_reference is not None and local_reward_reference.any():
                        current=rot6d_to_matrix(world.decode(z[local_reward_reference])[0][:,-6:])
                        correction=quat_to_matrix(goal_q[local_reward_reference])
                        goal_q=goal_q.clone()
                        goal_q[local_reward_reference]=matrix_to_quat(correction @ current)
                hold = z.new_zeros(len(z))
                info = torch.cat((anchor.repeat(copies,1),goal_q,hold[:,None]),-1)
                batch = dict(prop=batch["prop"].repeat(copies,1,1),goal_q=goal_q,hold=hold,info=info)
            if anchor_position:
                predicted_start=world.decode(z)[0]
                offset=torch.zeros_like(predicted_start)
                offset[:,:21]=batch["state"][:,0,:21]-predicted_start[:,:21]
                offset[:,42:45]=batch["state"][:,0,42:45]-predicted_start[:,42:45]
            if anchor_rotation:
                measured_rot = batch["state"][:, 0, -6:]
            if "other_goal_q" in batch:
                z = torch.cat((z,z))
                if anchor_rotation:
                    measured_rot = measured_rot.repeat(2, 1)
                if anchor_position:
                    offset=offset.repeat(2,1)
                paired_info = batch["info"].clone()
                paired_info[:,24:28] = batch["other_goal_q"]
                paired_info[:,28] = 0.
                paired_servo=dict(servo=batch["servo"].repeat(2,1,1)) if "servo" in batch else {}
                batch = dict(info=torch.cat((batch["info"],paired_info)),
                             goal_q=torch.cat((batch["goal_q"],batch["other_goal_q"])),
                             hold=torch.cat((batch["hold"],torch.zeros_like(batch["hold"]))),
                             prop=batch["prop"].repeat(2,1,1),**paired_servo)
            if anchor_rotation:
                from task_adapter import goal_in_decoded_frame
                corrected = goal_in_decoded_frame(batch["goal_q"], measured_rot, world.decode(z)[0][:, -6:])
                batch = dict(batch, goal_q=corrected)
            if visual_reward_goal and not public_reward_anchors:
                from task_adapter import matrix_to_quat, rot6d_to_matrix
                change=rot6d_to_matrix(reward_goal_head(z,goal))
                initial=rot6d_to_matrix(world.decode(z)[0][:,-6:])
                # Keep the target fixed through the full blind rollout. A new inferred
                # target starts its own hold count, even when the measured goal was near.
                batch=dict(batch,goal_q=matrix_to_quat(change@initial),hold=torch.zeros_like(batch["hold"]))
            if anchor_position:
                batch=dict(batch,reward_offset=offset)
        reward, last, survival, _ = imagine(policy.actor, world, z, goal, batch, reward_fn, horizon, gamma,
                                           reference_actor,reference_weight,early_reward_steps,goal_preference_weight)
        objective,clipped=clamped_critic_return(reward,last,goal,survival,critic,horizon,gamma,ratio)
        if axis_diagnostics is not None:
            from task_adapter import matrix_to_quat, quat_log, relative_quat, rot6d_to_matrix

            with torch.no_grad():
                start_q = matrix_to_quat(rot6d_to_matrix(world.decode(z)[0][..., -6:]))
                correction = quat_log(relative_quat(start_q, batch["goal_q"]))
                buckets = signed_dominant_axis(correction)
                nonzero = correction.norm(dim=-1).rad2deg() >= 1.
            params = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
            axis_diagnostics["actor_axis_near_zero_goals"] = (~nonzero).sum()
            for axis, name in enumerate(AXIS_NAMES):
                selected = nonzero & (buckets == axis)
                axis_diagnostics[f"actor_axis_{name}_count"] = selected.sum()
                size = objective.new_zeros(())
                if selected.any():
                    contribution = -objective[selected].sum() / objective.numel()
                    gradients = torch.autograd.grad(contribution, params, retain_graph=True, allow_unused=True)
                    size = torch.stack([g.norm() for g in gradients if g is not None]).norm()
                axis_diagnostics[f"actor_axis_{name}_grad_norm"] = size.detach()
        norm = optimize(-objective.mean(), optimizer)
        return norm,clipped


def optimize(loss, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    params = (p for group in optimizer.param_groups for p in group["params"])
    norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    optimizer.step()
    return norm.detach()
