"""Two-action state supervision for the same initial sensory history."""
import math

import torch
from torch.nn import functional as F

from learning import average, relative_rotation_loss, state_loss, unpack_image
from task_adapter import geodesic_error, matrix_to_quat, quat_to_matrix, rot6d_to_matrix, rotation_components
from so3_task import axis_angle_quat, quat_conj
from in_hand_rotation_mjlab.world_model.model import quat_log


def archived_fork_batch(packet, path):
    batch = packet["batch"]
    if not batch and packet["meta"].get("accepted") != 0:
        raise ValueError(f"Missing measured branches at {path}")
    return batch


class ForkReplay:
    def __init__(self, directory, additional=(),age_balance=0.,focus_directory=None,focus_fraction=0.):
        self.shards=[]
        ages=[]
        measured_paths=[]
        folders=(directory,*additional)
        if focus_directory is not None:
            folders=(*folders,focus_directory)
        paths=[p for folder in folders for p in sorted(folder.glob("forks_*.pt"))]
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Overlapping fork datasets")
        for path in paths:
            payload=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
            batch=archived_fork_batch(payload,path)
            if not batch:
                continue
            self.shards.append(batch)
            measured_paths.append(path)
            if age_balance:
                ages.append(payload["meta"]["rollin"])
        if not self.shards:
            raise ValueError(f"No training action forks in {directory}")
        self.counts=torch.tensor([len(s["image"]) for s in self.shards],dtype=torch.float32)
        self.weights=self.counts
        if age_balance:
            group=torch.bucketize(torch.tensor(ages),torch.tensor([8,20,48]),right=True)
            totals=torch.bincount(group,weights=self.counts,minlength=4)
            balanced=self.counts/(totals[group]*int((totals>0).sum()))
            self.weights=torch.lerp(self.counts/self.counts.sum(),balanced,age_balance)
        if focus_directory is not None:
            focus=torch.tensor([path.parent.resolve()==focus_directory.resolve() for path in measured_paths])
            if not focus.any() or focus.all():
                raise ValueError("A focused replay mixture requires both focused and general forks")
            self.weights=torch.where(focus,self.weights*(focus_fraction/self.weights[focus].sum()),
                                     self.weights*((1-focus_fraction)/self.weights[~focus].sum()))

    def sample(self, count, device):
        shard=self.shards[int(torch.multinomial(self.weights,1))]
        ix=torch.randint(len(shard["image"]),(count,))
        return {k:v[ix].to(device) for k,v in shard.items()}


def finger_flexion_delta(finger, amplitude):
    """Apply a common increment across the three flexion joints of each selected finger."""
    flexion = finger.new_tensor(((2,3,4),(6,7,8),(10,11,12),(14,15,16),(18,19,20)))
    delta = amplitude.new_zeros(len(finger), 21)
    return delta.scatter_(1, flexion[finger], amplitude.expand(-1, 3))


def opposed_finger_delta(pattern, amplitude):
    """Flex one finger group while releasing the opposing group by the same signed amount."""
    opposition = amplitude.new_tensor([[1., -.5, -.5, 0., 0.],
                                       [1., 0., 0., -.5, -.5],
                                       [0., .5, .5, -.5, -.5]])
    flexion = pattern.new_tensor(((2,3,4),(6,7,8),(10,11,12),(14,15,16),(18,19,20)))
    values = amplitude * opposition[pattern]
    delta = amplitude.new_zeros((len(pattern), 21))
    return delta.scatter_(1, flexion.flatten().expand(len(pattern), -1), values.repeat_interleave(3, dim=1))


def finger_gait_basis(device):
    """Two public joint patterns for each of the yaw, pitch and roll cycles."""
    basis = torch.zeros(3, 2, 21, device=device)
    yaw, pitch, roll = basis.unbind(0)
    yaw[0, (5, 9, 13, 17)] = 1.
    yaw[0, 0], yaw[0, 1] = -1., -.8
    yaw[1, (6, 7, 14, 15)] = 1.
    yaw[1, (10, 11, 18, 19)] = -1.
    yaw[1, (2, 3)] = .8
    pitch[0, (6, 10, 14, 18)] = 1.
    pitch[0, (0, 2)] = -1.
    pitch[1, (7, 8, 11, 12, 15, 16, 19, 20)] = 1.
    pitch[1, (3, 4)] = -1.
    roll[0, (6, 7, 10, 11)] = 1.
    roll[0, (14, 15, 18, 19)] = -1.
    roll[0, (2, 3)] = .7
    roll[1, (5, 9, 13, 17)] = 1.
    roll[1, (0, 1)] = -1.
    return basis


def headroom_gait(actor, waveform, amplitude):
    return actor + amplitude * (1. - actor.abs()).clamp_min(0.) * waveform.clamp(-1., 1.)


class BlindFingerGaitExplorer:
    """Collect coordinated finger cycles from phase and measured joint angles."""

    def __init__(self, count, dt, device, seed, fraction, amplitude, *, headroom=False, window=None):
        self.dt = dt
        self.fraction = fraction
        self.amplitude = amplitude
        self.headroom = headroom
        self.window = window
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.active = torch.zeros(count, dtype=torch.bool, device=device)
        self.mode = torch.zeros(count, dtype=torch.long, device=device)
        self.frequency = torch.zeros(count, device=device)
        self.phase = torch.zeros_like(self.frequency)
        self.gain = torch.ones(count, 21, device=device)
        self.turn_seen = torch.zeros_like(self.active)
        self.basis = finger_gait_basis(device)

    def reset(self, ids, eligible):
        size = len(ids)
        device = self.active.device
        self.active[ids] = eligible & (torch.rand(size, device=device, generator=self.rng) < self.fraction)
        self.turn_seen[ids] = False
        self.mode[ids] = torch.randint(6, (size,), device=device, generator=self.rng)
        self.frequency[ids] = .65 + .70 * torch.rand(size, device=device, generator=self.rng)
        self.phase[ids] = 2 * math.pi * torch.rand(size, device=device, generator=self.rng)
        self.gain[ids] = .65 + .70 * torch.rand(size, 21, device=device, generator=self.rng)

    def at_age(self, age):
        if self.window is None:
            return self.active
        start, end = self.window
        return self.active & (age >= start) & (age < end)

    def actions(self, actor, joint_offset, age):
        axis = self.mode // 2
        direction = 1 - 2 * (self.mode % 2)
        elapsed = age if self.window is None else age - self.window[0]
        phase = self.phase + (2 * math.pi * self.dt) * self.frequency * elapsed
        sine = phase.sin() * torch.where(axis == 0, direction, 1)
        cosine = phase.cos() * torch.where(axis == 0, 1, direction)
        waves = self.basis[axis]
        waveform = waves[:, 0] * sine[:, None] + waves[:, 1] * cosine[:, None]
        if self.headroom:
            explored = headroom_gait(actor, waveform, self.amplitude)
        else:
            explored = (actor + self.amplitude * self.gain * waveform - .25 * joint_offset).clamp(-1, 1)
        return torch.where(self.at_age(age)[:, None], explored, actor)


def pitch_gait_pulse(phase, direction, action_delta, room):
    """Match the independent action norm using the multiobject pitch exploration pattern."""
    sine = phase.sin()
    cosine = direction * phase.cos()
    pattern = torch.zeros_like(action_delta)
    pattern[:,(6,10,14,18)] = sine[:,None]
    pattern[:,(7,8,11,12,15,16,19,20)] = cosine[:,None]
    pattern[:,(0,2)] = -sine[:,None]
    pattern[:,(3,4)] = -cosine[:,None]
    target = action_delta.square().sum(-1,keepdim=True)
    low = torch.zeros_like(target)
    high = torch.full_like(target,16.)
    for _ in range(13):
        scale = (low+high)*.5
        candidate = (pattern*scale).clamp(-room,room)
        enough = candidate.square().sum(-1,keepdim=True) >= target
        high = torch.where(enough,scale,high)
        low = torch.where(enough,low,scale)
    return torch.where(target>0.,(pattern*high).clamp(-room,room),0.)


def angular_difference(states):
    rotations=rot6d_to_matrix(states[...,-6:])
    relative=rotations[:,0] @ rotations[:,1].transpose(-1,-2)
    return quat_log(matrix_to_quat(relative))


def fork_turn_weights(target, initial, held):
    """Emphasize ticks where the two actions produce different measured rotation increments."""
    rotation = rot6d_to_matrix(target[..., -6:])
    first = rot6d_to_matrix(initial[..., -6:])[:, None, None].expand_as(rotation[:, :, :1])
    previous = torch.cat((first, rotation[:, :, :-1]), dim=2)
    increments = rotation @ previous.mT
    gap = quat_log(matrix_to_quat(increments[:, 0] @ increments[:, 1].mT)).norm(dim=-1)
    valid = held.all(dim=1).cumprod(dim=-1).bool()
    return 1. + 3. * (gap.rad2deg() / 2.).clamp_max(1.).masked_fill(~valid, 0.)


def branch_motion_bins(sample):
    """Group a real action pair by the largest orientation difference while both objects are held."""
    difference=angular_difference(sample["target"]).norm(dim=-1).rad2deg()
    held=(sample["valid"] & ~sample["drop"]).all(1)
    peak=difference.masked_fill(~held,0.).amax(1)
    return torch.bucketize(peak,peak.new_tensor([1.,5.,15.]),right=True)


def branch_actions(actions, horizon):
    """Return paired actions in chronological order for old constant forks and live feedback forks."""
    if actions.ndim == 3:
        return actions.unsqueeze(2).expand(-1,-1,horizon,-1)
    if actions.ndim != 4 or actions.size(2) != horizon:
        raise ValueError("Expected a full action sequence for each physical branch")
    return actions


def pair_task_returns(start, states, drops, valid, actions, goal, anchor, previous, reward, gamma):
    """Score recorded action sequences through the task's hold, drop and survival rules."""
    count = actions.size(1)
    goal = goal.repeat_interleave(count,0)
    state = start.repeat_interleave(count,0)
    previous = previous.repeat_interleave(count,0)
    hold = state.new_zeros(len(state))
    info = torch.cat((anchor.repeat_interleave(count,0),goal,hold[:,None]),-1)
    survival,total = torch.ones_like(hold),torch.zeros_like(hold)
    for t,action in enumerate(actions.flatten(0,1).unbind(1)):
        future,drop = states[:,t],drops[:,t]
        value,hold,hit = reward(state,future,info,goal,hold,action,previous,action.clamp(-.9999,.9999).atanh(),drop)
        total = total + gamma**t*survival*valid[:,t]*value
        survival = survival*(1-drop)*(~hit)
        state,previous = future,action
    return total.reshape(-1,count)


def task_return_contrast(world, z, latent, sample, reward, gamma, reset_latent, *,
                         local_actions=None, local_fraction=1., command_frame=False, opposite_goals=False):
    from task_adapter import goal_in_decoded_frame, reward_state
    actions = branch_actions(sample["action"],latent.size(2))
    previous = sample["prop"][:,-1,-21:]
    pred_start = world.decode(z)[0]
    real = sample["state"]
    with torch.no_grad():
        first = world.decode(reset_latent)[0]
        anchor = torch.cat((first[:,:21],reward.task.world_pos(reward_state(first))),-1)
        goals = (sample["physical_goal"],)
        if opposite_goals:
            measured_start = rot6d_to_matrix(real[:, -6:])
            local_turn = quat_to_matrix(goals[0]) @ measured_start.mT
            goals += (matrix_to_quat(local_turn.mT @ measured_start),)
        measured_anchor = sample.get("reset_reference", anchor)
    states,logits = world.decode(latent.flatten(0,1))
    predicted_actions = actions if local_actions is None else branch_actions(local_actions,latent.size(2))
    risk = logits.sigmoid()
    scored = []
    for goal in goals:
        with torch.no_grad():
            model_goal = goal if command_frame else goal_in_decoded_frame(goal, real[:, -6:], pred_start[:, -6:])
            truth = pair_task_returns(real, sample["target"].flatten(0, 1), sample["drop"].flatten(0, 1).float(),
                                      sample["valid"].flatten(0, 1), actions, goal, measured_anchor, previous, reward, gamma)
        prediction = pair_task_returns(pred_start, states, risk, torch.ones_like(risk), predicted_actions,
                                       model_goal, anchor, previous, reward, gamma)
        # Positive gaps favor arm zero. Terminal penalties retain their measured sign.
        actual_gap = truth[:, 0] - truth[:, 1]
        estimated_gap = (prediction[:, 0] - prediction[:, 1]) / local_fraction
        magnitude = F.smooth_l1_loss(estimated_gap / 3, actual_gap / 3, beta=1/3)
        sign = average(F.softplus(-actual_gap.sign() * estimated_gap), actual_gap.abs() > .5)
        scored.append(magnitude + .15 * sign)
    return torch.stack(scored).mean()


def fork_goal_pair(original, measured_rotation, opposite_in_snapshot_frame):
    start_inverse = rot6d_to_matrix(measured_rotation).mT
    local = matrix_to_quat(quat_to_matrix(original) @ start_inverse)
    opposite = (quat_conj(local) if opposite_in_snapshot_frame else
                matrix_to_quat(quat_to_matrix(quat_conj(original)) @ start_inverse))
    return torch.stack((local, opposite), 1)


def measured_goal_axis_excursion(sample):
    initial = matrix_to_quat(rot6d_to_matrix(sample["state"][:, -6:]))
    local, _ = fork_goal_pair(sample["physical_goal"], sample["state"][:, -6:], True).unbind(1)
    axis = F.normalize(quat_log(local), dim=-1)[:, None, None]
    rotation = matrix_to_quat(rot6d_to_matrix(sample["target"][..., -6:]))
    projected, _ = rotation_components(rotation, quat_conj(initial)[:, None, None], axis)
    valid = sample["valid"] & ~sample["drop"]
    return projected.masked_fill(~valid, 0.).amax(dim=(1,2)).clamp_min(0.)


def fork_axial_rotation_loss(prediction, start, sample):
    goal, _ = fork_goal_pair(sample["physical_goal"], sample["state"][:, -6:], True).unbind(1)
    axis = F.normalize(quat_log(goal), dim=-1)[:, None, None]

    def projection(sequence, initial):
        start_inverse = quat_conj(matrix_to_quat(rot6d_to_matrix(initial[:, -6:])))[:, None, None]
        rotation = matrix_to_quat(rot6d_to_matrix(sequence[..., -6:]))
        return 5. * rotation_components(rotation, start_inverse, axis)[0]

    actual = projection(sample["target"],sample["state"])
    predicted = projection(prediction,start)
    valid = sample["valid"] & ~sample["drop"]
    fit = F.smooth_l1_loss(predicted,actual,beta=.10,reduction="none")
    contrast = F.smooth_l1_loss(predicted[:,0]-predicted[:,1],actual[:,0]-actual[:,1],
                                beta=.10,reduction="none")
    return average(fit,valid) + average(contrast,valid.all(1))


def fork_goal_gap_loss(prediction, start, sample, *, minimum_deg=5., steps=None, observed_valid=None):
    """Supervise the action-dependent goal error on physically informative forks."""
    def gap(states, target):
        rotation = matrix_to_quat(rot6d_to_matrix(states[..., -6:]))
        error = geodesic_error(rotation, target[:, None, None])
        return error[:, 1] - error[:, 0]

    with torch.no_grad():
        measured_start = rot6d_to_matrix(sample["state"][..., -6:])
        decoded_start = rot6d_to_matrix(start[..., -6:])
        measured_goal = sample["physical_goal"]
        # Keep the measured fork-to-goal rotation in the model's decoded frame.
        goal = matrix_to_quat(quat_to_matrix(measured_goal) @ measured_start.mT @ decoded_start)

        true = gap(sample["target"][:, :, :steps], measured_goal)
        held = sample["valid"] & ~sample["drop"]
        if observed_valid is not None:
            held = held & observed_valid
        held = held.all(dim=1).cumprod(dim=1).bool()
        minimum = true.new_tensor(minimum_deg).deg2rad()
        weighted = (true.abs() / minimum).clamp_max(4.) * (held[:, :steps] & (true.abs() >= minimum))

    estimated = gap(prediction[:, :, :steps], goal)
    loss = F.smooth_l1_loss(estimated / minimum, true / minimum, beta=1., reduction="none")
    return (loss.masked_fill(weighted == 0, 0.) * weighted).sum() / weighted.sum().clamp_min(1.)


def fork_reward_loss(pred, start, sample, reward, action_fraction=1., opposite_in_snapshot_frame=False):
    """Match the observed return difference between two actions for opposite local SO(3) goals."""
    b, _, horizon, _ = pred.shape
    axes = F.normalize(torch.randn(b, 3, 3, device=pred.device), dim=-1)
    angles = (25. + 30. * torch.rand(b, 3, device=pred.device)).deg2rad()
    goals = axis_angle_quat(torch.cat((axes,-axes),1), angles.repeat(1,2))
    if "physical_goal" in sample:
        pair = fork_goal_pair(sample["physical_goal"],sample["state"][:,-6:],opposite_in_snapshot_frame)
        goals = torch.cat((goals,pair),1)
    count=goals.size(1)

    def returns(trajectory, initial):
        first = initial[:,None,None].expand(-1,2,1,-1)
        seq = torch.cat((first, trajectory),2)
        rotation = rot6d_to_matrix(seq[..., -6:]) @ rot6d_to_matrix(initial[:, -6:])[:,None,None].mT
        quats = matrix_to_quat(rotation).unsqueeze(3)
        errors = geodesic_error(quats.expand(-1,-1,-1,count,-1), goals[:,None,None].expand(-1,2,horizon+1,-1,-1))
        drift = (trajectory[..., 42:45] - initial[:,None,None,42:45]).norm(dim=-1,keepdim=True)
        gate = .25 + .75 * torch.sigmoid((.025 - drift)/.005)
        err = errors[:,:,1:]
        speed = ((errors[:,:,:-1] - err) / reward.dt).clamp(-reward.task.omega_clip,reward.task.omega_clip)
        rates = (reward.task.w_prog * speed + reward.task.w_align * (1-err/torch.pi)
                 + reward.task.w_prec * torch.exp(-(err/reward.task.prec_scale).square())) * gate
        values = (rates * (reward.dt/reward.task.w_prog)).cumsum(2)
        return values[:,0] - values[:,1]

    actual = returns(sample["target"], sample["state"])
    estimated = returns(pred, start) / action_fraction
    live = (sample["valid"] & ~sample["drop"]).all(1).cumprod(1).bool()
    valid = live[:,:,None].expand_as(actual)
    difference = F.smooth_l1_loss(5*estimated,5*actual,beta=.1,reduction="none")
    ranking = F.softplus(-actual.sign()*estimated/.035)
    return average(difference,valid) + .15*average(ranking,valid & (actual.abs()>.015))


def encode_fork(encoder,sample,train_suffix=0):
    images,proprio=sample["image"],sample["prop"]
    batch,frames=images.shape[:2]
    def advance(z,views,observations):
        features=torch.cat([encoder.encode_image(unpack_image(part)) for part in views.flatten(0,1).split(64)])
        for visual,prop in zip(features.reshape(batch,views.size(1),-1).unbind(1),observations.unbind(1)):
            z=encoder.fuse(visual,prop,z)
        return z
    z=proprio.new_zeros(batch,encoder.memory.hidden_size)
    prefix=max(0,frames-train_suffix) if train_suffix else 0
    if prefix:
        with torch.no_grad():
            z=advance(z,images[:,:prefix],proprio[:,:prefix])
    return advance(z,images[:,prefix:],proprio[:,prefix:])


def observed_branches(encoder, start, sample, *, train=False):
    """Filter the two actual sensor sequences from their common GRU state."""
    with torch.set_grad_enabled(train and torch.is_grad_enabled()):
        return _observed_branches(encoder, start, sample)


def _observed_branches(encoder, start, sample):
    valid = sample["observed_valid"]
    frames = sample["next_image"]
    props = sample["next_prop"]
    b, arms, horizon = valid.shape
    features = start.new_zeros(b, arms, horizon, encoder.memory.input_size - props.size(-1))
    if valid.any():
        features[valid] = torch.cat([encoder.encode_image(unpack_image(chunk))
                                     for chunk in frames[valid].split(64)])
    z = start[:,None].expand(-1,arms,-1).reshape(b*arms,-1)
    trajectory = []
    for image, prop, live in zip(features.unbind(2), props.unbind(2), valid.unbind(2)):
        updated = encoder.fuse(image.flatten(0,1),prop.flatten(0,1),z)
        z = torch.where(live.reshape(-1,1),updated,z)
        trajectory.append(z.reshape(b,arms,-1))
    return torch.stack(trajectory,2)


def fork_pose_error(world, start, filtered, imagined, sample):
    """Use one physical decoder to supervise the same real and imagined turns."""
    held = sample["observed_valid"] & (sample["valid"] & ~sample["drop"]).cumprod(2).bool()
    truth = sample["target"]
    origin = sample["state"][:, None, None]
    decoded_start = world.decode(start)[0][:, None, None]

    def rotation(value):
        return rot6d_to_matrix(value[..., -6:])

    expected, initial = rotation(truth), rotation(origin)
    decoded_initial = rotation(decoded_start)
    start_error = geodesic_error(matrix_to_quat(decoded_initial), matrix_to_quat(initial)).mean()
    motion = matrix_to_quat(expected @ initial.mT)
    losses = []
    for latent in (filtered, imagined):
        decoded = rotation(world.decode(latent)[0])
        absolute = average(geodesic_error(matrix_to_quat(decoded), matrix_to_quat(expected)), held)
        relative = average(geodesic_error(matrix_to_quat(decoded @ decoded_initial.mT), motion), held)
        losses.append(absolute + relative)
    return .5 * (start_error + sum(losses) / len(losses))


def fork_reference_error(encoder, head, start, filtered, imagined, sample):
    """Train the recurrent state to retain the public reset view in both branches."""
    with torch.no_grad():
        reference = encoder.encode_goal(unpack_image(sample["image"][:, 0]))
    held = sample["observed_valid"]

    def match(z, target):
        return 1 - F.cosine_similarity(head(z), target, dim=-1)

    current = match(start, reference).mean()
    observed = average(match(filtered, reference[:, None, None]), held)
    predicted = average(match(imagined, reference[:, None, None]), held)
    return (current + observed + predicted) / 3.


def fork_contact_error(world, start, filtered, imagined, sample):
    """Supervise contact changes through the existing latent action gate."""
    initial = sample["start_contact"]
    target = sample["next_contact"]
    valid = sample["observed_valid"] & (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()
    previous = torch.cat((initial[:, None, None].expand(-1, 2, 1, -1), target[:, :, :-1]), dim=2)
    changed = target != previous
    start_loss = F.binary_cross_entropy_with_logits(world.contact_logits(start), initial.float())
    branch_loss = []
    pair_valid = valid.all(dim=1)[..., None] & (target[:, 0] != target[:, 1])
    measured_difference = target[:, 0].float() - target[:, 1].float()
    for latent in (filtered, imagined):
        logits = world.contact_logits(latent)
        error = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
        weighted_error = (error * (1. + 2. * changed)).mean(dim=-1)
        pair_error = F.softplus(-measured_difference * (logits[:, 0] - logits[:, 1]))
        branch_loss.append(average(weighted_error, valid) + .5 * average(pair_error, pair_valid))
    return (start_loss + sum(branch_loss)) / 3.


def fork_command_error(world, head, start, imagined, sample):
    """Teach the blind rollout the signed difference in applied joint targets between two actions."""
    joints = world.center[:21]
    scale = world.scale[:21]
    zero = (sample["start_command"].detach() - joints) / scale
    future = sample["next_command"].detach()
    valid = (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()
    if "observed_valid" in sample:
        valid = valid & sample["observed_valid"]
    initial = F.smooth_l1_loss(head(start)[..., :21], zero)
    normalized = head(imagined)[..., :21]
    absolute = F.smooth_l1_loss(normalized, (future - joints) / scale, reduction="none").mean(dim=-1)
    # Score the signed action response in physical units at the scale of a small servo movement.
    estimated_difference = (normalized[:, 0] - normalized[:, 1]) * scale
    measured_difference = future[:, 0] - future[:, 1]
    paired = F.smooth_l1_loss(estimated_difference / .05, measured_difference / .05,
                             reduction="none").mean(dim=-1)
    return .25 * (initial + average(absolute, valid)) + .5 * average(paired, valid.all(dim=1))


def contact_impulse_error(predicted, actual, valid):
    target = (1e3 * actual.detach()).asinh()
    absolute = F.smooth_l1_loss(predicted, target, reduction="none").mean(dim=(-1, -2))
    if predicted.size(1) == 1:
        return average(absolute, valid)
    estimated_gap = predicted[:, :1] - predicted[:, 1:]
    measured_gap = target[:, :1] - target[:, 1:]
    relative = F.smooth_l1_loss(estimated_gap, measured_gap, reduction="none").mean(dim=(-1, -2))
    return average(absolute, valid) + .5 * average(relative, valid[:, :1] & valid[:, 1:])


def branch_observation_loss(imagined, measured, valid):
    # Equalize GRU coordinates using only sensor observations before the first reset.
    live = measured[valid]
    if not len(live):
        return imagined.sum()*0.
    scale = live.std(0,unbiased=False).clamp_min(.08)
    error = (imagined-measured)/scale
    fit = F.smooth_l1_loss(error,torch.zeros_like(error),reduction="none").mean(-1)
    difference = error[:,0]-error[:,1]
    action_effect = F.smooth_l1_loss(difference,torch.zeros_like(difference),reduction="none").mean(-1)
    return average(fit,valid) + .5*average(action_effect,valid.all(1))


def paired_state_response_loss(prediction, target, scale, held):
    """Fit the action-caused difference in joint and object motion between the two branches."""
    residual = (prediction[..., :51] - target[..., :51]) / scale[..., :51]
    disagreement = residual[:, 0] - residual[:, 1]
    error = F.smooth_l1_loss(disagreement, torch.zeros_like(disagreement), reduction="none")
    groups = error.split((21, 21, 3, 3, 3), dim=-1)
    mean_error = torch.stack([group.mean(-1) for group in groups]).mean(0)
    both_held = held.all(dim=1).cumprod(dim=-1).bool()
    return average(mean_error, both_held)


def paired_angular_velocity_loss(prediction, target, scale, held):
    """Fit angular velocity differences caused by the two actions while both grasps hold."""
    residual = (prediction[..., 48:51] - target[..., 48:51]) / scale
    difference = residual[:, 0] - residual[:, 1]
    error = F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction="none").mean(dim=-1)
    return average(error, held.all(dim=1).cumprod(dim=-1).bool())


def paired_window_motion_loss(prediction, start, target, measured_start, held, window=3):
    """Compare the two arms' rotations over a short causal window."""
    if target.size(2) < window:
        return prediction.sum() * 0.

    def motion(states, initial):
        initial = initial[:, None, None].expand(-1, 2, 1, -1)
        rotation = rot6d_to_matrix(torch.cat((initial, states), dim=2)[..., -6:])
        delta = quat_log(matrix_to_quat(rotation[:, :, window:] @ rotation[:, :, :-window].mT))
        return delta[:, 0] - delta[:, 1]

    measured = motion(target, measured_start)
    estimate = motion(prediction, start)
    scale = measured.norm(dim=-1, keepdim=True).clamp_min(.035)
    error = (estimate - measured) / scale
    robust = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.25, reduction="none").sum(dim=-1)
    valid = held.unfold(-1, window, 1).all(dim=-1).all(dim=1)
    return average(robust, valid)


def paired_rotation_axis_loss(prediction, start, sample, axis_weights):
    """Supervise how much the two commands change rotation about each selected axis."""
    def response(states, initial):
        before = rot6d_to_matrix(initial[..., -6:])[:, None, None]
        after = rot6d_to_matrix(states[..., -6:])
        turn = quat_log(matrix_to_quat(after @ before.mT))
        return turn[:, 0] - turn[:, 1]

    physical = response(sample["target"], sample["state"])
    estimated = response(prediction, start)
    held_both = (sample["valid"] & ~sample["drop"]).all(dim=1).cumprod(dim=1).bool()
    residual = (estimated - physical) / .10
    error = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none")
    return average((error * error.new_tensor(axis_weights)).sum(dim=-1), held_both)


def rotation_axis_sine(after, before):
    turn = after @ before.mT
    return .5 * torch.stack((turn[..., 2, 1] - turn[..., 1, 2],
                             turn[..., 0, 2] - turn[..., 2, 0],
                             turn[..., 1, 0] - turn[..., 0, 1]), dim=-1)


def local_rotation_derivative(world, z, actions):
    """Differentiate signed rotation at the midpoint along half of the observed action gap."""
    start = rot6d_to_matrix(world.decode(z)[0][..., -6:])[:, None]
    midpoint = actions.mean(dim=1)
    half_span = .5 * (actions[:, 0] - actions[:, 1])

    def rotation_through_actions(commands):
        hidden, trajectory = z, []
        for action in commands.unbind(dim=1):
            hidden = world.step(hidden, action)
            trajectory.append(hidden)
        states = world.decode(torch.stack(trajectory, dim=1))[0]
        return rotation_axis_sine(rot6d_to_matrix(states[..., -6:]), start)

    _, derivative = torch.func.jvp(rotation_through_actions, (midpoint,), (half_span,))
    return derivative


def paired_rotation_derivative_loss(world, z, sample, axis_weights):
    """Fit a local action derivative to the measured signed rotation secant."""
    target = sample["target"]
    actions = branch_actions(sample["action"], target.shape[2])
    derivative = local_rotation_derivative(world, z, actions)
    initial = rot6d_to_matrix(sample["state"][..., -6:])[:, None, None]
    measured = rotation_axis_sine(rot6d_to_matrix(target[..., -6:]), initial)
    half_gap = .5 * (measured[:, 0] - measured[:, 1])
    held = (sample["valid"] & ~sample["drop"]).all(dim=1).cumprod(dim=1).bool()
    error = F.smooth_l1_loss(derivative / .05, half_gap / .05, reduction="none")
    return average((error * error.new_tensor(axis_weights)).sum(dim=-1), held)


def observed_step_loss(world, start, measured, actions, valid):
    """Fit each action transition at its causal sensor state in addition to the blind rollout."""
    prior = torch.cat((start[:,None,None].expand(-1,2,1,-1),measured[:,:,:-1]),2).detach()
    change = measured.detach()-prior
    live = change[valid]
    if not len(live):
        return world.step(start,actions[:,0,0]).sum()*0.
    scale = live.square().mean(0).sqrt().clamp_min(.015)
    prediction = world.step(prior,actions)-prior
    error = (prediction-change)/scale
    absolute = F.smooth_l1_loss(error,torch.zeros_like(error),reduction="none").mean(-1)
    effect = error[:,0]-error[:,1]
    relative = F.smooth_l1_loss(effect,torch.zeros_like(effect),reduction="none").mean(-1)
    return average(absolute,valid)+.5*average(relative,valid.all(1))


def observed_turn_error(world, start, measured, actions, sample):
    """Fit each action's measured rotation from its preceding public sensory latent."""
    prior = torch.cat((start[:, None, None].expand(-1, 2, 1, -1), measured[:, :, :-1]), dim=2).detach()
    actual_prior = torch.cat((sample["state"][:, None, None].expand(-1, 2, 1, -1),
                              sample["target"][:, :, :-1]), dim=2)
    held = (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()
    sensed = sample["observed_valid"]
    previous_visible = torch.cat((torch.ones_like(sensed[:, :, :1]), sensed[:, :, :-1]), dim=2)
    valid = held & sensed & previous_visible

    def rotation(state):
        return rot6d_to_matrix(state[..., -6:])

    with torch.no_grad():
        decoded_prior = rotation(world.decode(prior)[0])
        actual = rotation(sample["target"]) @ rotation(actual_prior).mT
    predicted = rotation(world.decode(world.step(prior, actions))[0]) @ decoded_prior.mT
    relative_act = actual[:, 0] @ actual[:, 1].mT
    relative_pred = predicted[:, 0] @ predicted[:, 1].mT

    def distance(estimate, target):
        error = geodesic_error(matrix_to_quat(estimate), matrix_to_quat(target)) / .08
        return F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")

    angle = distance(predicted, actual)
    pair = distance(relative_pred, relative_act)
    movement = quat_log(matrix_to_quat(actual)).norm(dim=-1)
    pair_movement = quat_log(matrix_to_quat(relative_act)).norm(dim=-1)
    return average(angle * (1. + (movement / .04).clamp_max(2.)), valid) + .5 * average(
        pair * (1. + (pair_movement / .04).clamp_max(2.)), valid.all(dim=1))


def branch_goal_embedding_loss(encoder,latent,sample):
    goal=encoder.encode_goal(unpack_image(sample["goal_image"]))
    estimate=F.cosine_similarity(latent[...,:goal.size(-1)],goal[:,None,None],dim=-1)
    target=quat_to_matrix(sample["physical_goal"])[:,None,None]
    achieved=rot6d_to_matrix(sample["target"][...,-6:])
    expected=((achieved*target).sum(dim=(-1,-2))-1)*.5
    valid=sample["valid"] & ~sample["drop"]
    absolute=F.smooth_l1_loss(estimate,expected,beta=.12,reduction="none")
    estimated_gap=estimate[:,0]-estimate[:,1]
    actual_gap=expected[:,0]-expected[:,1]
    contrast=F.smooth_l1_loss(4*estimated_gap,4*actual_gap,beta=.08,reduction="none")
    order=F.softplus(-actual_gap.sign()*estimated_gap/.035)
    both=valid.all(1)
    return average(absolute,valid)+average(contrast,both)+.15*average(order,both & (actual_gap.abs()>.025))


def fork_objective(encoder,world,sample,delta_weight=0.,reward=None,reward_weight=0.,local_fraction=1.,
                   response=None,encoded_start=None,observation_weight=0.,train_suffix=0,
                   task_return_weight=0.,gamma=.99,reset_latent=None,step_weight=0.,measured_latents=None,
                   goal_embedding_weight=0.,command_frame=False,opposite_in_snapshot_frame=False,
                   step_rotation_weight=0.,axial_rotation_weight=0.,turn_tick_weighting=False,
                   paired_state_response_weight=0., pose_weight=0., reference_head=None,
                   reference_weight=0., goal_gap_weight=0., contact_weight=0., observed_turn_weight=0.,
                   angular_velocity_weight=0., angular_velocity_scale=None, command_head=None, command_weight=0.,
                   goal_gap_minimum_deg=5., goal_gap_steps=None, contact_impulse_weight=0.,
                   task_return_opposite_goals=False, diagnostics=None, observed_goal_gap_weight=0.,
                   rotation_axis_response_weights=None, axis_response_derivative=False,
                   paired_window_motion_weight=0., optical_motion_head=None, optical_motion_weight=0.,
                   local_window_weight=0., contact_geometry_weight=0.):
    z=encode_fork(encoder,sample,train_suffix) if encoded_start is None else encoded_start
    batch=len(z)
    impulse_targets = sample.get("contact_angular_impulse") if contact_impulse_weight else None
    impulse_steps = impulse_targets.size(2) if impulse_targets is not None else 0
    def rollout(actions, impulse_horizon=0):
        states=z[:,None].expand(-1,2,-1).reshape(batch*2,-1)
        commands=branch_actions(actions,sample["target"].size(2)).flatten(0,1)
        trajectory, impulses = [], []
        for tick, command in enumerate(commands.unbind(1)):
            if tick < impulse_horizon:
                states, impulse = world.step(states, command, return_impulse=True)
                impulses.append(impulse.reshape(batch, 2, 6, 3))
            else:
                states=world.step(states,command)
            trajectory.append(states.reshape(batch,2,-1))
        return torch.stack(trajectory,2), torch.stack(impulses,2) if impulses else None
    latent, impulse = rollout(sample["action"], impulse_steps)
    local_actions = None
    local_latent = latent
    if local_fraction != 1. and (reward_weight or task_return_weight):
        # The Actor uses the return slope near its command. Fit a central secant there.
        local_actions=torch.lerp(sample["action"].mean(1,keepdim=True),sample["action"],local_fraction)
        local_latent, _ = rollout(local_actions)
    physical=state_loss(world,latent,sample["target"],sample["drop"],sample["valid"])
    if optical_motion_weight:
        from orientation_replay import imagined_optical_motion_loss
        optical_motion = imagined_optical_motion_loss(optical_motion_head, z, latent, sample)
        physical = physical + optical_motion_weight * optical_motion
        if diagnostics is not None:
            diagnostics["fork_imagined_optical_turn_loss"] = optical_motion.detach()
    if impulse is not None:
        valid = (sample["valid"] & ~sample["drop"]).cumprod(dim=2).bool()[:, :, :impulse_steps]
        physical = physical + contact_impulse_weight * contact_impulse_error(impulse, impulse_targets, valid)
    if command_weight and {"start_command", "next_command"} <= sample.keys():
        physical = physical + command_weight * fork_command_error(world, command_head, z, latent, sample)
    if goal_embedding_weight and "goal_image" in sample and "physical_goal" in sample:
        physical=physical+goal_embedding_weight*branch_goal_embedding_loss(encoder,latent,sample)
    if task_return_weight and "physical_goal" in sample:
        if reset_latent is None:
            with torch.no_grad():
                reset_latent = encoder(unpack_image(sample["image"][:,0]),sample["prop"][:,0],torch.zeros_like(z))
        return_loss = task_return_contrast(
            world,z,local_latent,sample,reward,gamma,reset_latent,
            local_actions=local_actions,local_fraction=local_fraction,command_frame=command_frame,
            opposite_goals=task_return_opposite_goals)
        physical = physical + task_return_weight * return_loss
        if diagnostics is not None:
            diagnostics["fork_task_return_loss"] = return_loss.detach()
    contact_weight = contact_weight if "next_contact" in sample else 0.
    geometry_supervision = contact_geometry_weight > 0 and (
        {"start_contact_geometry", "next_contact_geometry", "next_image", "next_prop", "observed_valid"}
        <= sample.keys())
    observed_goal_gap = observed_goal_gap_weight > 0 and (
        {"physical_goal", "observed_valid", "next_image", "next_prop"} <= sample.keys())
    if (observation_weight or step_weight or pose_weight or reference_weight or contact_weight or
            observed_turn_weight or observed_goal_gap or paired_window_motion_weight
            or local_window_weight or geometry_supervision) and "observed_valid" in sample:
        train_observed = bool(pose_weight or reference_weight or contact_weight or observed_goal_gap
                              or paired_window_motion_weight or geometry_supervision)
        filtered = (observed_branches(encoder,z,sample,train=train_observed)
                    if measured_latents is None else measured_latents)
        if observation_weight:
            physical = physical + observation_weight*branch_observation_loss(latent,filtered.detach(),sample["observed_valid"])
        if step_weight:
            commands = branch_actions(sample["action"],latent.size(2))
            physical = physical + step_weight*observed_step_loss(world,z,filtered,commands,sample["observed_valid"])
        if pose_weight:
            physical = physical + pose_weight * fork_pose_error(world,z,filtered,latent,sample)
        if reference_weight:
            physical = physical + reference_weight * fork_reference_error(encoder,reference_head,z,filtered,latent,sample)
        if contact_weight:
            physical = physical + contact_weight * fork_contact_error(world,z,filtered,latent,sample)
        if geometry_supervision:
            from contact_geometry import contact_branch_loss
            contact = contact_branch_loss(world.contact_geometry_readout, z, filtered, latent, sample)
            physical = physical + contact_geometry_weight * contact
            if diagnostics is not None:
                diagnostics["fork_contact_geometry_loss"] = contact.detach()
        if observed_turn_weight:
            commands = branch_actions(sample["action"], latent.size(2))
            physical = physical + observed_turn_weight * observed_turn_error(world,z,filtered,commands,sample)
        if local_window_weight:
            from local_dynamics import WINDOW, fork_window_loss
            if latent.size(2) >= WINDOW:
                commands = branch_actions(sample["action"], latent.size(2))
                local = fork_window_loss(world, z, filtered, commands, sample)
                physical = physical + local_window_weight * local
                if diagnostics is not None:
                    diagnostics["fork_local_window_loss"] = local.detach()
        if observed_goal_gap:
            observed_gap = fork_goal_gap_loss(
                world.decode(filtered)[0], world.decode(z)[0], sample,
                minimum_deg=goal_gap_minimum_deg, steps=goal_gap_steps, observed_valid=sample["observed_valid"])
            physical = physical + observed_goal_gap_weight * observed_gap
            if diagnostics is not None:
                diagnostics["fork_observed_goal_gap_loss"] = observed_gap.detach()
        if paired_window_motion_weight:
            observed_held = sample["observed_valid"] & (sample["valid"] & ~sample["drop"]).cumprod(2).bool()
            origin = world.decode(z)[0]
            observed_motion, imagined_motion = (
                paired_window_motion_loss(world.decode(branch)[0], origin, sample["target"],
                                          sample["state"], observed_held)
                for branch in (filtered, latent)
            )
            physical = physical + .5 * paired_window_motion_weight * (observed_motion + imagined_motion)
            if diagnostics is not None:
                diagnostics["fork_observed_window_motion_loss"] = observed_motion.detach()
                diagnostics["fork_imagined_window_motion_loss"] = imagined_motion.detach()
    pred=world.decode(latent)[0]
    estimated=angular_difference(pred)
    true=angular_difference(sample["target"])
    held=sample["valid"] & ~sample["drop"]
    if paired_state_response_weight:
        physical = physical + paired_state_response_weight * paired_state_response_loss(
            pred, sample["target"], world.scale, held)
    if angular_velocity_weight:
        physical = physical + angular_velocity_weight * paired_angular_velocity_loss(
            pred, sample["target"], angular_velocity_scale, held)
    alive=held.all(1)
    length=true.norm(dim=-1)
    # Scale small angular differences in radians and discount directions below 0.5 degree.
    vector_error=F.smooth_l1_loss(5*estimated,5*true,reduction="none",beta=.10).mean(-1)
    cosine=(estimated*true).sum(-1)/(estimated.norm(dim=-1).clamp_min(.025)*length.clamp_min(.01))
    weight=(length/.12).clamp_max(1.)
    if turn_tick_weighting:
        tick_weight = fork_turn_weights(sample["target"], sample["state"], held)
        def contrast_average(value, valid):
            effective = tick_weight * valid
            return (value.masked_fill(~valid, 0.) * effective).sum() / effective.sum().clamp_min(1.)
    else:
        contrast_average = average
    direction=contrast_average((1-cosine)*weight,alive & (length>.00873))
    contrast=contrast_average(vector_error,alive)+.25*direction
    if reward_weight:
        start, _ = world.decode(z)
        ranking_pred=pred
        if local_actions is not None:
            ranking_pred=world.decode(local_latent)[0]
        contrast = contrast + reward_weight * fork_reward_loss(
            ranking_pred,start,sample,reward,local_fraction,opposite_in_snapshot_frame)
    if delta_weight:
        # Supervise the displacement of each arm as well as the difference between arms.
        start, _ = world.decode(z)
        expected = rot6d_to_matrix(sample["target"][...,-6:]) @ rot6d_to_matrix(sample["state"][:,-6:])[:,None,None].mT
        predicted = rot6d_to_matrix(pred[...,-6:]) @ rot6d_to_matrix(start[:,-6:])[:,None,None].mT
        angle = quat_log(matrix_to_quat(predicted @ expected.mT)).norm(dim=-1)
        valid = sample["valid"] & ~sample["drop"]
        motion = average(F.smooth_l1_loss(angle,torch.zeros_like(angle),beta=.04,reduction="none"),valid)
        physical = physical + delta_weight * motion
    if step_rotation_weight:
        start = world.decode(z)[0][:,None,None].expand(-1,2,1,-1)
        measured_start = sample["state"][:,None,None].expand_as(start)
        target = sample["target"]
        previous = torch.cat((start,pred[:,:,:-1]),2)
        measured_previous = torch.cat((measured_start,target[:,:,:-1]),2)
        motion = relative_rotation_loss(previous,pred,measured_previous,target,sample["valid"] & ~sample["drop"])
        physical = physical + step_rotation_weight * motion
    if axial_rotation_weight and "physical_goal" in sample:
        physical = physical + axial_rotation_weight*fork_axial_rotation_loss(pred,world.decode(z)[0],sample)
    if goal_gap_weight and "physical_goal" in sample:
        physical = physical + goal_gap_weight*fork_goal_gap_loss(
            pred,world.decode(z)[0],sample,minimum_deg=goal_gap_minimum_deg,steps=goal_gap_steps)
    if rotation_axis_response_weights is not None:
        if axis_response_derivative:
            axis_response = paired_rotation_derivative_loss(world, z, sample, rotation_axis_response_weights)
        else:
            axis_response = paired_rotation_axis_loss(pred, world.decode(z)[0], sample, rotation_axis_response_weights)
        physical = physical + axis_response
        if diagnostics is not None:
            diagnostics["fork_rotation_axis_response_loss"] = axis_response.detach()
    if response is not None:
        contrast = contrast + response.loss(world,z,sample)
    return physical+contrast, contrast.detach()
