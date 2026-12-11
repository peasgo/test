"""Short latent rollouts seeded from the public histories of measured action forks."""
import torch
from torch.nn import functional as F

from learning import average
from task_adapter import matrix_to_quat, quat_log, rot6d_to_matrix


WINDOW = 4


def command_traces(actions, retention, initial=None):
    """Compute the exponential histories of public commands along their time axis."""
    if initial is None:
        memory = actions.new_zeros(*actions.shape[:-2], len(retention), actions.size(-1))
    else:
        memory = initial.unflatten(-1, (len(retention), actions.size(-1)))
    traces = []
    for action in actions.unbind(dim=-2):
        memory = torch.lerp(action.unsqueeze(-2), memory, retention[:, None])
        traces.append(memory.flatten(-2))
    return torch.stack(traces, dim=-2)


def select_windows(data, offsets):
    """Extract command windows and use simulated poses only for supervision."""
    count = len(offsets)
    rows = torch.arange(count, device=offsets.device)[:, None, None]
    arms = torch.arange(2, device=offsets.device)[None, :, None]
    tick = offsets[:, None, None] + torch.arange(WINDOW, device=offsets.device)
    initial = data["latent"][:, None, None].expand(-1, 2, 1, -1)
    observed = torch.cat((initial, data["observed"]), dim=2)
    first = observed[rows, arms, offsets[:, None, None]].squeeze(dim=2)
    start = data["state"][:, None, None].expand(-1, 2, 1, -1)
    poses = torch.cat((start, data["target"]), dim=2)
    replay = torch.cat((start, data["repeated"]), dim=2)
    previous = poses[rows, arms, offsets[:, None, None]].squeeze(dim=2)
    repeated_previous = replay[rows, arms, offsets[:, None, None]].squeeze(dim=2)
    live = data["both_live"].cumprod(dim=-1).bool()
    return dict(
        initial=first, actions=data["action"][rows, arms, tick],
        target=poses[rows, arms, tick + 1], measured_start=previous,
        repeat=replay[rows, arms, tick + 1], repeat_start=repeated_previous,
        live=live.gather(1, tick[:, 0]),
    )


def turn_vectors(end, begin):
    current = rot6d_to_matrix(end[..., -6:])
    origin = rot6d_to_matrix(begin[..., -6:]).unsqueeze(dim=2)
    return quat_log(matrix_to_quat(current @ origin.mT))


def window_loss(world, batch, offsets, with_pair):
    snippet = select_windows(batch, offsets)
    latent = snippet["initial"]
    with torch.no_grad():
        decoded_start = world.decode(latent)[0]
        measured = turn_vectors(snippet["target"], snippet["measured_start"])
        repeated = turn_vectors(snippet["repeat"], snippet["repeat_start"])
    predictions = []
    for command in snippet["actions"].unbind(dim=2):
        latent = world.step(latent, command)
        predictions.append(world.decode(latent)[0])
    decoded = torch.stack(predictions, dim=2)
    estimated = turn_vectors(decoded, decoded_start)
    live = snippet["live"]
    scale = measured.norm(dim=-1, keepdim=True).clamp_min(.06)
    residual = (estimated - measured) / scale
    raw = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.25, reduction="none").sum(dim=-1)
    error = average(raw.mean(dim=1), live)
    if with_pair:
        expected = measured[:, 0] - measured[:, 1]
        replayed = repeated[:, 0] - repeated[:, 1]
        magnitude = torch.minimum(expected.norm(dim=-1), replayed.norm(dim=-1))
        reliable = live & (magnitude >= .025) & (F.cosine_similarity(expected, replayed, dim=-1) > .5)
        reference = .5 * (expected + replayed)
        predicted = estimated[:, 0] - estimated[:, 1]
        difference = (predicted - reference) / reference.norm(dim=-1, keepdim=True).clamp_min(.045)
        pair = F.smooth_l1_loss(difference, torch.zeros_like(difference), beta=.25, reduction="none").sum(dim=-1)
        error = error + average(pair, reliable)
    return error


def fork_window_loss(world, initial, observed, actions, sample):
    """Apply short-window supervision alongside the joint Stage 2 reconstruction and prediction."""
    with_pair = {"replicate_target", "replicate_valid", "replicate_drop"} <= sample.keys()
    live = sample["valid"] & ~sample["drop"] & sample["observed_valid"]
    if with_pair:
        live &= sample["replicate_valid"] & ~sample["replicate_drop"]
    max_offset = actions.size(2) - WINDOW
    choices = torch.tensor([0, 0, 0, 1, 2, 4, 8, 12, 16], device=initial.device)
    choices = choices[choices <= max_offset]
    both_live = live.all(dim=1).cumprod(dim=-1).bool()
    eligible = both_live[:, choices]
    probabilities = eligible | ~eligible.any(dim=1, keepdim=True)
    batch = dict(latent=initial.detach(), observed=observed.detach(), action=actions,
                 state=sample["state"], target=sample["target"],
                 repeated=sample.get("replicate_target", sample["target"]), both_live=both_live)
    offsets = choices[torch.multinomial(probabilities.float(), 1).flatten()]
    return window_loss(world, batch, offsets, with_pair)
