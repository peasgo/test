"""Compare latent, public history, and privileged contact readouts on fixed action forks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_y_positive_candidates import rotation
from learning import unpack_image
from score_y_positive_candidates import interval
from task_adapter import quat_log, relative_quat

STEPS = (4, 8)
MODES = ("frozen_latent", "public_history", "public_plus_contact_truth")
LEVER_SCALE_M = .03


def measured_response(branch, include_rotation_vector=False):
    current = branch["target"][:, [step - 1 for step in STEPS]]
    root_q = rotation(branch["state"])
    turn = quat_log(relative_quat(root_q[:, None], rotation(current))).rad2deg()
    if not include_rotation_vector:
        turn = turn[..., 1:2]
    response = torch.cat((current[..., 48:51], turn), dim=-1)
    valid = (branch["valid"] & ~branch["drop"])[:, [step - 1 for step in STEPS]]
    return response, valid


def load_panel(directory, future_joint=False):
    parts = []
    for file in sorted(directory.glob("seed_*.pt")):
        packet = torch.load(file, weights_only=True, mmap=True, map_location="cpu")
        limbs = packet["runs"]
        original = limbs[0]
        if not torch.equal(original["first"]["action"], original["repeat"]["action"]):
            raise ValueError(f"Original action replay failed in {file}")
        centers = [measured_response(original[run], future_joint) for run in ("first", "repeat")]
        original_command = original["first"]["action"][:, :STEPS[-1]]
        outcome, repeated, valid, act = [], [], [], []
        motion, motion_masks = [], []
        for row in limbs[1:]:
            if not torch.equal(row["first"]["action"], row["repeat"]["action"]):
                raise ValueError(f"Action replay failed in {file}")
            scores = []
            keep = packet["eligible"].clone()
            for run in ("first", "repeat"):
                keep &= row[run]["matched"] & original[run]["matched"]
            support = keep[:, None].expand(-1, len(STEPS)).clone()
            for (ref, ref_live), run in zip(centers, ("first", "repeat"), strict=True):
                actual, live = measured_response(row[run], future_joint)
                scores.append(actual - ref)
                support &= live & ref_live
            outcome.append(scores[0])
            repeated.append(scores[1])
            valid.append(support)
            commands = row["first"]["action"][:, :STEPS[-1]]
            act.append(torch.cat((original_command, commands - original_command), dim=-1))
            if future_joint:
                # Read joints from the first execution and score the object in the repeat.
                base = original["first"]["target"][:, :STEPS[-1], :42]
                measured = row["first"]["target"][:, :STEPS[-1], :42]
                motion.append(torch.cat((base, measured - base), dim=-1))
                motion_valid = keep[:, None].expand(-1, STEPS[-1]).clone()
                for branch in (row["first"], original["first"], row["repeat"], original["repeat"]):
                    motion_valid &= (branch["valid"] & ~branch["drop"])[:, :STEPS[-1]]
                motion_valid = motion_valid.cumprod(dim=-1).bool()
                motion_masks.append(motion_valid)
                support &= motion_valid[:, [step - 1 for step in STEPS]]
        first, repeat = torch.stack(outcome, dim=1), torch.stack(repeated, dim=1)
        y_index = 4 if future_joint else 3
        first_y, repeat_y = first[..., y_index], repeat[..., y_index]
        geometry = packet["root_geometry"]
        keep = packet["eligible"] & original["first"]["matched"] & original["repeat"]["matched"]
        sample = {
            "z": packet["initial_latent"], "image": packet["history_image"], "prop": packet["history_prop"],
            "truth": torch.cat((original["first"]["state"], geometry.flatten(1)), dim=-1),
            "contact": packet["root_contact"], "lever": geometry[..., 1:4],
            "action": torch.stack(act, dim=1), "mask": torch.stack(valid, dim=1),
            "response": repeat if future_joint else .5 * (first + repeat),
            "stable_y": ((first_y * repeat_y > 0) & (first_y.abs() >= 1.) & (repeat_y.abs() >= 1.)),
            "seed": torch.full_like(keep, packet["meta"]["seed"], dtype=torch.long),
            "lane": torch.arange(len(keep)),
        }
        if future_joint:
            sample["motion"] = torch.stack(motion, dim=1)
            sample["motion_mask"] = torch.stack(motion_masks, dim=1)
            sample["geometry"] = geometry
            turn_first, turn_repeat = first[..., 3:], repeat[..., 3:]
            angle = torch.minimum(turn_first.norm(dim=-1), turn_repeat.norm(dim=-1))
            agrees = F.cosine_similarity(turn_first, turn_repeat, dim=-1) >= .5
            sample["stable_rotation"] = (angle >= 1.) & agrees
            sample["rotation_weight"] = (angle.clamp(max=10.) / 10.) * sample["stable_rotation"]
        parts.append({name: t[keep] for name, t in sample.items()})
    if not parts:
        raise ValueError(f"No labeled contact records in {directory}")
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


class ContactProbe(nn.Module):
    def __init__(self, example, mode, measured_joints=False):
        super().__init__()
        self.mode = mode
        self.hidden = 48 if "motion" in example else 96
        self.measured_joints = measured_joints
        if mode == "frozen_latent":
            self.latent = nn.Sequential(nn.Linear(example["z"].size(-1), self.hidden),
                                        nn.LayerNorm(self.hidden), nn.SiLU())
        else:
            self.camera = nn.Sequential(nn.Conv2d(4, 12, 5, stride=2, padding=2), nn.SiLU(),
                                        nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
                                        nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(288, 64), nn.SiLU())
            self.proprio = nn.Sequential(nn.Linear(example["prop"].size(-1), 48), nn.LayerNorm(48), nn.SiLU())
            self.history = nn.GRU(112, self.hidden, batch_first=True)
        if mode == "public_plus_contact_truth":
            self.truth = nn.Sequential(nn.Linear(example["truth"].size(-1), self.hidden),
                                       nn.LayerNorm(self.hidden), nn.SiLU())
            self.combine = nn.Sequential(nn.Linear(2 * self.hidden, self.hidden), nn.LayerNorm(self.hidden), nn.SiLU())
        else:
            self.readout = nn.Linear(self.hidden, 24)
        action_width = example["action"].size(-1)
        self.motion = None
        if "motion" in example:
            self.motion = nn.Sequential(nn.Linear(example["motion"].size(-1), 16), nn.LayerNorm(16), nn.SiLU())
            action_width += 16
        self.actions = nn.GRU(action_width, self.hidden, batch_first=True)
        self.response_width = example["response"].size(-1)
        self.future = nn.Sequential(nn.Linear(self.hidden, self.hidden), nn.SiLU(),
                                    nn.Linear(self.hidden, self.response_width))

    def encode(self, batch):
        if self.mode == "frozen_latent":
            return self.latent(batch["z"])
        image = batch["image"]
        image = unpack_image(image.flatten(0, 1))
        visual = self.camera(F.interpolate(image, size=(32, 42), mode="bilinear", align_corners=False))
        visual = visual.reshape(batch["prop"].size(0), -1, 64)
        proprio = self.proprio(batch["prop"])
        _, hidden = self.history(torch.cat((visual, proprio), dim=-1))
        if self.mode == "public_history":
            return hidden[0]
        privileged = self.truth(batch["truth"])
        return self.combine(torch.cat((hidden[0], privileged), dim=-1))

    def forward(self, batch):
        root = self.encode(batch)
        actions = batch["action"]
        if self.motion is not None:
            joints = batch["motion"] if self.measured_joints else torch.zeros_like(batch["motion"])
            actions = torch.cat((actions, self.motion(joints)), dim=-1)
        initial = root.repeat_interleave(actions.size(1), dim=0).unsqueeze(0)
        trace, _ = self.actions(actions.flatten(0, 1), initial.contiguous())
        predicted = self.future(trace[:, [s - 1 for s in STEPS]]).reshape(
            *actions.shape[:2], len(STEPS), self.response_width)
        if self.mode == "public_plus_contact_truth":
            # Oracle inputs are not scored on reproducing the initial labels supplied to them.
            return predicted, None, None
        logits, lever = self.readout(root).split((6, 18), dim=-1)
        return predicted, logits, lever.unflatten(-1, (6, 3))


class ContactMomentProbe(nn.Module):
    """Use measured root geometry for a per-group moment feature on fixed offline branches."""

    def __init__(self, example, measured_joints):
        super().__init__()
        self.measured_joints = measured_joints
        groups = example["geometry"].size(1)
        features = 24
        self.root = nn.Linear(example["truth"].size(-1), groups * 3)
        self.joints = nn.Linear(example["motion"].size(-1), features, bias=False)
        self.force = nn.Linear(example["action"].size(-1) + features, groups * 3, bias=False)
        self.response = nn.Linear(2 * groups * 3 + example["action"].size(-1) + features, 6, bias=False)

    def forward(self, batch):
        joints = batch["motion"] if self.measured_joints else torch.zeros_like(batch["motion"])
        command = torch.cat((batch["action"], self.joints(joints).tanh()), dim=-1)
        geometry = batch["geometry"]
        present = geometry[:, None, None, :, :1] > 0
        lever = geometry[:, None, None, :, 1:4] / LEVER_SCALE_M
        gain = 1. + self.root(batch["truth"]).tanh()
        force = self.force(command) * gain[:, None, None, :]
        moment = torch.linalg.cross(lever, force.unflatten(-1, (-1, 3)))
        moment = (moment * present).flatten(-2)
        mean = moment.cumsum(dim=2) / torch.arange(1, moment.size(2) + 1, device=moment.device)[None, None, :, None]
        readings = torch.cat((command, moment, mean), dim=-1)
        return self.response(readings[:, :, [step - 1 for step in STEPS]]), None, None


def scales(train):
    selected = train["response"][train["mask"]]
    if not len(selected):
        raise ValueError("No valid dynamics targets in the training groups")
    norms = {"prop_center": train["prop"].mean((0, 1)),
             "prop_scale": train["prop"].std((0, 1), unbiased=False).clamp_min(.05),
             "truth_center": train["truth"].mean(0),
             "truth_scale": train["truth"].std(0, unbiased=False).clamp_min(.01),
             "response": selected.square().mean(0).sqrt().clamp_min(.02)}
    if "motion" in train:
        motion = train["motion"][train["motion_mask"]]
        norms["motion_center"] = motion.mean(0)
        norms["motion_scale"] = motion.std(0, unbiased=False).clamp_min(.01)
    return norms


def take(data, indices, norms, device):
    batch = {name: value[indices].to(device) for name, value in data.items()}
    for name in ("prop", "truth", "motion"):
        if name not in batch:
            continue
        center = norms[name + "_center"]
        scale = norms[name + "_scale"]
        batch[name] = ((batch[name] - center) / scale).clamp(-12., 12.)
    return batch


def loss_for(model, batch, scale):
    pred, logits, lever = model(batch)
    target = batch["response"] / scale
    mask = batch["mask"]
    error = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
    loss = (error * mask).sum() / mask.sum().clamp_min(1)
    if "rotation_weight" in batch:
        weight = batch["rotation_weight"] * mask
        step_weight = target.new_tensor((.25, 1.))
        rot_weight = weight * step_weight
        rotation_loss = F.smooth_l1_loss(pred[..., 3:], target[..., 3:], reduction="none").mean(-1)
        omega_loss = F.smooth_l1_loss(pred[..., :3], target[..., :3], reduction="none").mean(-1)
        loss = (rotation_loss * rot_weight).sum() / rot_weight.sum().clamp_min(1.)
        loss = loss + .15 * (omega_loss * weight).sum() / weight.sum().clamp_min(1.)
    if logits is not None:
        exists = batch["contact"]
        loss = loss + F.binary_cross_entropy_with_logits(logits, exists.float())
        lever_diff = F.smooth_l1_loss(lever, batch["lever"] / LEVER_SCALE_M, reduction="none").mean(-1)
        loss = loss + (lever_diff * exists).sum() / exists.sum().clamp_min(1)
    return loss


@torch.no_grad()
def evaluate(model, data, norms, device):
    assembled, contact, levers = [], [], []
    for ids in torch.arange(len(data["z"])).split(16):
        batch = take(data, ids, norms, device)
        predicted, logits, lever = model(batch)
        assembled.append((predicted * norms["response"]).cpu())
        if logits is not None:
            contact.append(logits.cpu() >= 0.)
            levers.append(lever.cpu() * LEVER_SCALE_M)
    prediction = torch.cat(assembled)
    result = {"grasps": len(data["z"]), "steps": {}}
    if contact:
        actual, pred = data["contact"], torch.cat(contact)
        tp, fp, fn = (pred & actual).sum(), (pred & ~actual).sum(), (~pred & actual).sum()
        result["root_contact"] = {"f1": float(2 * tp / (2 * tp + fp + fn).clamp_min(1)),
                                  "all_positive_baseline_f1": float(2 * actual.sum() /
                                                                   (actual.numel() + actual.sum())),
                                  "positive_labels": int(actual.sum()), "true_positives": int(tp),
                                  "false_positives": int(fp), "false_negatives": int(fn)}
        lever_mm = (torch.cat(levers) - data["lever"]).norm(dim=-1)[actual] * 1000.
        result["root_contact"]["active_lever_error_mm"] = float(lever_mm.mean()) if len(lever_mm) else None
    else:
        result["root_contact"] = {"labels_supplied_to_dynamics_probe": True}
    seeds = data["seed"]
    y_index = 4 if "motion" in data else 3
    for index, step in enumerate(STEPS):
        valid = data["mask"][..., index]
        predicted = prediction[..., index, :]
        actual = data["response"][..., index, :]
        omega_measured = actual[..., :3].norm(dim=-1)
        omega_predicted = predicted[..., :3].norm(dim=-1)
        omega_projection = (predicted[..., :3] * actual[..., :3]).sum(-1) / omega_measured.clamp_min(1e-6)
        good_y = valid & data["stable_y"][..., index]
        correct = (predicted[..., y_index] * actual[..., y_index] > 0) & good_y
        active = good_y.any(1)
        measured_sum = omega_measured[valid].sum().clamp_min(1e-6)
        result["steps"][str(step)] = {
            "compared_arms": int(valid.sum()),
            "omega_amplitude_retention": float(omega_predicted[valid].sum() / measured_sum),
            "omega_aligned_retention": float(omega_projection[valid].sum() / measured_sum),
            "y_stable_arms": int(good_y.sum()), "y_correct_arms": int(correct.sum()),
            "y_grasp_direction_fraction": interval(
                (correct.sum(1)[active] / good_y.sum(1)[active]).tolist(), seeds[active].tolist()),
        }
        if "stable_rotation" in data:
            magnitude = actual[..., 3:].norm(dim=-1)
            projection = (predicted[..., 3:] * actual[..., 3:]).sum(-1) / magnitude.clamp_min(1e-6)
            stable = valid & data["stable_rotation"][..., index]
            result["steps"][str(step)].update(
                repeat_stable_rotation_arms=int(stable.sum()),
                rotation_aligned_retention=float(projection[valid].sum() / magnitude[valid].sum().clamp_min(1e-6)),
                stable_rotation_aligned_retention=(float(projection[stable].sum() / magnitude[stable].sum())
                                                   if stable.any() else None),
            )
    return result, prediction


def compare_predictions(baseline, challenger, data):
    comparisons = {}
    y_index = 4 if "motion" in data else 3
    for index, step in enumerate(STEPS):
        valid = data["mask"][..., index]
        actual = data["response"][..., index, :]
        seed = data["seed"]
        active = valid.any(1)
        error = [
            ((prediction[..., index, :3] - actual[..., :3]).norm(dim=-1).masked_fill(~valid, 0.).sum(1)
             / valid.sum(1).clamp_min(1))
            for prediction in (baseline, challenger)
        ]
        direction_mask = valid & data["stable_y"][..., index]
        stable = direction_mask.any(1)
        direction = [(direction_mask & (prediction[..., index, y_index] * actual[..., y_index] > 0)).sum(1) /
                     direction_mask.sum(1).clamp_min(1) for prediction in (baseline, challenger)]
        comparisons[str(step)] = {
            "omega_error_reduction_rad_per_s": interval((error[0] - error[1])[active].tolist(), seed[active].tolist()),
            "y_direction_gain_pp": interval((100. * (direction[1] - direction[0]))[stable].tolist(),
                                            seed[stable].tolist()),
        }
        if "stable_rotation" in data:
            rotation_mask = valid & data["stable_rotation"][..., index]
            included = rotation_mask.any(1)
            angular_norm = actual[..., 3:].norm(dim=-1).clamp_min(1e-6)
            delta = challenger[..., index, 3:] - baseline[..., index, 3:]
            projected = (delta * actual[..., 3:]).sum(-1) / angular_norm
            projection_gain = projected.masked_fill(~rotation_mask, 0.).sum(1)
            total = angular_norm.masked_fill(~rotation_mask, 0.).sum(1).clamp_min(1e-6)
            comparisons[str(step)]["stable_rotation_alignment_gain_pp"] = interval(
                (100. * projection_gain / total)[included].tolist(), seed[included].tolist())
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "held", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--updates", type=int, default=220)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--future-joint-diagnostic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.updates < 1 or args.batch < 1:
        parser.error("Probe optimization needs positive updates and batch size")
    if args.device != "cpu" and torch.cuda.device_count() != 1:
        parser.error("Expose exactly one authorized GPU")
    train, held = [load_panel(path, args.future_joint_diagnostic) for path in (args.train, args.held)]
    train_seeds, held_seeds = sorted(set(train["seed"].tolist())), sorted(set(held["seed"].tolist()))
    if not train_seeds or not held_seeds or set(train_seeds) & set(held_seeds):
        raise ValueError("Training and held contact records need disjoint seeds")
    norms = {key: value.to(args.device) for key, value in scales(train).items()}
    schedule = torch.randint(len(train["z"]), (args.updates, args.batch),
                             generator=torch.Generator().manual_seed(20261207))
    report = {"train_seeds": train_seeds, "held_seeds": held_seeds, "updates": args.updates,
              "batch": args.batch, "probes": {}}
    probes = [(mode, mode, False) for mode in MODES]
    pairs = list(zip(MODES, MODES[1:]))
    if args.future_joint_diagnostic:
        probes = [(f"{model}_{arm}", model, measured)
                  for model in ("public_plus_contact_truth", "truth_contact_moment")
                  for arm, measured in (("action", False), ("measured_joints", True))]
        pairs = [(probes[0][0], probes[1][0]), (probes[2][0], probes[3][0])]
        report["response_execution"] = "repeat"
        report["measured_joint_execution"] = "first"
        report["primary_metric"] = "step8_stable_rotation_aligned_retention"
        report["rotation_support"] = "both executions >=1 deg and cosine >=0.5"
    held_predictions = {}
    for name, mode, use_joints in probes:
        torch.manual_seed(1729)
        if mode == "truth_contact_moment":
            model = ContactMomentProbe(train, measured_joints=use_joints)
        else:
            model = ContactProbe(train, mode, measured_joints=use_joints)
        model = model.to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
        for ids in schedule:
            batch = take(train, ids, norms, args.device)
            loss = loss_for(model, batch, norms["response"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            opt.step()
        model.eval()
        train_report, _ = evaluate(model, train, norms, args.device)
        held_report, held_predictions[name] = evaluate(model, held, norms, args.device)
        report["probes"][name] = {"train": train_report, "held": held_report}
        print(name, json.dumps(held_report), flush=True)
    report["held_paired_comparisons"] = {
        f"{challenger}_vs_{baseline}": compare_predictions(held_predictions[baseline], held_predictions[challenger], held)
        for baseline, challenger in pairs
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
