"""Calibrate the existing image-pair readout on simulator-labeled wrist and goal images."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from task_adapter import geodesic_error, matrix_to_quat, matrix_to_rot6d, quat_to_matrix, rot6d_to_matrix
from transfer_policy import initialize


def image(pixels):
    # The Stage 0 collector quantizes signed relative depth from [-1,1] onto [0,255].
    rgb, depth = pixels.float().div(255).split([3, 1], dim=1)
    return torch.cat((rgb, 2 * depth - 1), dim=1)


@torch.no_grad()
def features(encoder, folder):
    groups = [[], []]
    for index, path in enumerate(sorted(folder.glob("batch_*.pt"))):
        data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        for start in range(0, len(data["wrist"]), 64):
            section = slice(start, start + 64)
            q = data["hand"][section].float()
            proprio = torch.cat((q, torch.zeros_like(q), torch.zeros_like(q)), dim=-1)
            z = encoder(image(data["wrist"][section]), proprio, q.new_zeros(len(q), 256))
            goal = encoder.encode_goal(image(data["goal"][section]))
            target = quat_to_matrix(data["goal_q"][section]) @ quat_to_matrix(data["cur_q"][section]).mT
            groups[index % 5 == 4].append((z, goal, matrix_to_rot6d(target)))
    return [tuple(map(torch.cat, zip(*chunks))) for chunks in groups]


@torch.no_grad()
def validate(head, group):
    z, goal, truth = group
    target = matrix_to_quat(rot6d_to_matrix(truth))
    angle = 2 * target[:, 0].abs().clamp(0, 1).acos().rad2deg()
    pred = matrix_to_quat(rot6d_to_matrix(head(z, goal)))
    error = geodesic_error(pred, target).rad2deg()
    primary = (angle >= 25) & (angle <= 55)
    return dict(count=len(z), primary_count=int(primary.sum()), mean=float(error.mean()),
                primary_mean=float(error[primary].mean()), primary_within14=float((error[primary]<14.32).float().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(7806)
    torch.set_num_threads(5)
    saved = torch.load(args.models, map_location="cpu", weights_only=True)
    policy = initialize(Path(saved["vision_source"])).eval()
    policy.encoder.load_state_dict(saved["encoder"])
    from relative_motor import restore_motor
    restore_motor(policy,saved)
    train, validation = features(policy.encoder, args.data)
    head = policy.actor.comparator.requires_grad_(True)
    baseline = validate(head, validation)
    best = baseline
    best_weights = copy.deepcopy(head.state_dict())
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-5)
    z, goal, truth = train
    angle = 2 * matrix_to_quat(rot6d_to_matrix(truth))[:, 0].abs().clamp(0, 1).acos().rad2deg()
    importance = torch.where(angle < 80, 1., .20)
    history = []
    for epoch in range(15):
        for ix in torch.randperm(len(z)).split(160):
            pred = head(z[ix], goal[ix])
            per = F.smooth_l1_loss(pred, truth[ix], beta=.15, reduction="none").mean(-1)
            loss = (per * importance[ix]).sum() / importance[ix].sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.)
            optimizer.step()
        metrics = validate(head, validation)
        history.append(metrics)
        if metrics["primary_mean"] < best["primary_mean"]:
            best, best_weights = metrics, copy.deepcopy(head.state_dict())
        print(epoch + 1, metrics, flush=True)
    head.load_state_dict(best_weights)
    saved["actor"] = policy.actor.state_dict()
    saved["goal_head"] = best_weights
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(saved, args.out / "models.pt")
    torch.jit.script(policy.eval()).save(str(args.out / "goal_calibrated.ts"))
    report = dict(source=str(args.models.resolve()), data=str(args.data.resolve()), train_count=len(z),
                  baseline=baseline, best=best, epochs=history)
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
