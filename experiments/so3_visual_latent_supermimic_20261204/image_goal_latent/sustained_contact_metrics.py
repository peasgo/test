"""Summarize held hand contact and angular impulse predictions."""

import torch

IMPULSE_STEPS = (1, 3, 8, 20)
IMPULSE_SUPPORT = 1e-7
CONTACT_REGIONS = ("thumb", "index", "middle", "ring", "little", "palm")


def contact_calibration(records):
    measured, estimated = [], []
    for record in records:
        if "start_contact_measured" not in record:
            continue
        lanes = record["lane"]
        indices = torch.stack([torch.where(lanes == lane)[0][0] for lane in lanes.unique()])
        measured.append(record["start_contact_measured"][indices])
        estimated.append(record["start_contact_probability"][indices])
    if not measured:
        return None
    measured = torch.cat(measured).float()
    estimated = torch.cat(estimated)
    return {"grasps": len(measured), "by_region": {
        name: {"measured_rate": float(measured[:, index].mean()),
               "mean_probability": float(estimated[:, index].mean()),
               "brier": float((estimated[:, index] - measured[:, index]).square().mean())}
        for index, name in enumerate(CONTACT_REGIONS)
    }}


def impulse_response(records):
    measured_records = [record for record in records if "measured_net_impulse_gap" in record]
    if not measured_records:
        return None
    names = ("measured", "repeated", "blind", "prev_observation")
    impulses = {name: torch.cat([record[name + "_net_impulse_gap"] for record in measured_records])
                for name in names}
    valid = torch.cat([record["held"] for record in measured_records])
    summary = {}
    for step in IMPULSE_STEPS:
        tick = step - 1
        held = valid[:, tick]
        measured, repeated = (impulses[name][:, tick] for name in ("measured", "repeated"))
        stable = held & (measured.norm(dim=-1) > IMPULSE_SUPPORT) & (repeated.norm(dim=-1) > IMPULSE_SUPPORT)
        stable &= torch.nn.functional.cosine_similarity(measured, repeated, dim=-1, eps=IMPULSE_SUPPORT) >= .5
        physical = (measured + repeated) * .5
        row = {"held_pairs": int(held.sum()), "vector_support": int(stable.sum())}
        for name in ("blind", "prev_observation"):
            prediction = impulses[name][:, tick]
            estimates, targets = prediction[stable], physical[stable]
            directions = {}
            for axis, sign in (("y+", 1), ("y-", -1)):
                support = held & (measured[:, 1] * sign > IMPULSE_SUPPORT)
                support &= repeated[:, 1] * sign > IMPULSE_SUPPORT
                directions[axis] = {"support": int(support.sum()),
                                    "correct": int((prediction[support, 1] * sign > 0.).sum())}
            row[name] = {
                "median_vector_cosine": float(torch.nn.functional.cosine_similarity(
                    estimates, targets, dim=-1, eps=IMPULSE_SUPPORT).median()) if len(targets) else None,
                "relative_magnitude": float(estimates.norm(dim=-1).sum()
                                            / targets.norm(dim=-1).sum()) if len(targets) else None,
                "axis_direction": directions,
            }
        summary[str(step)] = row
    return summary
