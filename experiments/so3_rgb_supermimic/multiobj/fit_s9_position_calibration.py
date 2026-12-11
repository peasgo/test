"""Fit capture-time wrist position correction to a physical, image-derived training replay."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from s9_position_calibration import PositionCalibration


def examples(paths):
    inputs, targets, shapes, objects, seeds = [], [], [], [], set()
    for path in paths:
        d = torch.load(path, map_location='cpu', weights_only=True)
        meta = d['meta']
        if (meta['schema'] != 's9_physical_replay_v1' or meta.get('wrist_source', 'rendered_rgbd') != 'rendered_rgbd'
                or abs(meta['step_dt'] - .05) > 1e-7):
            raise ValueError('Expected 20 Hz transitions with live wrist images')
        if meta['seed'] in seeds:
            raise ValueError('Repeated replay seed')
        seeds.add(meta['seed'])
        # At action t+1 the one-tick wrist packet measures physical state at capture t.
        arrived = d['sensors'][1:, :, -11:]
        keep = d['active'][:-1] & d['active'][1:] & (arrived[...,9] > .5) & ((arrived[...,10] - .2).abs() < 1.e-5)
        measured = arrived[..., :9][keep]
        joints = d['sensors'][:-1, :, :42][keep]
        true_p = d['state'][:-2, :, 63:66][keep]
        inputs.append(torch.cat((measured, joints), 1))
        targets.append(true_p - .05 * measured[:, :3])
        observed_shape = meta['optical_shape']
        if observed_shape is None:
            raise ValueError('Target-image class estimate is required')
        shapes.append(observed_shape.expand(len(keep), -1, -1)[keep])
        objects.append(meta['object_id'].expand_as(keep)[keep])  # reporting only
    return tuple(torch.cat(x) for x in (inputs,targets,shapes,objects)), sorted(seeds)


def errors(delta):
    mm = 1000. * torch.linalg.vector_norm(delta, dim=-1)
    return dict(count=len(mm), mean_mm=float(mm.mean()),
                p50_p90_p99_mm=mm.quantile(torch.tensor([.5,.9,.99])).tolist(), max_mm=float(mm.max()))


@torch.no_grad()
def measure(model, group, *, by_object=False):
    inputs, target, shape, ids = group
    pred = torch.cat([model(x[:,:9], x[:,9:], s) for x,s in zip(inputs.split(4096), shape.split(4096), strict=True)])
    report = {'raw':errors(target), 'corrected':errors(target-pred), 'correction':errors(pred)}
    if by_object:
        report['per_object'] = {
            mesh: dict(raw=errors(target[ids==mesh]), corrected=errors((target-pred)[ids==mesh]))
            for mesh in ids.unique().tolist()}
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fit', nargs='+', type=Path, required=True)
    cli.add_argument('--development', nargs='+', type=Path, required=True)
    cli.add_argument('--test', nargs='+', type=Path, required=True)
    cli.add_argument('--transfer', nargs='+', type=Path)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--epochs', type=int, default=32)
    cli.add_argument('--threads', type=int, default=4)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(367051)
    torch.set_num_threads(args.threads)
    tables = {}
    seeds = {}
    for role in ('fit', 'development', 'test', 'transfer'):
        paths = getattr(args,role)
        if not paths:
            continue
        tables[role],seeds[role] = examples(paths)
        previous = {x for k,v in seeds.items() if k != role for x in v}
        if previous & set(seeds[role]):
            raise ValueError(f'Overlapping episode seeds in {role}')
    inputs, target, shape, _ = tables['fit']
    model = PositionCalibration()
    model.feature_mean.copy_(inputs.mean(0))
    model.feature_std.copy_(inputs.std(0, unbiased=False).clamp_min(.025))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.003)
    best = float('inf')
    history = []
    for epoch in range(1, args.epochs + 1):
        for idx in torch.randperm(len(inputs)).split(1024):
            x = inputs[idx]
            residual = 100. * (model(x[:, :9], x[:, 9:], shape[idx]) - target[idx])
            loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        report = measure(model, tables['development'])
        p50,p90,p99 = report['corrected']['p50_p90_p99_mm']
        score = p90 + .3*p99
        if score < best:
            best,best_epoch = score,epoch
            torch.save(model.checkpoint(),args.out/'model.pt')
        history.append(dict(epoch=epoch, p50_mm=p50, p90_mm=p90, p99_mm=p99))
        if epoch==1 or epoch%4==0:
            print(epoch,history[-1],flush=True)
    model = PositionCalibration.load(torch.load(args.out/'model.pt', weights_only=True), 'cpu')
    summary = dict(seeds=seeds, chosen_epoch=best_epoch, history=history,
                   results={k:measure(model,v,by_object=True) for k,v in tables.items() if k!='fit'},
                   fit_frames=len(inputs), files={k:[str(p.resolve()) for p in getattr(args,k)] for k in tables})
    (args.out/'evaluation.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print({k: {q:r[q] for q in ('raw','corrected')} for k,r in summary['results'].items()}, flush=True)


if __name__ == '__main__':
    main()
