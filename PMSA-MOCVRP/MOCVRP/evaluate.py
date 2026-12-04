"""Evaluate ordinary per-instance hypervolume for any of the seven CVRP tasks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import CVRPEnv, augment_xy, random_problems
from .model import CVRPModel
from .preferences import TASKS


DISTANCE_REFERENCES = {20: 30., 50: 45., 100: 80.}
AUTHOR_DATA = (Path(__file__).resolve().parents[2] / 'downloads' / 'mtpomo_paper'
               / 'testdata_cvrp_size100.pt')


def preference_grid(task, pair_divisions, tri_divisions):
    axes = list(TASKS[task])
    if len(axes) == 1:
        grid = [(1.,)]
    elif len(axes) == 2:
        grid = [(1 - i / pair_divisions, i / pair_divisions)
                for i in range(pair_divisions + 1)]
    else:
        grid = [(i / tri_divisions, j / tri_divisions, (tri_divisions - i - j) / tri_divisions)
                for i in range(tri_divisions + 1) for j in range(tri_divisions - i + 1)]
    directions = torch.zeros(len(grid), 3)
    directions[:, axes] = torch.tensor(grid)
    return directions


def hypervolume(points, reference):
    """Exact union volume of minimization boxes for up to three objectives."""
    points = points[(points < reference).all(axis=1)]
    if not len(points):
        return 0.
    if len(reference) == 1:
        return reference[0] - points.min()
    if len(reference) == 2:
        ordered = points[np.argsort(points[:, 0])]
        widths = np.diff(ordered[:, 0], append=reference[0])
        heights = reference[1] - np.minimum.accumulate(ordered[:, 1])
        return widths @ heights
    levels = np.unique(points[:, 2])
    widths = np.diff(levels, append=reference[2])
    return sum(width * hypervolume(points[points[:, 2] <= level, :2], reference[:2])
               for width, level in zip(widths, levels))


@torch.inference_mode()
def solve_preferences(model, xy, demand, preferences, objective_scales, batch_size, augmentation):
    """Return [instance, preference, D/M/V] costs, selected by raw weighted sum."""
    device = next(model.parameters()).device
    directions = torch.as_tensor(preferences, device=device, dtype=xy.dtype).reshape(-1, 3)
    scaled = directions * torch.as_tensor(objective_scales, device=device, dtype=xy.dtype)
    model_preferences = scaled / scaled.sum(dim=-1, keepdim=True)
    all_costs = []
    for start in range(0, len(xy), batch_size):
        coords = xy[start:start + batch_size].to(device)
        demands = demand[start:start + batch_size].to(device)
        count = len(coords)
        if augmentation == 8:
            coords = augment_xy(coords)
            demands = demands.repeat(8, 1)
        front = []
        for raw, pref in zip(directions, model_preferences):
            env = CVRPEnv(coords, demands)
            model.pre_forward(env, pref)
            costs = None
            while costs is None:
                selected, _ = model(env, greedy=True)
                costs = env.step(selected)
            candidates = costs.reshape(augmentation, count, -1, 3).transpose(0, 1).reshape(count, -1, 3)
            best = (candidates * raw).sum(dim=-1).argmin(dim=1)
            front.append(candidates[torch.arange(count, device=device), best])
        all_costs.append(torch.stack(front, dim=1).cpu().numpy())
    return np.concatenate(all_costs)


def mean_hv(costs, indices, reference):
    """Mean normalized per-instance HV on just the requested objectives."""
    ref = np.asarray(reference, dtype=float)[list(indices)]
    fronts = np.asarray(costs)[:, :, list(indices)]
    return float(sum(hypervolume(points, ref) for points in fronts) / (len(fronts) * ref.prod()))


def evaluate_task(model, xy, demand, task, reference, *, objective_scales=(1., 1., 1.),
                  batch_size=8, augmentation=1, pair_divisions=100, tri_divisions=13):
    directions = preference_grid(task, pair_divisions, tri_divisions)
    costs = solve_preferences(model, xy, demand, directions, objective_scales, batch_size, augmentation)
    return mean_hv(costs, TASKS[task], reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    data = parser.add_mutually_exclusive_group()
    data.add_argument('--data', type=Path, help='Author-format .pt file (default: published CVRP100 set)')
    data.add_argument('--generate', action='store_true', help='Use seeded uniform CVRP instances')
    parser.add_argument('--size', type=int, default=100, help='Customer count for generated instances')
    parser.add_argument('--instances', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    parser.add_argument('--augmentation', type=int, choices=(1, 8), default=1)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--pair-divisions', type=int, default=100, help='100 gives 101 directions per pair')
    parser.add_argument('--tri-divisions', type=int, default=13, help='13 gives 105 three-objective directions')
    parser.add_argument('--reference', type=float, nargs=3, metavar=('D', 'M', 'V'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, help='Optional JSON report')
    args = parser.parse_args()
    if min(args.instances, args.batch_size, args.pair_divisions, args.tri_divisions) < 1:
        parser.error('Instance count, batch size and preference divisions must be positive')

    if args.generate:
        torch.manual_seed(args.seed)
        xy, demand = random_problems(args.instances, args.size, 'cpu')
        dataset = f'generated, seed={args.seed}'
    else:
        path = args.data or AUTHOR_DATA
        data = torch.load(path, map_location='cpu', weights_only=True)
        if args.instances > len(data['node_data']):
            parser.error(f'{path} contains only {len(data["node_data"])} instances')
        xy = data['node_data'][:args.instances]
        demand = data['demand_data'][:args.instances].reshape(len(xy), -1)
        demand = torch.cat((demand.new_zeros(len(xy), 1), demand), dim=1)
        dataset = str(path.resolve())
    size = xy.size(1) - 1
    reference = args.reference
    if reference is None:
        distance_ref = DISTANCE_REFERENCES.get(size)
        if distance_ref is None:
            parser.error('Provide --reference D M V for this problem size')
        # Published Bi-CVRP box, plus a strict upper bound on nonempty routes.
        reference = [distance_ref, 4., size + 1.]
    if not np.all(np.isfinite(reference)) or min(reference) <= 0:
        parser.error('References must be positive and finite')

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = CVRPModel(**checkpoint['model_params']).to(args.device).eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    report = dict(checkpoint=str(args.checkpoint), data=dataset, size=size, instances=len(xy),
                  augmentation=args.augmentation, reference=reference,
                  pair_divisions=args.pair_divisions, tri_divisions=args.tri_divisions,
                  mean_instance_hv={})
    for task in args.tasks:
        hv = evaluate_task(model, xy, demand, task, reference,
                           objective_scales=checkpoint.get('objective_scales', (1., 1., 1.)),
                           batch_size=args.batch_size, augmentation=args.augmentation,
                           pair_divisions=args.pair_divisions, tri_divisions=args.tri_divisions)
        report['mean_instance_hv'][task] = hv
        print(f'{task}: {hv:.4%}', flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
