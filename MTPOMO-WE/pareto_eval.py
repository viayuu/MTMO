"""Common two-objective evaluation for one independent MTPOMO solver."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch

from objectives import objective_env
from utils import get_env, seed_everything


def nondominated(costs):
    """Indices of distinct non-dominated points for two minimization objectives."""
    order = np.lexsort((costs[:, 1], costs[:, 0]))
    heights = costs[order, 1]
    return order[heights < np.minimum.accumulate(np.r_[np.inf, heights])[:-1]]


def normalized_hv(costs, reference):
    front = costs[nondominated(costs)]
    front = front[(front < reference).all(axis=1)]
    heights = np.r_[reference[1], front[:, 1]]
    return float(((reference[0] - front[:, 0]) * -np.diff(heights)).sum() / reference.prod())


def merge_candidates(archive, costs, routes, max_length):
    valid = np.isfinite(costs).all(axis=1)
    costs, routes = costs[valid], routes[valid]
    if not len(costs):
        return archive
    keep = nondominated(costs)
    costs = costs[keep]
    routes = np.pad(routes[keep], ((0, 0), (0, max_length - routes.shape[1])))
    if archive is not None:
        costs = np.concatenate((archive[0], costs))
        routes = np.concatenate((archive[1], routes))
        keep = nondominated(costs)
        costs, routes = costs[keep], routes[keep]
    return costs, routes


@torch.no_grad()
def evaluate_task(policy, env, data, prefs, augmentation, batch_size, reference, destination):
    from inference import candidate_batches

    weights = prefs.cpu().numpy()
    archive_costs, archive_routes, offsets = [], [], [0]
    best_ids, hv_per_instance = [], []
    count, n = data[1].shape[:2]
    for start in range(0, count, batch_size):
        batch = tuple(x[start:start + batch_size].to(env.device) for x in data)
        archives = [None] * len(batch[0])
        for costs, routes in candidate_batches(policy, env, batch, prefs, augmentation):
            costs = costs.detach().cpu().numpy()
            routes = routes.detach().cpu().numpy().astype(np.int32, copy=False)
            for i in range(len(archives)):
                archives[i] = merge_candidates(archives[i], costs[i], routes[i], 2 * n + 1)

        for archive in archives:
            if archive is None:
                raise ValueError('Policy produced no finite candidates for an instance')
            costs, routes = archive
            best_ids.append((costs @ weights.T).argmin(axis=0) + offsets[-1])
            archive_costs.append(costs)
            archive_routes.append(routes)
            offsets.append(offsets[-1] + len(costs))
            hv_per_instance.append(normalized_hv(costs, reference))

    costs, routes = np.concatenate(archive_costs), np.concatenate(archive_routes)
    selected = np.stack(best_ids)
    selected_costs = costs[selected]
    # A final depot ends each route; additional zeros synchronized other POMO starts.
    lengths = routes.shape[1] - (routes[:, ::-1] != 0).argmax(axis=1) + 1
    lengths = np.minimum(lengths, routes.shape[1])
    np.savez_compressed(destination, preferences=weights, objectives=selected_costs,
                        selected_archive_indices=selected, archive_offsets=offsets,
                        archive_objectives=costs, archive_routes=routes, archive_route_lengths=lengths)
    front = selected_costs.mean(axis=0, dtype=np.float64)
    return dict(mean_front=front.tolist(), mean_front_hv=normalized_hv(front, reference),
                mean_instance_hv=float(np.mean(hv_per_instance)), mean_archive_size=len(costs) / count,
                mean_points_outside_reference=int((front >= reference).any(axis=1).sum()))


def reference_for(task, n, args, overrides):
    if args.reference:
        value = args.reference
    elif task in overrides:
        value = overrides[task]
    elif task == 'CVRP' and n in (20, 50, 100):
        value = {20: (15, 3), 50: (40, 3), 100: (60, 3)}[n]
    else:
        # A fixed bound for unit-square Euclidean data with up to N nonempty vehicle routes.
        value = [np.ceil(2 * n * np.sqrt(2)) + 1, np.ceil((n + 1) * np.sqrt(2)) + 1]
    reference = np.asarray(value, dtype=float)
    if reference.shape != (2,) or not (np.isfinite(reference) & (reference > 0)).all():
        raise ValueError(f'Expected two positive, finite HV reference coordinates for {task}')
    return reference


def main():
    from inference import METHOD, load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--problem', default='ALL')
    parser.add_argument('--problem_size', type=int, default=100)
    parser.add_argument('--pomo_size', type=int)
    parser.add_argument('--preferences', type=int, default=101)
    parser.add_argument('--test_episodes', type=int, default=200)
    parser.add_argument('--test_batch_size', type=int, default=16)
    parser.add_argument('--aug_factor', type=int, choices=[1, 8], default=8)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', type=int, default=0)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--test_set_path', type=Path)
    source.add_argument('--generate', action='store_true', help='use reproducible synthetic instances')
    parser.add_argument('--data_root', type=Path, help='directory containing the published per-task datasets')
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument('--reference', type=float, nargs=2)
    refs.add_argument('--references', type=Path, help='JSON mapping task names to HV references for this size')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    n = args.problem_size
    if min(args.test_batch_size, args.test_episodes) < 1 or args.preferences < 2:
        parser.error('positive test counts and at least two preferences required')
    if args.pomo_size is not None and not 1 <= args.pomo_size <= n:
        parser.error('pomo_size must be between 1 and problem_size')
    tasks = get_env(args.problem)
    if args.test_set_path and len(tasks) != 1:
        parser.error('a single input dataset requires a single --problem')
    device = torch.device('cuda', args.gpu_id) if not args.no_cuda and torch.cuda.is_available() else torch.device('cpu')
    seed_everything(args.seed)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.set_default_device(device)
    policy = load_policy(args.checkpoint, device)
    weights = torch.linspace(0, 1, args.preferences, device=device)
    prefs = torch.stack((1 - weights, weights), dim=1)
    if args.output:
        output = args.output
        output.mkdir(parents=True, exist_ok=True)
    else:
        parent = args.checkpoint.parent / 'evaluation'
        parent.mkdir(parents=True, exist_ok=True)
        prefix = f'{args.checkpoint.stem}-{args.problem}{n}-p{args.preferences}-a{args.aug_factor}-'
        output = Path(mkdtemp(prefix=prefix, dir=parent))
    print(f'Evaluation output: {output.resolve()}')
    overrides = json.loads(args.references.read_text()) if args.references else {}
    summaries = []
    seen = set(get_env('Train_ALL'))
    for cls in tasks:
        env = objective_env(cls)(problem_size=n, pomo_size=args.pomo_size or n, device=device)
        relative = Path(env.problem) / f'{env.problem.lower()}{n}_uniform.pkl'
        folder = Path(__file__).resolve().parent
        path = args.test_set_path or (args.data_root or folder / 'data') / relative
        if not args.test_set_path and not args.data_root and not path.exists():
            path = folder.parent / 'Routing-MVMoE' / 'data' / relative
        # Generate or load the whole fixed test set independently of the method and batching.
        with torch.device('cpu'), torch.random.fork_rng(devices=[]):
            if args.generate:
                torch.default_generator.manual_seed(args.seed)
                data = env.get_random_problems(args.test_episodes, n)
            else:
                data = env.load_dataset(str(path), num_samples=args.test_episodes)
        if tuple(data[1].shape[:2]) != (args.test_episodes, n):
            raise ValueError(f'{env.problem}: expected {args.test_episodes} instances of size {n}')
        digest = hashlib.sha256()
        for field in data:
            digest.update(field.detach().cpu().contiguous().numpy().tobytes())
        reference = reference_for(env.problem, n, args, overrides)
        filename = f'{env.problem}{n}.npz'
        summary = evaluate_task(policy, env, data, prefs, args.aug_factor, args.test_batch_size,
                                reference, output / filename)
        summary.update(task=env.problem, seen=cls in seen, n=n, instances=args.test_episodes,
                       reference=reference.tolist(), candidates=filename, seed=args.seed,
                       dataset='generated' if args.generate else str(path.resolve()), data_sha256=digest.hexdigest(),
                       preferences=args.preferences, augmentation=args.aug_factor, pomo=env.pomo_size)
        summaries.append(summary)
        print(f"{env.problem}{n}: mean-front HV={summary['mean_front_hv']:.6f}", flush=True)
    groups = {label: float(np.mean(values)) for flag, label in ((True, 'seen'), (False, 'unseen'))
              if (values := [s['mean_front_hv'] for s in summaries if s['seen'] == flag])}
    result = dict(method=METHOD, checkpoint=str(args.checkpoint.resolve()), objective='total_and_longest_route',
                  selection='weighted_sum_over_pooled_nondominated_routes',
                  group_mean_front_hv=groups, tasks=summaries)
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
