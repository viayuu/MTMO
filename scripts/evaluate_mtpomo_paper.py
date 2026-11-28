"""Run the published Bi-CVRP100 inference/indicator protocol on one frozen policy."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from mtpomo_paper_baselines import baseline_totals


AUTHOR_SHA = '172423c0031c9aa1c5b9ac891fa838f32a959ef63b9dfeaa9892beed2d426caf'
AUTHOR = {
    'WE': ('https://proceedings.iclr.cc/paper_files/paper/2025/file/78efbc5386c5a7c241e7fcc482d3c3dc-Paper-Conference.pdf', .4072, .4082),
    'EMNH': ('https://proceedings.neurips.cc/paper_files/paper/2023/file/b1efde53be364a73914f58805a001731-Paper-Conference.pdf', .4072, .4079),
    'NHDE': ('https://proceedings.neurips.cc/paper_files/paper/2023/file/7b5ae891000049b91b3b62de596b1560-Paper-Conference.pdf', .3933, .3991),
    'POCCO': ('https://proceedings.neurips.cc/paper_files/paper/2025/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf', .4079, .4086),
}
REF = np.array([80., 4.])


def update_report(root):
    with (root / '.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run([sys.executable, Path(__file__).with_name('report_mtpomo_paper.py'), root], check=True)


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def verify_route_costs(xy, routes, costs, opened):
    # Replay on the original coordinates, independently of the environment's scoring code.
    counts = np.zeros((len(routes), len(xy)), dtype=np.int16)
    np.add.at(counts, (np.arange(len(routes))[:, None], routes), 1)
    if not (counts[:, 1:] == 1).all() or routes[:, 0].any() or routes[:, -1].any():
        raise ValueError('Saved route has invalid customer coverage or depot endpoints')
    ends = routes[:, 1:] == 0
    edges = np.linalg.norm(np.diff(xy[routes], axis=1), axis=-1)
    if opened:
        edges[ends] = 0.
    cum = edges.cumsum(1, dtype=np.float64)
    last_return = np.maximum.accumulate(np.where(ends, cum, 0.), axis=1)
    since_depot = cum - np.pad(last_return[:, :-1], ((0, 0), (1, 0)))
    recomputed = np.stack([cum[:, -1], since_depot.max(1)], axis=-1)
    np.testing.assert_allclose(recomputed, costs, rtol=1e-5, atol=5e-5)
    return np.abs(recomputed - costs).max()


def load_data(env, task, args):
    with torch.device('cpu'):
        if args.dataset == 'author':
            if file_sha(args.author_data) != AUTHOR_SHA:
                raise ValueError('The published Bi-CVRP100 input SHA-256 differs from the pinned author file')
            data = torch.load(args.author_data, map_location='cpu', weights_only=True)
            xy = data['node_data']
            return (xy[:args.instances, :1], xy[:args.instances, 1:], data['demand_data'][:args.instances].squeeze(-1)), args.author_data
        path = args.data_root / task / f'{task.lower()}100_uniform.pkl'
        return tuple(env.load_dataset(str(path), num_samples=args.instances)), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=AUTHOR)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path, help='paper-validation/epoch-XXXX/a1 or a8')
    parser.add_argument('--training-checkpoint', type=Path, required=True)
    parser.add_argument('--dataset', choices=['author', 'mvmoe'], required=True)
    parser.add_argument('--augmentation', type=int, choices=[1, 8], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--author-data', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--model-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--instances', type=int, default=200, help='use 200 for the paper protocol')
    args = parser.parse_args()
    if not 0 < args.instances <= 200 or args.batch_size < 1:
        parser.error('instances must be in [1,200] and batch-size must be positive')
    method = args.method
    sys.path.insert(0, str(args.model_root.resolve() / f'MTPOMO-{method}'))
    from author_inference import paper_solutions
    from inference import load_policy
    from objectives import objective_env
    from pareto_eval import nondominated, normalized_hv
    from utils import get_env, seed_everything

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_dir = output.parents[2]
    repo = args.data_root.resolve().parents[1]
    seed_everything(2023)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(0)
        torch.set_default_device(device)
    state = torch.load(args.training_checkpoint, map_location='cpu', weights_only=False)
    epoch = state['epoch']
    steps = max(int(s['step']) for s in state['optimizer_state_dict']['state'].values() if 'step' in s)
    del state
    checkpoint_sha = file_sha(args.training_checkpoint)
    policy_sha = checkpoint_sha if args.training_checkpoint.resolve() == args.checkpoint.resolve() else file_sha(args.checkpoint)
    policy = load_policy(args.checkpoint, device)
    pref_count = 40 if method == 'NHDE' else 101
    w = torch.linspace(0, 1, pref_count, device=device)
    prefs = torch.stack((1-w, w), dim=1)
    weights = prefs.cpu().numpy()
    classes = get_env('CVRP' if args.dataset == 'author' else 'ALL')
    seen = set(get_env('Train_ALL'))
    for cls in classes:
        env = objective_env(cls)(problem_size=100, pomo_size=100, device=device)
        task = env.problem
        key = f'{args.dataset}-{task}'
        target = output / (key + '.json')
        if target.is_file():
            prior = json.loads(target.read_text())
            if prior['checkpoint_sha256'] != checkpoint_sha or prior['instances'] != args.instances or prior['augmentation'] != args.augmentation or prior['policy_sha256'] != policy_sha:
                raise ValueError(f'Output already belongs to a different run: {target}')
            continue
        data, data_path = load_data(env, task, args)
        if tuple(data[1].shape[:2]) != (args.instances, 100):
            raise ValueError(f'Unexpected input shape for {task}: {data[1].shape}')
        digest = hashlib.sha256(b''.join(t.contiguous().cpu().numpy().tobytes() for t in data)).hexdigest()
        xy = torch.cat(data[:2], dim=1).cpu().numpy().astype(np.float64)
        selected, tours, fronts, front_routes, offsets = [], [], [], [], [0]
        elapsed, max_error, num_checked = 0., 0., 0
        # In POCCO-C Aug8, the released tester shares seven draws across each
        # 100-instance group. Hardware sub-batching must preserve those draws.
        grouped_scaling = method == 'POCCO' and args.augmentation == 8
        group_size = 100 if grouped_scaling else args.instances
        scale_tables = {}
        if grouped_scaling:
            gen = torch.Generator(device='cpu').manual_seed(2023)
            for group in range(0, args.instances, group_size):
                scales = torch.ones(pref_count, 8, device='cpu')
                scales[:, 1:].uniform_(1e-6, 1., generator=gen)
                scale_tables[group] = scales.to(device)
        slices = [(i, min(i + args.batch_size, group + group_size, args.instances), group)
                  for group in range(0, args.instances, group_size)
                  for i in range(group, min(group + group_size, args.instances), args.batch_size)]
        for start, stop, group in slices:
            batch = tuple(t[start:stop].to(device) for t in data)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            tic = monotonic()
            with torch.no_grad():
                options = {'scale_table': scale_tables[group]} if grouped_scaling else {}
                cost, paths = paper_solutions(policy, env, batch, prefs, args.augmentation, **options)
            # The copy synchronizes CUDA. Exclude the geometry audit, baselines and I/O from solver time.
            cost = cost.detach().cpu().numpy()
            paths = paths.detach().cpu().numpy().astype(np.int16)
            elapsed += monotonic() - tic
            for i, (c, path) in enumerate(zip(cost, paths)):
                valid = np.isfinite(c).all(axis=1)
                if method != 'NHDE' and not valid.all():
                    raise ValueError('Nonfinite objective for a preference')
                c, path = c[valid], path[valid]
                path = np.pad(path, ((0, 0), (0, 201 - path.shape[1])))
                max_error = max(max_error, verify_route_costs(xy[start+i], path, c, task.startswith('O')))
                num_checked += len(c)
                nd = nondominated(c)
                fronts.append(c[nd])
                front_routes.append(path[nd])
                offsets.append(offsets[-1] + len(nd))
                if method == 'NHDE':
                    ids = (c @ weights.T).argmin(axis=0)
                    c, path = c[ids], path[ids]
                selected.append(c)
                tours.append(path)
        selected = np.stack(selected)
        mean_front = selected.mean(axis=0, dtype=np.float64)
        np.savez_compressed(output / (key + '.npz'), preferences=weights, mean_front=mean_front,
                            objectives=selected, routes=np.stack(tours), archive_offsets=np.asarray(offsets),
                            archive_objectives=np.concatenate(fronts), archive_routes=np.concatenate(front_routes))
        baseline, solver = baseline_totals(repo, args.dataset, task, data, args.augmentation, device,
                                          args.batch_size, run_dir.parent / 'shared-paper-baselines', digest)
        if solver is not None:
            baseline['solver_gap_pct'] = float(np.mean((selected[:, 0, 0] / solver - 1) * 100))
        row = dict(method=method, epoch=epoch, optimizer_steps=steps, dataset=args.dataset, task=task,
                   seen=cls in seen, augmentation=args.augmentation, instances=args.instances, preferences=pref_count,
                   pomo=env.pomo_size, reference=REF.tolist(), mean_front=mean_front.tolist(),
                   mean_instance_hv=float(np.mean([normalized_hv(front, REF) for front in fronts])),
                   mean_front_hv=normalized_hv(mean_front, REF), mean_nds=float(np.mean(np.diff(offsets))),
                   mean_points_outside_reference=int((mean_front >= REF).any(axis=1).sum()),
                   elapsed_seconds=elapsed, device=str(device), batch_size=args.batch_size, seed=2023,
                   data_sha256=digest, dataset_file_sha256=file_sha(data_path), data_path=str(data_path.resolve()),
                   checkpoint_sha256=checkpoint_sha, policy_sha256=policy_sha, validation_checkpoint=str(args.training_checkpoint.resolve()),
                   policy_checkpoint=str(args.checkpoint.resolve()), audited_routes=num_checked, max_route_cost_error=float(max_error),
                   scalarization='weighted sum', author_protocol='published-bicvrp100-v1',
                   comparison_method='native_archive' if method == 'NHDE' else 'per_preference_weighted_sum',
                   author_source=AUTHOR[method][0], baseline=baseline,
                   published_hv=AUTHOR[method][1 if args.augmentation == 1 else 2] if args.dataset == 'author' and args.instances == 200 else None)
        tmp = target.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(row, indent=2, ensure_ascii=False) + '\n')
        tmp.replace(target)
        print(f"{key} aug{args.augmentation}: instance HV={row['mean_instance_hv']:.4%}, NDS={row['mean_nds']:.2f}", flush=True)
        update_report(output.parents[1])
    # Rebuild even when all per-task results already exist (e.g. a previous report-only failure).
    update_report(output.parents[1])


if __name__ == '__main__':
    main()
