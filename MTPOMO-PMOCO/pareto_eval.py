"""Evaluate MT-POMO and (on ordinary CVRP) the released PMOCO model on shared instances."""

import json
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from multiobjective import objective_env, rollout, tchebycheff
from utils import get_env, get_model, load_dataset


CVRP_REFERENCES = {20: (15, 3), 50: (40, 3), 100: (60, 3)}


def load_test_data(env, args, output):
    n, count = env.problem_size, args.test_episodes
    if args.test_set_path:
        path = Path(args.test_set_path)
    elif env.problem == 'CVRP' and n in CVRP_REFERENCES:
        path = output / 'instances' / f'cvrp{n}_seed{args.seed}_n{count}.pt'
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            # CVRPEnv's three random draws and capacity divisors match MOCVRProblemDef.
            with torch.random.fork_rng(devices=[]), torch.device('cpu'):
                torch.default_generator.manual_seed(args.seed)
                data = env.get_random_problems(count, n)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                torch.save(data, tmp)
            Path(tmp.name).replace(path)
    else:
        path = Path(__file__).parent / 'data' / env.problem / f'{env.problem.lower()}{n}_uniform.pkl'
    if path.suffix == '.pt':
        data = [t[:count] for t in torch.load(path, map_location='cpu', weights_only=True)]
    else:
        with torch.device('cpu'):
            data = env.load_dataset(str(path), num_samples=count)
    if data[1].shape[:2] != (count, n):
        raise ValueError(f'{path} must supply {count} instances with {n} customers')
    return data, path


def official_pmoco(root, size, device):
    directory = Path(root) / 'MOCVRP'
    sys.path.insert(0, str(directory.resolve()))
    from MOCVRProblemDef import augment_xy_data_by_8_fold
    from POMO.MOCVRPEnv import CVRPEnv
    from POMO.MOCVRPModel import CVRPModel

    class FixedCVRPEnv(CVRPEnv):
        # The author's tester supplies these tensors directly to the original environment.
        def load_problems(self, batch_size, problems, aug_factor=1):
            depot, nodes, demand = problems
            if aug_factor == 8:
                depot = augment_xy_data_by_8_fold(depot)
                nodes = augment_xy_data_by_8_fold(nodes)
                demand = demand.repeat(8, 1)
            self.batch_size = depot.size(0)
            self.depot_node_xy = torch.cat((depot, nodes), dim=1)
            self.depot_node_demand = torch.cat((demand.new_zeros(self.batch_size, 1), demand), dim=1)
            self.reset_state.depot_xy, self.reset_state.node_xy, self.reset_state.node_demand = depot, nodes, demand
            self.BATCH_IDX = torch.arange(self.batch_size, device=device)[:, None].expand(-1, self.pomo_size)
            self.POMO_IDX = torch.arange(self.pomo_size, device=device)[None, :].expand(self.batch_size, -1)
            self.step_state.BATCH_IDX, self.step_state.POMO_IDX = self.BATCH_IDX, self.POMO_IDX

    model = CVRPModel(embedding_dim=128, sqrt_embedding_dim=128**0.5, encoder_layer_num=6, head_num=8,
                      qkv_dim=16, logit_clipping=10, ff_hidden_dim=512, eval_type='argmax').to(device)
    path = directory / 'POMO/result' / f'saved_cvrp{size}_model' / 'checkpoint_mocvrp-200.pt'
    with torch.serialization.safe_globals([set]):  # The released checkpoint includes a scheduler set.
        weights = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['model_state_dict'])
    return model.eval(), FixedCVRPEnv, path


@torch.no_grad()
def evaluate(model, env, data, preferences, augmentation, batch_size, device, destination):
    count, n = data[1].shape[:2]
    costs = np.empty((count, len(preferences), 2), dtype=np.float32)
    routes = np.zeros((count, len(preferences), 2 * n + 1), dtype=np.uint16)
    lengths = np.empty(costs.shape[:2], dtype=np.int32)
    transforms = np.empty(costs.shape[:2], dtype=np.uint8)
    starts = np.empty(costs.shape[:2], dtype=np.int32)
    solve_seconds = 0.
    for offset in range(0, count, batch_size):
        rows = slice(offset, min(offset + batch_size, count))
        batch = tuple(t[rows].to(device) for t in data)
        b = batch[0].size(0)
        indices = torch.arange(b, device=device)
        for i, pref in enumerate(preferences):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            reward, _ = rollout(model, env, batch, pref, augmentation)
            p = env.pomo_size
            candidates = -reward.reshape(augmentation, b, p, 2).transpose(0, 1).reshape(b, -1, 2)
            # First minimum in augmentation-major, POMO-minor order, as in the author tester.
            best = tchebycheff(candidates, pref).argmin(1)
            aug_idx, pomo_idx = best // p, best % p
            chosen = candidates[indices, best]
            route = env.selected_node_list[aug_idx * b + indices, pomo_idx]
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            solve_seconds += time.perf_counter() - start
            costs[rows, i] = chosen.cpu().numpy()
            routes[rows, i, :route.size(1)] = route.cpu().numpy()
            lengths[rows, i] = route.size(1)
            transforms[rows, i] = aug_idx.cpu().numpy()
            starts[rows, i] = pomo_idx.cpu().numpy()
    np.savez_compressed(destination, preferences=preferences.cpu().numpy(), objectives=costs, routes=routes,
                        route_lengths=lengths, augmentation_index=transforms, pomo_index=starts)
    return costs.mean(axis=0, dtype=np.float64), costs[:, 0, 0], solve_seconds


def normalized_hv(points, reference):
    """Two-dimensional union area for minimization, divided by the reference rectangle."""
    width, height = reference
    area = 0.
    for x, y in sorted(map(tuple, points)):
        if x < width and y < height:
            area += (width - x) * (height - y)
            height = y
    return float(area / np.prod(reference))


def run(args, checkpoint):
    device = args.device
    model = get_model('MTL')(**dict(checkpoint['model_params'], device=device, eval_type='argmax')).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    output = Path(args.output) if args.output else Path(args.checkpoint).resolve().parent / 'evaluation'
    weights = [i / (args.preferences - 1) for i in range(args.preferences)]
    prefs = torch.tensor([(1-w, w) for w in weights], dtype=torch.float, device=device)
    prefs = prefs / prefs.sum(dim=1, keepdim=True)
    for n in args.problem_sizes or [args.problem_size]:
        if args.pomo_size is not None and not 1 <= args.pomo_size <= n:
            raise ValueError(f'pomo_size must be between 1 and {n}')
        for env_class in get_env(args.problem):
            env_params = dict(problem_size=n, pomo_size=args.pomo_size or n, device=device)
            env = objective_env(env_class)(**env_params)
            if n == 20 and args.problem == 'ALL' and env.problem != 'CVRP':
                continue  # The released multi-task files cover 50, 100 and 200 customers.
            data, path = load_test_data(env, args, output)
            directory = output / f"epoch-{checkpoint['epoch']}" / env.problem / f"{path.stem}_m{len(data[0])}_pomo{env_params['pomo_size']}"
            directory.mkdir(parents=True, exist_ok=True)
            solver_costs = None
            if args.test_set_opt_sol_path:
                solver_costs = np.asarray([row[0] for row in load_dataset(args.test_set_opt_sol_path)[:len(data[0])]])
                if len(solver_costs) != len(data[0]):
                    raise ValueError('The solver file has fewer instances than the test set.')
            cases = [('mtmo2', model, env, Path(args.checkpoint))]
            if args.compare_pmoco and env.problem == 'CVRP' and n in CVRP_REFERENCES:
                author, author_env, author_path = official_pmoco(args.pmoco_root, n, device)
                cases.append(('pmoco', author, author_env(**env_params), author_path))
            records = []
            for method, policy, task, model_path in cases:
                for aug in args.augmentations:
                    batch_size = args.aug_batch_size if aug == 8 else args.test_batch_size
                    file = directory / f'{method}_p{len(prefs)}_a{aug}.npz'
                    front, total_endpoint, seconds = evaluate(policy, task, data, prefs, aug, batch_size, device, file)
                    records.append(dict(method=method, problem=env.problem, size=n, checkpoint=str(model_path.resolve()),
                                        dataset=str(path.resolve()), instances=len(data[0]), augmentation=aug,
                                        training_size=checkpoint['env_params']['problem_size'] if method == 'mtmo2' else n,
                                        preferences=len(prefs), objective='pmoco_public', mean_front=front.tolist(),
                                        endpoint_total=float(front[0, 0]), endpoint_pmoco_longest=float(front[-1, 1]),
                                        solve_seconds=seconds, result=file.name))
                    if solver_costs is not None:
                        records[-1]['solver_reference'] = str(Path(args.test_set_opt_sol_path).resolve())
                        records[-1]['total_distance_solver_gap_pct'] = float(100 * (total_endpoint / solver_costs - 1).mean())
            reference = CVRP_REFERENCES.get(n) if env.problem == 'CVRP' else None
            if reference is None:
                points = np.concatenate([r['mean_front'] for r in records])
                reference = (np.floor(points.max(axis=0)) + 1).tolist()
            for row in records:
                row['reference'] = list(reference)
                row['normalized_hv'] = normalized_hv(row['mean_front'], reference)
                print(f"{row['method']} {env.problem}{n} aug={row['augmentation']} HV={row['normalized_hv']:.6f}", flush=True)
            baseline = next((r['normalized_hv'] for r in records if r['method'] == 'pmoco' and r['augmentation'] == 8), None)
            if baseline:
                for row in records:
                    row['gap_to_pmoco_aug8_pct'] = 100 * (1 - row['normalized_hv'] / baseline)
            tag = '-'.join(map(str, args.augmentations))
            (directory / f'summary_p{len(prefs)}_a{tag}.json').write_text(json.dumps(records, indent=2) + '\n')
