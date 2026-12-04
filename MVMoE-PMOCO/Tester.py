import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from benchmark import (SOURCE_ROOT, PMOCOEnv, checkpoint_path, endpoint_only, evaluation_cases,
                       load_policy, shared_cvrp)
from objectives import MultiObjectiveEnv, route_objectives, tchebycheff
from utils import get_env, get_opt_sol_path, load_dataset, seed_everything


def nondominated_mask(points):
    points = np.asarray(points, dtype=np.float64)
    dominated = (points[None] <= points[:, None]).all(2) & (points[None] < points[:, None]).any(2)
    return ~dominated.any(1)


def hypervolume(points, reference):
    points = np.asarray(points, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    points = points[np.isfinite(points).all(1) & (points < reference).all(1)]
    if not len(points):
        return 0.0
    points = points[nondominated_mask(points)]
    height, volume = reference[1], 0.0
    for x, y in points[np.argsort(points[:, 0], kind='stable')]:
        if y < height:
            volume += (reference[0] - x) * (height - y)
            height = y
    return float(volume)


def best_candidates(objectives, pref):
    # Argmin returns the first tie in augmentation-major, then POMO order.
    return tchebycheff(objectives, pref).argmin(dim=1)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


class Tester:
    def __init__(self, args):
        self.args, self.device = args, args.device
        self.output = Path(args.output)
        self.method = args.method
        code = Path(__file__).resolve().parent
        sources = list(code.glob('*.py')) + list((code / 'envs').glob('*.py')) + list((code / 'models').glob('*.py'))
        if self.method == 'pmoco':
            author = SOURCE_ROOT / 'PMOCO/MOCVRP'
            sources += [author / 'MOCVRProblemDef.py', author / 'POMO/MOCVRPEnv.py', author / 'POMO/MOCVRPModel.py']
        elif self.method == 'mvmoe':
            sources += list((SOURCE_ROOT / 'Routing-MVMoE/models').glob('*.py'))
        self.source_hashes = {str(p.relative_to(SOURCE_ROOT)): file_sha256(p) for p in sources}
        self.loaded_path = None
        step = torch.linspace(0, 1, args.preferences, device=self.device)
        self.preferences = torch.stack((1 - step, step), dim=1)

    def run(self):
        cases = list(evaluation_cases(self.method, self.args.problem, self.args.problem_sizes, self.args.dataset))
        if not cases:
            raise ValueError('No published test set for this method, task, dataset and size')
        rows = []
        # The same task/size runs on the same GPU for every method and augmentation.
        all_cases = evaluation_cases('mtmo', self.args.problem, self.args.problem_sizes, self.args.dataset)
        shard = {case: idx % self.args.num_shards for idx, case in enumerate(all_cases)}
        for case in cases:
            if shard[case] == self.args.shard_index:
                rows.append(self._test_case(*case))
        return rows

    @torch.no_grad()
    def _test_case(self, dataset, name, n):
        args = self.args
        env_class = get_env(name)[0]
        count = args.test_episodes
        if dataset == 'pmoco':
            data_path, data = shared_cvrp(self.output / 'instances', n, count, args.seed)
        else:
            data_path = Path(args.data_root) / name / f'{name.lower()}{n}_uniform.pkl'
            reader = env_class(problem_size=n, pomo_size=n, device=self.device)
            data = reader.load_dataset(str(data_path), num_samples=count)
        if data[0].size(0) != count:
            raise ValueError(f'Expected {count} instances in {data_path}')
        data = tuple(t.to(self.device) for t in data)
        assets_root = Path(args.assets_root).resolve()
        path = checkpoint_path(self.method, n, assets_root, args.checkpoint)
        if path != self.loaded_path:
            self.model, self.epoch, self.training_size = load_policy(self.method, path, self.device)
            if self.training_size is None and self.method != 'mtmo':
                if path == checkpoint_path(self.method, n, assets_root):
                    self.training_size = n if self.method == 'pmoco' else 100
            self.loaded_path, self.checkpoint_hash = path, file_sha256(path)
        prefs = self.preferences[:1] if endpoint_only(self.method, dataset, name, n) else self.preferences
        k, max_steps = len(prefs), 2 * n + 2
        dest = self.output / self.method / dataset / f'aug{args.aug_factor}'
        dest.mkdir(parents=True, exist_ok=True)
        result = dest / f'{name}_n{n}.npz'
        metadata = result.with_suffix('.json')
        signature = dict(method=self.method, dataset=dataset, problem=name, problem_size=n, instances=count,
                         preferences=k, augmentation=args.aug_factor, seed=args.seed, audit_routes=args.audit_routes,
                         checkpoint_sha256=self.checkpoint_hash, data_sha256=file_sha256(data_path),
                         evaluation_sources=self.source_hashes)
        if metadata.exists() and result.exists() and not args.overwrite:
            saved = json.loads(metadata.read_text())
            if any(saved.get(key) != value for key, value in signature.items()) or saved['result_sha256'] != file_sha256(result):
                raise ValueError(f'Different evaluation at {result}. Use another output or --overwrite.')
            return saved

        seed_everything(args.seed + n)
        objectives = np.empty((count, k, 2), dtype=np.float32)
        routes = np.zeros((count, k, max_steps), dtype=np.uint16)
        lengths = np.empty((count, k), dtype=np.int32)
        elapsed = 0.
        for offset in range(0, count, args.test_batch_size):
            batch = tuple(x[offset:offset + args.test_batch_size] for x in data)
            batch_count = len(batch[0])
            xy = torch.cat(batch[:2], dim=1)
            for i, pref in enumerate(prefs):
                if self.device.type == 'cuda':
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                if self.method == 'pmoco':
                    env = PMOCOEnv(problem_size=n, pomo_size=n)
                else:
                    env = MultiObjectiveEnv(env_class(problem_size=n, pomo_size=n, device=self.device))
                env.load_problems(batch_count, problems=batch, aug_factor=args.aug_factor)
                reset, _, _ = env.reset()
                if self.method != 'mvmoe':
                    self.model.decoder.assign(pref)
                self.model.pre_forward(reset)
                state, reward, done = env.pre_step()
                while not done:
                    selected, _ = self.model(state)
                    state, reward, done = env.step(selected)
                steps = env.selected_node_list.size(-1)
                group = env.pomo_size
                # Each (augmentation, POMO start) has one route and one pair of true costs.
                costs = (-reward).reshape(args.aug_factor, batch_count, group, 2).transpose(0, 1).reshape(batch_count, -1, 2)
                seq = env.selected_node_list.reshape(args.aug_factor, batch_count, group, steps)
                seq = seq.transpose(0, 1).reshape(batch_count, -1, steps)
                best = best_candidates(costs, pref)
                rows = torch.arange(batch_count, device=self.device)
                route, chosen = seq[rows, best], costs[rows, best]
                if self.device.type == 'cuda':
                    torch.cuda.synchronize(self.device)
                elapsed += time.perf_counter() - start
                canonical = route_objectives(xy, route[:, None], name.startswith('O'))[:, 0]
                torch.testing.assert_close(chosen, canonical, atol=5e-4, rtol=2e-5)
                objectives[offset:offset + batch_count, i] = canonical.cpu().numpy()
                routes[offset:offset + batch_count, i, :steps] = route.cpu().numpy()
                lengths[offset:offset + batch_count, i] = steps
            print(f'{self.method} {dataset} {name}{n} aug{args.aug_factor}: {offset + batch_count}/{count}', flush=True)
        if args.audit_routes:
            self._audit(env_class, n, data, routes, objectives)
        temp = result.with_suffix('.tmp.npz')
        np.savez_compressed(temp, objectives=objectives, preferences=prefs.cpu().numpy(), routes=routes,
                            route_lengths=lengths,
                            nondominated=np.stack([nondominated_mask(points) for points in objectives]))
        temp.replace(result)
        row = dict(signature, data_path=str(data_path.resolve()), checkpoint=str(path), checkpoint_epoch=self.epoch,
                   training_size=self.training_size,
                   device=torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else 'cpu',
                   elapsed_seconds=elapsed, result_sha256=file_sha256(result))
        if dataset == 'mvmoe' and n in (50, 100):
            reference = Path(get_opt_sol_path(str(data_path.parent), name, n))
            if reference.is_file():
                paired = np.array([item[0] for item in load_dataset(str(reference), disable_print=True)[:count]])
                if len(paired) != count:
                    raise ValueError(f'Expected {count} paired solver distances in {reference}')
                row['solver_reference'] = reference.name
                row['solver_distance_gap_pct'] = float(((objectives[:, 0, 0] / paired - 1) * 100).mean())
        atomic_json(metadata, row)
        return row

    @torch.no_grad()
    def _audit(self, env_class, n, data, routes, expected):
        flat_routes, flat_expected = routes.reshape(-1, routes.shape[-1]), expected.reshape(-1, 2)
        for offset in range(0, len(flat_routes), self.args.audit_batch_size):
            count = min(self.args.audit_batch_size, len(flat_routes) - offset)
            indices = torch.arange(offset, offset + count, device=self.device) // routes.shape[1]
            batch = tuple(x[indices] for x in data)
            env = MultiObjectiveEnv(env_class(problem_size=n, pomo_size=1, device=self.device))
            env.load_problems(count, problems=batch, aug_factor=1)
            env.reset()
            state, reward, done = env.pre_step()
            route = torch.as_tensor(flat_routes[offset:offset + count].astype(np.int64), device=self.device)
            counts = torch.zeros(count, n + 1, device=self.device, dtype=torch.long)
            counts.scatter_add_(1, route, torch.ones_like(route))
            if not (counts[:, 1:] == 1).all():
                raise RuntimeError(f'Customer visit audit failed: {env.problem}')
            for step in range(route.size(1)):
                selected = route[:, step:step+1]
                if not torch.isfinite(state.ninf_mask.gather(2, selected[..., None])).all():
                    raise RuntimeError(f'Route replay mask violation: {env.problem} step={step}')
                state, reward, done = env.step(selected)
                if done:
                    break
            if not done:
                raise RuntimeError(f'Route replay did not finish: {env.problem}')
            target = torch.as_tensor(flat_expected[offset:offset + count], device=self.device)
            torch.testing.assert_close((-reward)[:, 0], target, atol=5e-4, rtol=2e-5)
