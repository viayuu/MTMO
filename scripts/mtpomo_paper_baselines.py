"""Same-instance total-distance baselines from the published Routing-MVMoE release."""
import argparse
import fcntl
import hashlib
import pickle
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


@lru_cache(maxsize=16)
def _file_digest(path, mtime_ns, size):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def _digest(path):
    stat = path.stat()
    return _file_digest(path, stat.st_mtime_ns, stat.st_size)


def _weights(upstream, n):
    return [upstream / 'pretrained' / f'{name}_n{n}' / 'epoch-5000.pt'
            for name in ('pomo_mtl', 'mvmoe_4e')]


def baseline_totals(repo, dataset, task, data, aug, device, batch_size, cache_dir, digest):
    """Return mean distances and the traditional solver's aligned costs, when published."""
    upstream = Path(repo).resolve() / 'Routing-MVMoE'
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    count, n = data[1].shape[:2]
    paths = _weights(upstream, n)
    h = hashlib.sha256()
    model_digests = [_digest(p) for p in paths]
    h.update(str((dataset, task, n, count, aug, digest, model_digests, _digest(Path(__file__)))).encode())
    if dataset == 'mvmoe':
        # A restored or replaced published reference file invalidates cached solver costs.
        for file in sorted((upstream / 'data' / task).glob(f'*{task.lower()}{n}_uniform.pkl')):
            h.update(file.name.encode())
            h.update(str((file.stat().st_size, file.stat().st_mtime_ns)).encode())
    for tensor in data:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    cache = cache_dir / f'{task}-{n}-aug{aug}-{h.hexdigest()}.npz'
    if not cache.exists():
        # A fresh interpreter prevents donor models/utils from resolving to a method fork.
        with cache.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not cache.exists():
                with TemporaryDirectory(dir=cache_dir) as tmp:
                    work = Path(tmp)
                    inputs, result = work / 'data.pt', work / 'result.npz'
                    torch.save(tuple(t.detach().cpu() for t in data), inputs)
                    subprocess.run([sys.executable, str(Path(__file__).resolve()), str(upstream),
                                    str(dataset), task, str(aug), str(device), str(batch_size),
                                    str(inputs), str(result)], check=True)
                    result.replace(cache)
    with np.load(cache, allow_pickle=False) as saved:
        solver = saved['solver']
        totals = dict(pomo_mtl_total_distance=float(saved['mtl'].mean(dtype=np.float64)),
                      mvmoe_4e_total_distance=float(saved['moe'].mean(dtype=np.float64)),
                      solver_reference=str(saved['solver_file']) or None,
                      solver_total_distance=float(solver.mean()) if solver.size else None,
                      baseline_device=str(saved['device']), baseline_batch_size=int(saved['batch_size']),
                      baseline_cache=str(cache))
    return totals, solver if solver.size else None


def _paired_solver(upstream, task, data, env_cls):
    from utils import get_opt_sol_path

    n = data[1].shape[1]
    folder = upstream / 'data' / task
    solution = Path(get_opt_sol_path(folder, task, n))
    if not solution.is_file():
        return '', []
    reader = env_cls(problem_size=n, pomo_size=n, device=torch.device('cpu'))
    published = reader.load_dataset(str(folder / f'{task.lower()}{n}_uniform.pkl'), num_samples=sys.maxsize)
    # Include demands and, where present, service times/time windows in the join.
    def instance_keys(fields):
        arrays = [t.detach().cpu().contiguous().numpy() for t in fields]
        return [tuple(x[i].tobytes() for x in arrays) for i in range(len(arrays[0]))]

    published_rows = {key: i for i, key in enumerate(instance_keys(published))}
    with solution.open('rb') as stream:
        solver = pickle.load(stream)
    indices = [published_rows.get(key) for key in instance_keys(data)]
    if any(i is None or i >= len(solver) for i in indices):
        return '', []
    return solution.name, [float(solver[i][0]) for i in indices]


@torch.no_grad()
def _worker(args):
    sys.path.insert(0, str(args.upstream))
    from utils import get_env, get_model, seed_everything

    data = torch.load(args.inputs, map_location='cpu', weights_only=True)
    count, n = data[1].shape[:2]
    env_cls = get_env(args.task)[0]
    solver_file, solver = _paired_solver(args.upstream, args.task, data, env_cls) if args.dataset == 'mvmoe' else ('', [])
    device = torch.device(args.device)
    seed_everything(2024)
    if device.type == 'cuda':
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        torch.set_default_device(device)
    params = dict(embedding_dim=128, sqrt_embedding_dim=128**0.5, encoder_layer_num=6,
                  decoder_layer_num=1, qkv_dim=16, head_num=8, logit_clipping=10,
                  ff_hidden_dim=512, num_experts=4, eval_type='argmax', norm='instance',
                  norm_loc='norm_last', topk=2, routing_level='node', routing_method='input_choice',
                  expert_loc=[f'Enc{i}' for i in range(6)] + ['Dec'], device=device)
    results = {}
    for model_type, path in zip(('MTL', 'MOE'), _weights(args.upstream, n)):
        state = torch.load(path, map_location='cpu', weights_only=False)
        model = get_model(model_type)(**params, problem=state['problem']).to(device).eval()
        model.load_state_dict(state['model_state_dict'])
        env = env_cls(problem_size=n, pomo_size=n, device=device)
        distances = []
        for start in range(0, count, args.batch_size):
            batch = tuple(x[start:start + args.batch_size].to(device) for x in data)
            size = len(batch[0])
            env.load_problems(size, problems=batch, aug_factor=args.aug)
            reset, _, _ = env.reset()
            model.pre_forward(reset)
            state, reward, done = env.pre_step()
            while not done:
                selected, _ = model(state)
                state, reward, done = env.step(selected)
            distances.append(-reward.reshape(args.aug, size, env.pomo_size).amax(dim=(0, 2)).cpu())
        results[model_type.lower()] = torch.cat(distances).numpy()
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    np.savez(args.result, **results, solver=np.asarray(solver, dtype=np.float64), solver_file=solver_file,
             device=hardware, batch_size=args.batch_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('upstream', type=Path)
    parser.add_argument('dataset')
    parser.add_argument('task')
    parser.add_argument('aug', type=int, choices=(1, 8))
    parser.add_argument('device')
    parser.add_argument('batch_size', type=int)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('result', type=Path)
    _worker(parser.parse_args())
