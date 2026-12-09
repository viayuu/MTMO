"""Evaluate Bi-CVRP50 on the author's test set or the shared development set."""
import argparse
import hashlib
import io
import json
import os
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from variants import POMO, make_env, make_model
import MOCVRPTester
from MOCVRProblemDef import get_random_problems
from utils.cal_pareto_demo import Pareto_sols
from utils.cal_ps_hv import cal_ps_hv

# The author's entry point sets cwd on import.
cwd = os.getcwd()
try:
    import test_mocvrp_n50 as official
finally:
    os.chdir(cwd)


DEV_SEED = 59137
DEV_COUNT = 64


def write_atomic(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            output.write(content)
            output.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def make_dev(path):
    path = Path(path)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.random.default_generator.manual_seed(DEV_SEED)
        depot, customers, demand = get_random_problems(DEV_COUNT, 50)
    data = dict(split='development', seed=DEV_SEED, node_data=torch.cat((depot, customers), dim=1),
                demand_data=demand.unsqueeze(-1))
    if path.exists():
        existing = torch.load(path, map_location='cpu', weights_only=True)
        if (existing.get('split') != data['split'] or existing.get('seed') != DEV_SEED
                or any(not torch.equal(existing[key], data[key]) for key in ('node_data', 'demand_data'))):
            raise ValueError(f'{path} already contains different data')
    else:
        buffer = io.BytesIO()
        torch.save(data, buffer)
        write_atomic(path, buffer.getvalue())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    write_atomic(str(path) + '.sha256', f'{digest}  {path.name}\n'.encode())
    return digest


@torch.inference_mode()
def evaluate(checkpoint, variant='official', device='cuda:0', batch_size=200, augmentations=(1, 8),
             *, dev_data=None, preferences=101, save_front=False):
    checkpoint = Path(checkpoint).resolve()
    device = torch.device(device)
    if batch_size < 1 or not augmentations or any(aug not in (1, 8) for aug in augmentations):
        raise ValueError('Expected a positive batch size and 1x or 8x augmentation')
    if preferences < 2 or (dev_data is None and preferences != 101):
        raise ValueError('Use at least two preferences for development and exactly 101 for official test')
    data_dir = POMO.with_name('POMO-U') if variant == 'unified' else POMO
    dataset = Path(dev_data).resolve() if dev_data else data_dir / 'data/testdata_cvrp_size50.pt'
    data = torch.load(dataset, map_location='cpu', weights_only=True)
    if dev_data and (data.get('split') != 'development' or data.get('seed') != DEV_SEED):
        raise ValueError(f'Expected the seed-{DEV_SEED} development set produced by make-dev')
    xy = data['node_data'].to(device)
    demand = data['demand_data'].squeeze(-1).to(device)
    size = official.env_params['problem_size']
    count = DEV_COUNT if dev_data else official.tester_params['test_episodes']
    if xy.shape != (count, size + 1, 2) or demand.shape != (count, size):
        raise ValueError(f'Unexpected shapes in the author dataset: {xy.shape}, {demand.shape}')
    with torch.serialization.safe_globals([set]):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'variant' in saved and saved['variant'] != variant:
        raise ValueError(f"Checkpoint belongs to {saved['variant']}, requested {variant}")
    config = dict(official.tester_params, use_cuda=device.type == 'cuda', test_episodes=count,
                  cuda_device_num=device.index or 0, test_batch_size=batch_size)
    # POMO-U and POMO ship identical model code and use the same sizes at N=50.
    factory = MOCVRPTester.Model
    env_factory = MOCVRPTester.Env
    if variant not in ('official', 'unified'):
        options = saved.get('po_options', {})
        decoder = options.get('decoder', 'original')
        factory = partial(make_model, variant, decoder=decoder, encoder=options.get('encoder', 'original'),
                          omit_adapter=options.get('omit') == 'adapter')
        env_factory = partial(make_env, decoder)

    with patch.object(MOCVRPTester, 'Model', factory), patch.object(MOCVRPTester, 'Env', env_factory):
        tester = MOCVRPTester.CVRPTester(official.env_params, official.model_params, config,
                                          checkpoint_dict=saved)
    if variant == 'task':
        # Older checkpoints were trained with task IDs only at the exact endpoints.
        tester.model.encoder.task_endpoint_width = saved.get('task_endpoint_width', 0.)

    directions = []
    for i in range(preferences):
        wm = i / (preferences - 1)
        pref = torch.tensor((1 - wm, wm), device=device, dtype=torch.float32)
        directions.append(pref / pref.sum())
    ref = np.array([45., 4.])
    report = dict(variant=variant, checkpoint=str(checkpoint), epoch=saved['epoch'], dataset=str(dataset),
                  split='development' if dev_data else 'official_test', dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                  instances=count, preferences=len(directions), reference=ref.tolist(), results={},
                  execution=dict(batch_size=min(count, batch_size), batches_per_preference=(count + batch_size - 1) // batch_size))
    if dev_data:
        report['dataset_seed'] = DEV_SEED
    if save_front:
        report['preference_grid'] = torch.stack(directions).cpu().tolist()
    if 'po_options' in saved:
        report['po_options'] = saved['po_options']
    for aug in augmentations:
        config['aug_factor'] = aug
        front = torch.empty(count, len(directions), 2, device='cpu')
        started = perf_counter()
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            for i, pref in enumerate(directions):
                d, m = tester.run(xy[:, :1], xy[:, 1:], demand, pref, episode=start)
                front[start:stop, i, :] = torch.cat((d, m), dim=1)
        seconds = perf_counter() - started
        archive = Pareto_sols(p_size=size, pop_size=count, obj_num=2)
        archive.update_PE(objs=front.to(device))
        pf, n, _ = archive.show_PE()
        hv = cal_ps_hv(pf, n, ref)
        distance, makespan = front[:, 0, 0].double(), front[:, -1, 1].double()
        result = dict(mean_hv=float(hv.mean()), seconds=seconds,
                      mean_D=distance.mean().item(), mean_M=makespan.mean().item(),
                      per_instance=[dict(instance=i, hv=float(h), D=d, M=m)
                                    for i, (h, d, m) in enumerate(zip(hv.ravel(), distance.tolist(), makespan.tolist()))])
        if save_front:
            result['costs_by_preference'] = front.tolist()  # [instance, preference, (D, M)]
        report['results'][f'{aug}x'] = result
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('boundary', 'task', 'po', 'official', 'unified', 'make-dev'))
    parser.add_argument('path', type=Path, help='Model checkpoint, or the output dataset when using make-dev')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=200)
    parser.add_argument('--dev-data', type=Path, help='Development set generated by make-dev')
    parser.add_argument('--preferences', type=int, help='Grid size (default: 21 for development, 101 for test)')
    parser.add_argument('--augmentations', nargs='+', type=int, choices=(1, 8))
    parser.add_argument('--save-front', action='store_true', help='Also save each preference\'s selected (D, M)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.variant == 'make-dev':
        print(f'{make_dev(args.path)}  {args.path}')
        raise SystemExit(0)
    grid = args.preferences if args.preferences is not None else (21 if args.dev_data else 101)
    augmentations = args.augmentations or ((1,) if args.dev_data else (1, 8))
    results = evaluate(args.path, args.variant, args.device, args.batch_size, augmentations,
                       dev_data=args.dev_data, preferences=grid, save_front=args.save_front)
    text = json.dumps(results, indent=2)
    if args.output:
        write_atomic(args.output, (text + '\n').encode())
        for aug, metrics in results['results'].items():
            print(f"{results['split']} {aug} HV={metrics['mean_hv']:.6f} D={metrics['mean_D']:.6f} M={metrics['mean_M']:.6f}")
    else:
        print(text)
