"""Evaluate WE-CA and its three variants on the author's 200 Bi-CVRP50 instances."""
import argparse
import json
import os
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from variants import POMO, make_env, make_model
import MOCVRPTester
from utils.cal_pareto_demo import Pareto_sols
from utils.cal_ps_hv import cal_ps_hv

# The author's entry point sets cwd on import.
cwd = os.getcwd()
try:
    import test_mocvrp_n50 as official
finally:
    os.chdir(cwd)


@torch.inference_mode()
def evaluate(checkpoint, variant='official', device='cuda:0', batch_size=200, augmentations=(1, 8)):
    checkpoint = Path(checkpoint).resolve()
    device = torch.device(device)
    if batch_size < 1 or any(aug not in (1, 8) for aug in augmentations):
        raise ValueError('Expected a positive batch size and 1x or 8x augmentation')
    data_dir = POMO.with_name('POMO-U') if variant == 'unified' else POMO
    dataset = data_dir / 'data/testdata_cvrp_size50.pt'
    data = torch.load(dataset, map_location='cpu', weights_only=True)
    xy = data['node_data'].to(device)
    demand = data['demand_data'].squeeze(-1).to(device)
    size = official.env_params['problem_size']
    count = official.tester_params['test_episodes']
    if xy.shape != (count, size + 1, 2) or demand.shape != (count, size):
        raise ValueError(f'Unexpected shapes in the author dataset: {xy.shape}, {demand.shape}')
    with torch.serialization.safe_globals([set]):
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'variant' in saved and saved['variant'] != variant:
        raise ValueError(f"Checkpoint belongs to {saved['variant']}, requested {variant}")
    config = dict(official.tester_params, use_cuda=device.type == 'cuda',
                  cuda_device_num=device.index or 0, test_batch_size=batch_size)
    # POMO-U and POMO ship identical model code and use the same sizes at N=50.
    factory = MOCVRPTester.Model
    env_factory = MOCVRPTester.Env
    if variant not in ('official', 'unified'):
        decoder = saved.get('po_options', {}).get('decoder', 'original')
        factory = partial(make_model, variant, decoder=decoder)
        env_factory = partial(make_env, decoder)

    with patch.object(MOCVRPTester, 'Model', factory), patch.object(MOCVRPTester, 'Env', env_factory):
        tester = MOCVRPTester.CVRPTester(official.env_params, official.model_params, config,
                                          checkpoint_dict=saved)
    if variant == 'task':
        # Older checkpoints were trained with task IDs only at the exact endpoints.
        tester.model.encoder.task_endpoint_width = saved.get('task_endpoint_width', 0.)

    directions = []
    for i in range(101):
        pref = torch.tensor((1 - i / 100, i / 100), device=device, dtype=torch.float32)
        directions.append(pref / pref.sum())
    ref = np.array([45., 4.])
    report = dict(variant=variant, checkpoint=str(checkpoint), epoch=saved['epoch'], dataset=str(dataset),
                  instances=count, preferences=len(directions), reference=ref.tolist(), results={})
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
        report['results'][f'{aug}x'] = dict(mean_hv=float(hv.mean()), seconds=seconds,
                                             mean_D=front[:, 0, 0].double().mean().item(),
                                             mean_M=front[:, -1, 1].double().mean().item())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('boundary', 'task', 'po', 'official', 'unified'))
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=200)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = evaluate(args.checkpoint, args.variant, args.device, args.batch_size)
    text = json.dumps(results, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
