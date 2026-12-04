"""Run the public PMOCO MOCVRP100 tester on 200 generated or saved instances."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
AUTHOR = REPO / 'PMOCO/MOCVRP/POMO'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def reproduce(args):
    output = args.output.resolve()
    source = args.instances.resolve() if args.instances else None
    output.mkdir(parents=True, exist_ok=True)
    # The author's entry point changes directory on import and uses absolute module names.
    cwd = Path.cwd()
    sys.path[:0] = [str(AUTHOR), str(AUTHOR.parent), str(REPO / 'PMOCO')]
    try:
        from test_mocvrp_n100 import Tester, env_params, model_params, tester_params, get_random_problems, hvwfg
    finally:
        os.chdir(cwd)

    weights = (AUTHOR / tester_params['model_load']['path']).resolve()
    cfg = dict(tester_params, cuda_device_num=args.gpu, test_episodes=200,
               model_load=dict(tester_params['model_load'], path=str(weights)))
    tester = Tester(env_params=env_params, model_params=model_params, tester_params=cfg)
    if source is None:
        # Set the generator immediately before the draw, independently of model initialization.
        torch.manual_seed(args.seed)
        data = get_random_problems(200, 100)
    else:
        data = tuple(x.to(tester.device) for x in torch.load(source, map_location='cpu', weights_only=True))
    cpu_data = tuple(x.cpu() for x in data)
    if tuple(tuple(x.shape) for x in cpu_data) != ((200,1,2), (200,100,2), (200,100)):
        raise ValueError('Expected 200 MOCVRP100 instances in the PMOCO (depot, nodes, normalized demands) format')
    frozen = output / 'instances.pt'
    if frozen.exists():
        saved = torch.load(frozen, map_location='cpu', weights_only=True)
        if len(saved) != len(cpu_data) or not all(torch.equal(a, b) for a, b in zip(saved, cpu_data)):
            raise ValueError(f'{frozen} already holds a different test set')
    else:
        temporary = output / 'instances.pt.tmp'
        with temporary.open('wb') as stream:
            torch.save(cpu_data, stream)
        temporary.replace(frozen)

    reference = np.array([60., 3.])
    checkpoint = weights / f"checkpoint_mocvrp-{cfg['model_load']['epoch']}.pt"
    metadata = dict(seed=args.seed, input_file=str(source) if source else None, instances=200, customers=100,
                    device=torch.cuda.get_device_name(tester.device), torch_version=str(torch.__version__),
                    cuda_version=torch.version.cuda, generator_device=data[0].device.type if not source else None,
                    data_sha256=sha256(frozen), checkpoint_sha256=sha256(checkpoint), reference=reference.tolist(),
                    batch_size=cfg['test_batch_size'], pomo_starts=env_params['pomo_size'], preferences=101)
    for aug in (1, 8):
        tester.tester_params['aug_factor'] = aug
        points = np.empty((101, 2), dtype=np.float64)
        for i in range(101):
            pref = torch.zeros(2, device=tester.device)
            pref[0], pref[1] = 1 - 0.01 * i, 0.01 * i
            pref = pref / torch.sum(pref)
            points[i] = [v.item() for v in tester.run(*data, pref)]
        hv = float(hvwfg.wfg(points, reference) / reference.prod())
        np.save(output / f'preference_means_aug{aug}.npy', points)
        print(f"seed={args.seed} aug={aug} HV={hv:.8f}", flush=True)
        metadata[f'hv_aug{aug}'] = hv
    temporary = output / 'metrics.json.tmp'
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    temporary.replace(output / 'metrics.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument('--seed', type=int, help='Generate new data with this seed immediately before sampling')
    data_group.add_argument('--instances', type=Path, help='Replay a saved PMOCO (depot, nodes, normalized demands) tuple')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    reproduce(parser.parse_args())
