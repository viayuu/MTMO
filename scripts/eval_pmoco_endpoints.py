"""Evaluate CVRP20 endpoint costs and hypervolume using the same 101 greedy preferences."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
from pmoco_endpoint_model import OfficialModel, TaskModel

# The official policy and corrected replay environment have distinct source trees.
MOCVRP = ROOT / 'PMOCO-PO' / 'MOCVRP'
sys.path[:0] = [str(MOCVRP / 'POMO'), str(MOCVRP)]
from MOCVRProblemDef import get_random_problems
from MOCVRPEnv import CVRPEnv
from MOCVRPTester import CVRPTester, mean_hv


class EndpointModel(OfficialModel):
    def pre_forward(self, state, pref):
        super().pre_forward(state)


class EndpointTaskModel(TaskModel):
    def pre_forward(self, state, pref):
        wd = pref[0].item()
        self.set_task('D' if wd == 1 else 'M' if wd == 0 else 'DM')
        super().pre_forward(state)


class EndpointTester(CVRPTester):
    def __init__(self, variant, checkpoint, device, batch_size):
        self.device = torch.device(device)
        self.batch_size = batch_size
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device.index or 0)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        self.env = CVRPEnv(problem_size=20, pomo_size=20)
        with torch.serialization.safe_globals([set]):
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        params = dict(embedding_dim=128, sqrt_embedding_dim=128 ** .5, encoder_layer_num=6,
                      qkv_dim=16, head_num=8, logit_clipping=10, ff_hidden_dim=512)
        params.update(state.get('model_params', {}))
        cls = EndpointTaskModel if variant == 'task' else EndpointModel
        self.model = cls(**dict(params, eval_type='argmax')).to(self.device).eval()
        self.model.load_state_dict(state['model_state_dict'])
        self.epoch = state['epoch']


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(report, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--variant', choices=('original', 'boundary', 'task'), required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    # Match the existing HV evaluation: generate the full 200 before changing device.
    torch.manual_seed(1234)
    problems = get_random_problems(200, 20)
    # With unlimited vehicles, one tour per customer attains the farthest customer's round trip.
    depot, customers, _ = problems
    optimal_m = (2 * (customers.double() - depot.double()).norm(dim=2).amax(dim=1)).numpy()
    tester = EndpointTester(args.variant, args.checkpoint, args.device, args.batch_size)
    wm = torch.linspace(0, 1, 101, device=tester.device)
    preferences = torch.stack((1 - wm, wm), dim=1)
    reference = (30., 4.)
    report = dict(variant=args.variant, epoch=tester.epoch, checkpoint=str(args.checkpoint.resolve()),
                  problem='CVRP20', data_seed=1234, instances=200,
                  preferences=2, endpoints={'D': [1, 0], 'M': [0, 1]},
                  hv_reference=reference, hv_normalizer=120., optimal_M_mean=float(optimal_m.mean()),
                  optimal_M_tolerance=1e-5, results={})
    endpoint_fronts = {}
    for aug in (1, 8):
        front = tester.run(problems, preferences[[0, -1]], aug)
        endpoint_fronts[aug] = front
        values = {'D': front[:, 0, 0], 'M': front[:, -1, 1]}
        metrics = {name: {'mean': float(v.mean(dtype='float64')), 'per_instance': v.tolist()}
                   for name, v in values.items()}
        metrics['M']['optimal_hits'] = int((abs(values['M'] - optimal_m) <= 1e-5).sum())
        report['results'][f'{aug}x'] = metrics
        print(f"{aug}x  M(0,1)={metrics['M']['mean']:.6f}  D(1,0)={metrics['D']['mean']:.6f}"
              f"  M optimal={metrics['M']['optimal_hits']}/200", flush=True)
    write_report(args.output.with_name(args.output.stem + '.endpoints.json'), report)

    report['preferences'] = len(preferences)
    for aug in (1, 8):
        interior = tester.run(problems, preferences[1:-1], aug)
        ends = endpoint_fronts[aug]
        front = np.concatenate((ends[:, :1], interior, ends[:, -1:]), axis=1)
        hv = mean_hv(front, reference)
        report['results'][f'{aug}x']['HV'] = hv
        print(f'{aug}x  HV={hv:.6%}', flush=True)
    write_report(args.output, report)


if __name__ == '__main__':
    main()
