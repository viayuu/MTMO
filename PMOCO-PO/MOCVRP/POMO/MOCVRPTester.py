import argparse
import json
from pathlib import Path

import numpy as np
import torch

from MOCVRPEnv import CVRPEnv as Env
from MOCVRPModel import CVRPModel as Model
from MOCVRProblemDef import augment_xy_data_by_8_fold, get_random_problems


AUTHOR_DATA = Path(__file__).resolve().parents[3] / 'downloads/mtpomo_paper/testdata_cvrp_size100.pt'
REFERENCES = {20: (15., 3.), 50: (40., 3.), 100: (80., 4.)}


def select_candidates(costs, pref, aug_factor, batch_size):
    """Select a whole (D, M) vector per instance across every augmentation and POMO start."""
    # Augmentations are packed in consecutive batches by augment_xy_data_by_8_fold.
    candidates = costs.reshape(aug_factor, batch_size, -1, 2).transpose(0, 1).reshape(batch_size, -1, 2)
    best = (candidates * pref).sum(dim=-1).argmin(dim=1)
    return candidates[torch.arange(batch_size, device=costs.device), best]


def mean_hv(fronts, reference):
    """Exact normalized 2D hypervolume, computed separately for each instance."""
    ref = np.asarray(reference, dtype=np.float64)
    areas = []
    for points in np.asarray(fronts, dtype=np.float64):
        points = points[(points < ref).all(axis=1)]
        if not len(points):
            areas.append(0.)
            continue
        ordered = points[points[:, 0].argsort()]
        widths = np.diff(ordered[:, 0], append=ref[0])
        heights = ref[1] - np.minimum.accumulate(ordered[:, 1])
        areas.append(widths @ heights)
    return float(np.mean(areas) / ref.prod())


class CVRPTester:
    def __init__(self, size, checkpoint, device, batch_size):
        self.device = torch.device(device)
        self.batch_size = batch_size
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device.index or 0)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            torch.set_default_tensor_type('torch.FloatTensor')
        self.env = Env(problem_size=size, pomo_size=size)
        model_params = dict(embedding_dim=128, sqrt_embedding_dim=128 ** .5, encoder_layer_num=6,
                            qkv_dim=16, head_num=8, logit_clipping=10, ff_hidden_dim=512)
        # The official checkpoint stores a Python set in its training log.
        with torch.serialization.safe_globals([set]):
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model_params.update(state.get('model_params', {}))
        self.model = Model(**dict(model_params, eval_type='argmax')).to(self.device).eval()
        weights = state['model_state_dict']
        self.variant = 'PMOCO-PO'
        if 'preference_sampler' not in state and not any('_adapter.' in key for key in weights):
            # Zero output in each fresh residual adapter reproduces the original PMOCO policy.
            weights = {**weights, **{k: v for k, v in self.model.state_dict().items() if '_adapter.' in k}}
            self.variant = 'PMOCO (original weights)'
        self.model.load_state_dict(weights)

    @torch.inference_mode()
    def run(self, problems, preferences, aug_factor):
        chunks = []
        for start in range(0, len(problems[0]), self.batch_size):
            depot_xy, node_xy, node_demand = [x[start:start + self.batch_size].to(self.device) for x in problems]
            batch_size = len(depot_xy)
            if aug_factor == 8:
                depot_xy = augment_xy_data_by_8_fold(depot_xy)
                node_xy = augment_xy_data_by_8_fold(node_xy)
                node_demand = node_demand.repeat(8, 1)
            self._load_batch(depot_xy, node_xy, node_demand)
            front = []
            for pref in preferences:
                reset_state, _, _ = self.env.reset()
                self.model.decoder.assign(pref)
                self.model.pre_forward(reset_state, pref)
                state, reward, done = self.env.pre_step()
                while not done:
                    selected, _ = self.model(state)
                    state, reward, done = self.env.step(selected)
                # The environment replays every finished trajectory before this selection.
                front.append(select_candidates(-reward, pref, aug_factor, batch_size))
            chunks.append(torch.stack(front, dim=1).cpu())
        return torch.cat(chunks).numpy()

    def _load_batch(self, depot_xy, node_xy, node_demand):
        self.env.batch_size = len(depot_xy)
        self.env.reset_state.depot_xy = depot_xy
        self.env.reset_state.node_xy = node_xy
        self.env.reset_state.node_demand = node_demand
            
        self.env.depot_node_xy = torch.cat((depot_xy, node_xy), dim=1)
        # shape: (batch, problem+1, 2)
        depot_demand = torch.zeros(size=(self.env.batch_size, 1))
        # shape: (batch, 1)
        self.env.depot_node_demand = torch.cat((depot_demand, node_demand), dim=1)
        # shape: (batch, problem+1)   
        
        self.env.BATCH_IDX = torch.arange(self.env.batch_size)[:, None].expand(self.env.batch_size, self.env.pomo_size)
        self.env.POMO_IDX = torch.arange(self.env.pomo_size)[None, :].expand(self.env.batch_size, self.env.pomo_size)
        
        self.env.step_state.BATCH_IDX = self.env.BATCH_IDX
        self.env.step_state.POMO_IDX = self.env.POMO_IDX


def main(size):
    parser = argparse.ArgumentParser(description='PMOCO-PO CVRP per-instance HV evaluation')
    parser.add_argument('--checkpoint', type=Path, required=True, help='PMOCO-PO checkpoint, or official PMOCO weights for a baseline')
    parser.add_argument('--data', type=Path, default=AUTHOR_DATA if size == 100 else None,
                        help='Author-format .pt dataset. N=100 defaults to the published 200 instances.')
    parser.add_argument('--instances', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--preferences', type=int, default=101)
    parser.add_argument('--augmentation', nargs='+', type=int, choices=(1, 8), default=[1, 8])
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, help='Optional JSON report')
    args = parser.parse_args()
    if min(args.instances, args.batch_size) < 1 or args.preferences < 2:
        parser.error('Use positive instance and batch sizes, and at least two preferences.')
    if args.data is not None:
        data = torch.load(args.data, map_location='cpu', weights_only=True)
        xy = data['node_data'][:args.instances]
        if len(xy) < args.instances or xy.size(1) != size + 1:
            parser.error(f'Expected at least {args.instances} instances of CVRP{size} in {args.data}')
        demand = data['demand_data'][:args.instances].reshape(len(xy), size)
        problems = (xy[:, :1], xy[:, 1:], demand)
        source = str(args.data.resolve())
    else:
        torch.manual_seed(1234)
        problems = get_random_problems(args.instances, size)
        source = 'PMOCO generator, seed 1234'

    tester = CVRPTester(size, args.checkpoint, args.device, args.batch_size)
    w_m = torch.linspace(0, 1, args.preferences, device=tester.device)
    preferences = torch.stack((1 - w_m, w_m), dim=-1)
    ref_d, ref_m = REFERENCES[size]
    report = dict(checkpoint=str(args.checkpoint.resolve()), model=tester.variant, data=source,
                  size=size, instances=args.instances,
                  preferences=args.preferences, reference=[ref_d, ref_m], mean_instance_hv={})
    for aug in args.augmentation:
        front = tester.run(problems, preferences, aug)
        metrics = dict(D=float(np.maximum(0, 1 - front[:, 0, 0] / ref_d).mean()),
                       M=float(np.maximum(0, 1 - front[:, -1, 1] / ref_m).mean()),
                       DM=mean_hv(front, (ref_d, ref_m)))
        report['mean_instance_hv'][f'{aug}x'] = metrics
        print(f'{aug}x  ' + '  '.join(f'{k}={v:.6%}' for k, v in metrics.items()), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + chr(10))
