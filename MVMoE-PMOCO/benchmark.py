"""Shared problem instances and official policies for the PMOCO-style evaluation."""
import fcntl
import importlib
import sys
from pathlib import Path

import torch

from models import MOEModel
from objectives import route_objectives
from utils import get_env

SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(SOURCE_ROOT))
sys.path.append(str(SOURCE_ROOT / 'PMOCO' / 'MOCVRP'))
from MOCVRProblemDef import augment_xy_data_by_8_fold, get_random_problems
from POMO.MOCVRPEnv import CVRPEnv as AuthorCVRPEnv
from POMO.MOCVRPModel import CVRPModel as PMOCOModel

CVRP_REFERENCES = {20: (15, 3), 50: (40, 3), 100: (60, 3)}


def evaluation_cases(method, problem, sizes, dataset='auto'):
    """Fixed CVRP50/100 files also supply a separate, paired solver endpoint."""
    for size in sizes:
        for env_class in get_env(problem):
            name = env_class.__name__[:-3]
            if name == 'CVRP' and size in CVRP_REFERENCES and dataset != 'mvmoe':
                yield 'pmoco', name, size
            if method != 'pmoco' and size in (50, 100, 200) and dataset != 'pmoco':
                yield 'mvmoe', name, size


def endpoint_only(method, dataset, name, size):
    return method == 'mvmoe' or (dataset == 'mvmoe' and name == 'CVRP' and size in (50, 100))


def shared_cvrp(directory, size, count, seed):
    """Generate the author's normalized tensors once per test set, also across shards."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'cvrp{size}_seed{seed}_n{count}.pt'
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            with torch.random.fork_rng(devices=[]), torch.device('cpu'):
                torch.default_generator.manual_seed(seed)
                data = get_random_problems(count, size)
            temporary = path.with_suffix('.tmp')
            torch.save(data, temporary)
            temporary.replace(path)
    return path, torch.load(path, map_location='cpu', weights_only=True)


class PMOCOEnv(AuthorCVRPEnv):
    """Keep the author's transitions, masks and POMO starts for the official weights."""
    def load_problems(self, batch_size, problems, aug_factor=1):
        depot, nodes, demand = problems  # already divided by capacity by the author
        if aug_factor == 8:
            depot = augment_xy_data_by_8_fold(depot)
            nodes = augment_xy_data_by_8_fold(nodes)
            demand = demand.repeat(8, 1)
        self.batch_size = batch_size * aug_factor
        self.reset_state.depot_xy, self.reset_state.node_xy, self.reset_state.node_demand = depot, nodes, demand
        self.depot_node_xy = torch.cat((depot, nodes), 1)
        self.depot_node_demand = torch.cat((demand.new_zeros(self.batch_size, 1), demand), 1)
        self.BATCH_IDX = torch.arange(self.batch_size, device=depot.device)[:, None].expand(-1, self.pomo_size)
        self.POMO_IDX = torch.arange(self.pomo_size, device=depot.device)[None, :].expand(self.batch_size, -1)
        self.step_state.BATCH_IDX, self.step_state.POMO_IDX = self.BATCH_IDX, self.POMO_IDX

    def _get_travel_distance(self):
        # AuthorCVRPEnv.step calls this before any POMO or augmentation winner is selected.
        return route_objectives(self.depot_node_xy, self.selected_node_list)


def checkpoint_path(method, size, assets_root, override=None):
    if override is not None:
        return Path(override).resolve()
    if method == 'pmoco':
        return assets_root / 'PMOCO/MOCVRP/POMO/result' / f'saved_cvrp{size}_model/checkpoint_mocvrp-200.pt'
    if method == 'mvmoe':
        return assets_root / 'Routing-MVMoE/pretrained/mvmoe_4e_n100/epoch-5000.pt'
    raise ValueError('MTMO evaluation needs a trained --checkpoint')


def load_policy(method, path, device):
    from train import get_parser, args2dict

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if method == 'mtmo':
        model = MOEModel(**dict(checkpoint['model_params'], device=device, eval_type='argmax'))
    else:
        defaults = get_parser().parse_args([])
        defaults.device = device
        params = args2dict(defaults)[1]
        if method == 'pmoco':
            model = PMOCOModel(**params)
        else:
            author = importlib.import_module('Routing-MVMoE.models.MOEModel')
            model = author.MOEModel(**params)
    model.to(device).load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.eval(), checkpoint.get('epoch'), checkpoint.get('env_params', {}).get('problem_size')
