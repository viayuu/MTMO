"""One shared PMOCO policy with an encoder adapter for each objective task."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch
from torch import nn


# The corrected environment lives next to a different MOCVRPModel.py.
path = Path(__file__).resolve().parents[1] / 'PMOCO/MOCVRP/POMO/MOCVRPModel.py'
spec = spec_from_file_location('pmoco_official_model', path)
official = module_from_spec(spec)
spec.loader.exec_module(official)
OfficialModel = official.CVRPModel


class TaskEncoder(nn.Module):
    def __init__(self, encoder, dim):
        super().__init__()
        self.embedding_depot = encoder.embedding_depot
        self.embedding_node = encoder.embedding_node
        self.layers = encoder.layers
        self.task_adapters = nn.ModuleDict()
        for task in ('D', 'M', 'DM'):
            adapter = nn.Sequential(nn.Linear(dim, dim // 4), nn.ReLU(), nn.Linear(dim // 4, dim))
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
            self.task_adapters[task] = adapter
        self.task = None

    def forward(self, depot_xy, node_xy_demand):
        nodes = torch.cat((self.embedding_depot(depot_xy), self.embedding_node(node_xy_demand)), dim=1)
        nodes = nodes + self.task_adapters[self.task](nodes)
        for layer in self.layers:
            nodes = layer(nodes)
        return nodes


class TaskModel(OfficialModel):
    def __init__(self, **model_params):
        super().__init__(**model_params)
        self.encoder = TaskEncoder(self.encoder, model_params['embedding_dim'])

    def set_task(self, task):
        self.encoder.task = task
