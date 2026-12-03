"""One shared PMOCO policy with a discrete objective-task ID on the depot."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from torch import nn
from torch.nn import functional as F


# The corrected environment lives next to a different MOCVRPModel.py.
path = Path(__file__).resolve().parents[1] / 'PMOCO/MOCVRP/POMO/MOCVRPModel.py'
spec = spec_from_file_location('pmoco_official_model', path)
official = module_from_spec(spec)
spec.loader.exec_module(official)
OfficialModel = official.CVRPModel


class TaskDepotEmbedding(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.task_embedding = nn.Parameter(self.weight.new_zeros(3, original.out_features))
        self.task = 'DM'

    def forward(self, depot_xy):
        task_id = {'D': 0, 'M': 1, 'DM': 2}[self.task]
        return F.linear(depot_xy, self.weight, self.bias) + self.task_embedding[task_id]


class TaskModel(OfficialModel):
    def __init__(self, **model_params):
        super().__init__(**model_params)
        self.encoder.embedding_depot = TaskDepotEmbedding(self.encoder.embedding_depot)

    def set_task(self, task):
        self.encoder.embedding_depot.task = task
