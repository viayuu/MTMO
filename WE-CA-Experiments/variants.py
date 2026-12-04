"""Objective conditioning before the first layer of the official WE-CA encoder."""
import sys
from pathlib import Path

import torch
from torch import nn


POMO = Path(__file__).resolve().parents[1] / 'WE-CA/WE-CA/MOCVRP/POMO'
sys.path[:0] = [str(POMO), str(POMO.parent), str(POMO.parents[1])]
from MOCVRPModel import CVRPModel


def adapter(dim):
    layers = nn.Sequential(nn.Linear(dim, dim // 4), nn.ReLU(), nn.Linear(dim // 4, dim))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class ObjectiveEncoder(nn.Module):
    def __init__(self, encoder, variant):
        super().__init__()
        self.embedding_depot = encoder.embedding_depot
        self.embedding_node = encoder.embedding_node
        self.embedding_pref = encoder.embedding_pref
        self.layers = encoder.layers
        self.variant = variant
        dim = self.embedding_node.out_features
        if variant == 'task':
            self.task_endpoint_width = 0.05
            self.task_embedding = nn.Parameter(torch.zeros(3, dim))
        elif variant == 'po':
            self.distance_adapter = adapter(dim)
            self.makespan_adapter = adapter(dim)
            self.joint_adapter = adapter(dim)
        else:
            raise ValueError(f'Unknown encoder variant: {variant}')

    def forward(self, depot_xy, node_xy_demand, pref):
        depot = self.embedding_depot(depot_xy)
        wd, wm = pref.unbind()
        if self.variant == 'task':
            # Bin only the task ID. WE-CA still receives the sampled preference.
            width = self.task_endpoint_width
            task = torch.where(wm <= width, 0, torch.where(wd <= width, 1, 2))
            depot = depot + self.task_embedding[task]
        nodes = torch.cat((depot, self.embedding_node(node_xy_demand)), dim=1)
        if self.variant == 'po':
            nodes = (nodes + wd * self.distance_adapter(nodes) + wm * self.makespan_adapter(nodes)
                     + (4 * wd * wm) * self.joint_adapter(nodes))

        # WE-CA's native preference token and its FiLM attention layers.
        embedded_pref = self.embedding_pref(pref)[None, None, :].expand(nodes.size(0), 1, -1)
        out = torch.cat((nodes, embedded_pref), dim=1)
        for layer in self.layers:
            out = layer(out)
        return out


def make_model(variant, **model_params):
    model = CVRPModel(**model_params)
    if variant != 'boundary':
        model.encoder = ObjectiveEncoder(model.encoder, variant)
    return model
