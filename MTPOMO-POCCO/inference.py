"""POCCO-C policy adapter for the shared Pareto evaluator."""

import torch

from models.MTLModel import MTLModel
from objectives import pack_candidates, rollout


METHOD = "POCCO-C"


def load_policy(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get('method') != METHOD:
        raise ValueError(f'Expected a {METHOD} checkpoint, got {checkpoint.get("method")}')
    params = dict(checkpoint['model_params'], device=device)
    model = MTLModel(**params).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.set_eval_type('argmax')
    return model.eval()


@torch.no_grad()
def candidate_batches(policy, env, data, preferences, augmentation):
    for preference in preferences:
        reward, _ = rollout(policy, env, data, preference, augmentation=augmentation)
        yield pack_candidates(-reward, env.selected_node_list, data[0].size(0))
