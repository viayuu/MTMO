import torch

from models.MTLModel import MTLModel
from nhde import search


METHOD = "NHDE"


def load_policy(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get('method') != METHOD:
        raise ValueError(f'Expected a {METHOD} checkpoint, got {checkpoint.get("method")}')
    model = MTLModel(**dict(checkpoint['model_params'], device=device)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint['nhde']


def candidate_batches(policy, env, data, preferences, augmentation):
    model, config = policy
    yield search(model, env, data, preferences, augmentation, config)
