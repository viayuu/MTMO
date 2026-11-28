import torch

from models.MTLModel import MTLModel
from nhde import search


def load_policy(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MTLModel(**dict(checkpoint['model_params'], device=device)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint['nhde']


def candidate_batches(policy, env, data, preferences, augmentation):
    model, config = policy
    yield search(model, env, data, preferences, augmentation, config)
