import torch
from models.MTLModel import MTLModel
from objectives import pack_candidates, rollout


METHOD = "WE-CA"


def load_policy(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get('method') != METHOD:
        raise ValueError(f'Expected a {METHOD} checkpoint, got {checkpoint.get("method")}')
    model = MTLModel(**dict(checkpoint['model_params'], device=device, eval_type='argmax')).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()


def candidate_batches(policy, env, data, preferences, augmentation):
    for preference in preferences:
        reward, _ = rollout(policy, env, data, preference, augmentation)
        yield pack_candidates(-reward, env.selected_node_list, data[0].size(0))
