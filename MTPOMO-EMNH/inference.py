import torch

from models.MTLModel import MTLModel
from objectives import pack_candidates, rollout


METHOD = "EMNH"


def load_policy(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if checkpoint.get('method') != 'EMNH' or checkpoint.get('stage') != 'adapted':
        raise ValueError('Evaluation requires adapted.pt from train.py --mode finetune.')
    model = MTLModel(**dict(checkpoint['model_params'], device=device)).to(device)
    model.set_eval_type('argmax')
    model.eval()
    return model, checkpoint['weights'], checkpoint['policies']


@torch.no_grad()
def candidate_batches(policy, env, data, preferences, augmentation):
    model, weights, policies = policy
    for preference in preferences.detach().cpu():
        index = (weights - preference[0]).abs().argmin().item()
        expected = torch.stack((weights[index], 1 - weights[index]))
        if not torch.allclose(preference.to(expected), expected, rtol=0, atol=1e-6):
            raise ValueError(f'No adapted EMNH model for preference {preference.tolist()}; use its trained grid.')
        model.load_state_dict(policies[index])
        reward, _ = rollout(model, env, data, None, augmentation=augmentation)
        yield pack_candidates(-reward, env.selected_node_list, data[0].size(0))
