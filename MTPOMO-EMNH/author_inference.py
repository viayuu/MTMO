"""Select one route per preference as in EMNH CVRP/run.py (MODE=2)."""
import torch
from torch.nn.functional import pad

from inference import candidate_batches


@torch.no_grad()
def paper_solutions(policy, env, data, preferences, augmentation):
    """Choose the minimum weighted cost across this policy's starts and augmentations."""
    selected_costs, selected_routes = [], []
    batch = torch.arange(data[0].size(0), device=env.device)
    route_length = 2 * env.problem_size + 1
    batches = candidate_batches(policy, env, data, preferences, augmentation)
    for weight, (costs, routes) in zip(preferences, batches):
        best = (costs * weight.to(costs)).sum(-1).argmin(-1)
        selected_costs.append(costs[batch, best])
        selected_routes.append(pad(routes[batch, best], (0, route_length - routes.size(-1))))
    return torch.stack(selected_costs, dim=1), torch.stack(selected_routes, dim=1)
