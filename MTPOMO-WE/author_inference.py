"""WE-CA paper decoding: one WS winner per instance and generating preference.

Table 1 reports 200 specialized CVRP100 instances and 101 weights, with 1 or 8
coordinate transforms. The average HV uses the per-instance selected front
with reference (80, 4) and ideal (0, 0). The gap reference is WE-CA-Aug.
https://proceedings.iclr.cc/paper_files/paper/2025/file/78efbc5386c5a7c241e7fcc482d3c3dc-Paper-Conference.pdf
https://github.com/Bill-CJB/WE/blob/849f849da0abf950dd026446aa69b4b7a06d09af/WE-CA/MOCVRP/POMO/test_mocvrp_n100.py#L116-L149
https://github.com/Bill-CJB/WE/blob/849f849da0abf950dd026446aa69b4b7a06d09af/WE-CA/MOCVRP/POMO/MOCVRPTester.py#L154-L184
"""
import torch
from torch.nn.functional import pad

from inference import candidate_batches


@torch.no_grad()
def paper_solutions(policy, env, data, preferences, augmentation):
    """Return (B,K,2) costs and (B,K,2N+1) depot-delimited routes, in preference order."""
    batch = data[0].size(0)
    instances = torch.arange(batch, device=preferences.device)
    selected_costs, selected_routes = [], []
    candidates = candidate_batches(policy, env, data, preferences, augmentation)
    for pref, (costs, routes) in zip(preferences, candidates):
        winner = (costs * pref).sum(-1).argmin(dim=1)
        selected_costs.append(costs[instances, winner])
        route = routes[instances, winner]
        selected_routes.append(pad(route, (0, 2 * env.problem_size + 1 - route.size(-1))))
    return torch.stack(selected_costs, dim=1), torch.stack(selected_routes, dim=1)
