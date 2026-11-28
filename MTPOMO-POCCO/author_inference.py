"""POCCO-C decoding with the author's test clipping and preference augmentation.

Table 1 reports plain and augmented CVRP100 inference. The 200-instance test
file is byte-identical to WE-CA's. Each of 101 preferences selects its own WS
winner. The mean per-instance HV uses reference (80, 4) and ideal (0, 0).
The reported CVRP100 gaps match the POCCO-W-Aug reference (0.4089), although
the metrics paragraph names POCCO-W. The script defaults to 8 transforms.
https://proceedings.neurips.cc/paper_files/paper/2025/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf
https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOCVRP/POMO/test_mocvrp.py#L127-L182
https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOCVRP/MOCVRProblemDef.py#L97-L104
https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOCVRP/POMO/MOCVRPTester.py#L153-L175
"""
import torch
from torch.nn.functional import pad

from objectives import pack_candidates, rollout


@torch.no_grad()
def paper_solutions(policy, env, data, preferences, augmentation, scale_table=None):
    """Return (B,K,2) costs and (B,K,2N+1) depot-delimited routes, in preference order."""
    batch = data[0].size(0)
    instances = torch.arange(batch, device=preferences.device)
    selected_costs, selected_routes = [], []
    decoder_params = policy.decoder.model_params
    training_clip = decoder_params['logit_clipping']
    decoder_params['logit_clipping'] = 10  # Official test_mocvrp.py uses 10; train_mocvrp.py uses 50.
    try:
        for index, pref in enumerate(preferences):
            # All instances in each coordinate transform share one positive scale.
            scales = pref.new_ones(augmentation)
            if scale_table is not None:
                scales = scale_table[index]
            elif augmentation == 8:
                scales[1:].uniform_(1e-6, 1.)
            scaled = scales[:, None] * pref
            model_pref = scaled.repeat_interleave(batch, dim=0)
            reward, _ = rollout(policy, env, data, model_pref, augmentation)
            costs, routes = pack_candidates(-reward, env.selected_node_list, batch)
            # Match the official tester's weight normalization only for ranking.
            x = 1 / (1 + scaled[:, 1] / scaled[:, 0])
            weights = torch.stack((x, 1 - x), dim=-1).repeat_interleave(env.pomo_size, dim=0)
            winner = (costs * weights).sum(-1).argmin(dim=1)
            selected_costs.append(costs[instances, winner])
            route = routes[instances, winner]
            selected_routes.append(pad(route, (0, 2 * env.problem_size + 1 - route.size(-1))))
    finally:
        decoder_params['logit_clipping'] = training_clip
    return torch.stack(selected_costs, dim=1), torch.stack(selected_routes, dim=1)
