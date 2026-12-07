"""Rank two feasible actions by their completed greedy routes at each endpoint."""
from copy import deepcopy

import torch
import torch.nn.functional as F

from variants import action_probs


@torch.no_grad()
def _choose_prefix(actions, fork_steps):
    # Sharing a depth lets all instances fork together, with no padded or skipped actions.
    if not fork_steps:
        return None
    eligible = torch.stack(fork_steps)
    depths = eligible.any(dim=-1).all(dim=-1).nonzero().flatten()
    if not len(depths):
        return None
    offset = depths[torch.randint(len(depths), (), device=actions.device)].item()
    start = eligible[offset].float().multinomial(1).squeeze(-1)
    depth = offset + 2  # the depot and first POMO customer are forced
    trajectory = actions[torch.arange(actions.size(0), device=actions.device), start]
    return trajectory[:, :depth], trajectory[:, depth]


@torch.no_grad()
def _action_pair(mask, sampled):
    # Keep the actual sampled action. When both kinds of alternative exist,
    # give returning to the depot and visiting another customer equal chance.
    feasible = mask.isfinite()
    feasible.scatter_(1, sampled[:, None], False)
    customers = feasible[:, 1:]
    noise = torch.rand(customers.shape, device=sampled.device)
    customer = noise.masked_fill(~customers, -1).argmax(dim=1) + 1
    choose_depot = feasible[:, 0] & (~customers.any(dim=1) | (torch.rand_like(noise[:, 0]) < 0.5))
    other = torch.where(choose_depot, 0, customer)
    return torch.stack((sampled, other), dim=1)


def branch_loss(model, env, actions, beta, fork_steps, stats=None):
    selected = _choose_prefix(actions, fork_steps)
    if selected is None:
        if stats is not None:
            zero = env.depot_node_xy.new_zeros(())
            for key in ('aux_D_loss', 'aux_M_loss', 'branch_pairs', 'branch_D_strict', 'branch_M_strict',
                        'branch_both_strict', 'branch_flips', 'branch_depot_customer', 'branch_customer_customer'):
                stats[key] = zero
        return next(model.parameters()).flatten()[0] * 0
    prefix, sampled = selected
    forks = type(env)(**dict(env.env_params, pomo_size=2))
    graph = env.reset_state
    forks.load_problems(env.batch_size, problems=(graph.depot_xy, graph.node_xy, graph.node_demand))
    forks.reset()
    for node in prefix.unbind(dim=1):
        state, _, _ = forks.step(node[:, None].expand(-1, 2))
    pair = _action_pair(state.ninf_mask[:, 0], sampled)
    losses = []
    for objective, weights in enumerate(((1., 0.), (0., 1.))):
        # Replay the prefix just once; both endpoints start from the same snapshot.
        episode = deepcopy(forks) if objective == 0 else forks
        model.pre_forward(graph, graph.depot_xy.new_tensor(weights))
        # Both copies have the same prefix. One action distribution scores both decisions.
        logp = action_probs(model, episode.step_state)[:, 0].gather(1, pair).log()
        with torch.no_grad():
            state, reward, done = episode.step(pair)
            while not done:
                greedy = action_probs(model, state).argmax(dim=-1)
                state, reward, done = episode.step(greedy)
            # WE-CA returns negative costs, so a larger reward is the winning move.
            margin = reward[:, 0, objective] - reward[:, 1, objective]
            strict = margin.abs() > 1e-5
        diff = logp[:, 0] - logp[:, 1]
        pair_loss = -F.logsigmoid(beta * margin.sign() * diff)
        losses.append((pair_loss * strict).sum() / strict.sum().clamp_min(1))
        if stats is not None:
            stats[('aux_D_loss', 'aux_M_loss')[objective]] = losses[-1].detach()
            stats[('branch_D_strict', 'branch_M_strict')[objective]] = strict.sum()
            if objective == 0:
                distance_margin, distance_strict = margin, strict
            else:
                both = strict & distance_strict
                stats['branch_both_strict'] = both.sum()
                stats['branch_flips'] = (both & (distance_margin.sign() != margin.sign())).sum()
                depot = (pair == 0).any(dim=1)
                stats['branch_depot_customer'] = depot.sum()
                stats['branch_customer_customer'] = (~depot).sum()
                stats['branch_pairs'] = depot.new_tensor(len(pair), dtype=torch.long)
    return torch.stack(losses).mean()
