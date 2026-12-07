"""Endpoint PO on pairs of POMO routes that trade distance for makespan."""
import torch
import torch.nn.functional as F

from variants import action_probs


def replay_endpoint_loss(model, env, actions, costs, objective, beta, stats=None):
    """Teacher-force the sampled routes at endpoint 0 (D) or 1 (M)."""
    pref = costs.new_zeros(2)
    pref[objective] = 1
    reset, _, _ = env.reset()
    model.pre_forward(reset, pref)
    state, _, _ = env.pre_step()
    log_prob = torch.zeros_like(state.load)
    for action in actions.unbind(-1):
        if state.selected_count >= 2:  # WE-CA forces the depot and the POMO start.
            probs = action_probs(model, state)
            chosen = probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
            log_prob = log_prob + chosen.masked_fill(state.finished, 1.).log()
        state, _, _ = env.step(action)

    # Each conflicting unordered pair appears once, with the endpoint winner first.
    diff = costs[:, :, None, :] - costs[:, None, :, :]
    wins = (diff[..., objective] < -1e-5) & (diff[..., 1 - objective] > 1e-5)
    delta = log_prob[:, :, None] - log_prob[:, None, :]
    pair_loss = -F.logsigmoid(beta * delta)
    counts = wins.sum((1, 2))
    loss = ((wins * pair_loss).sum((1, 2)) / counts.clamp_min(1)).mean()
    if stats is not None:
        stats[('aux_D_loss', 'aux_M_loss')[objective]] = loss.detach()
        if objective == 0:  # The same unordered pairs are replayed at both endpoints.
            stats['replay_conflict_pairs'] = counts.sum()
            stats['replay_conflict_graphs'] = counts.count_nonzero()
    return loss
