"""PMOCO's published MOCVRP scoring and preference-conditioned POMO rollout."""

import torch


def route_objectives(depot_node_xy, selected_node_list, open_route=False, loc_scaler=None):
    index = selected_node_list[..., None].expand(-1, -1, -1, 2)
    xy = depot_node_xy[:, None].expand(-1, selected_node_list.size(1), -1, -1)
    ordered = xy.gather(2, index)
    edges = ((ordered - ordered.roll(-1, dims=2)) ** 2).sum(3).sqrt()
    if loc_scaler:
        edges = torch.round(edges * loc_scaler) / loc_scaler
    if open_route:
        edges = edges * (selected_node_list.roll(-1, dims=2) != 0)

    # PMOCO samples the cumulative distance AFTER the outgoing edge at each depot.
    # The position of this edge is intentional, including for the initial depot.
    at_depots = edges.cumsum(2).masked_fill(selected_node_list > 0, 0)
    ordered_depots = at_depots.sort(dim=2).values
    gaps = ordered_depots - ordered_depots.roll(1, dims=2)
    return torch.stack((edges.sum(2), gaps.clamp_min(0).amax(2)), dim=2)


def objective_env(env_class):
    """Keep the task's transitions and masks, replacing only its terminal cost."""
    class MultiObjectiveEnv(env_class):
        def _get_travel_distance(self):
            return route_objectives(self.depot_node_xy, self.selected_node_list,
                                    self.problem.startswith('O'), self.loc_scaler)
    return MultiObjectiveEnv


def tchebycheff(costs, preference):
    return (costs * preference).amax(dim=-1)


def rollout(model, env, data, preference, aug_factor=1):
    batch_size = data.size(0) if torch.is_tensor(data) else data[0].size(0)
    env.load_problems(batch_size, problems=data, aug_factor=aug_factor)
    reset_state, _, _ = env.reset()
    if preference is not None:
        model.decoder.assign(preference)
    model.pre_forward(reset_state)
    probabilities = []
    state, reward, done = env.pre_step()
    while not done:
        selected, prob = model(state)
        state, reward, done = env.step(selected)
        if model.training:
            probabilities.append(prob)
    return reward, probabilities
