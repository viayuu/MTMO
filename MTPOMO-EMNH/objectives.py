"""Distance objectives and batched POMO rollouts for multi-objective routing."""
import torch


def route_objectives(depot_node_xy, selected_node_list, open_route=False, loc_scaler=None):
    """Return (sum of route lengths, longest route) per instance and POMO start."""
    rows = torch.arange(depot_node_xy.size(0), device=depot_node_xy.device)[:, None, None]
    xy = depot_node_xy[rows, selected_node_list]
    destination = selected_node_list.roll(-1, dims=2)
    edges = (xy - xy.roll(-1, dims=2)).norm(dim=-1)
    if loc_scaler:
        edges = (edges * loc_scaler).round() / loc_scaler
    if open_route:
        edges = edges.masked_fill(destination == 0, 0)

    # End a vehicle's segment AFTER the incoming depot edge, even when its cost is zero.
    ends = edges.cumsum(2).masked_fill(destination != 0, 0).sort(dim=2).values
    longest = ends.diff(dim=2, prepend=torch.zeros_like(ends[..., :1])).amax(dim=2)
    return torch.stack((edges.sum(2), longest), dim=-1)


def objective_env(env_class):
    class MultiObjectiveEnv(env_class):
        def _get_travel_distance(self):
            return route_objectives(self.depot_node_xy, self.selected_node_list,
                                    self.problem.startswith('O'), self.loc_scaler)
    return MultiObjectiveEnv


def rollout(model, env, data, preference, augmentation=1):
    env.load_problems(data[0].size(0), problems=data, aug_factor=augmentation)
    reset_state, _, _ = env.reset()
    model.pre_forward(reset_state, preference)
    state, reward, done = env.pre_step()
    probabilities = []
    while not done:
        node, prob = model(state)
        state, reward, done = env.step(node)
        if model.training:
            probabilities.append(prob)
    return reward, probabilities


def pack_candidates(costs, routes, batch_size):
    """Group augmentation-major POMO outputs by the original instance."""
    def pack(values):
        return values.reshape(-1, batch_size, *values.shape[1:]).transpose(0, 1).flatten(1, 2)
    return pack(costs), pack(routes)
