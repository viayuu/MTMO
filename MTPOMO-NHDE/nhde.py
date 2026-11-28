"""Two-objective NHDE front, indicator reward, and MTPOMO rollout."""
import torch
import torch.nn.functional as F

from objectives import pack_candidates


def reference_for(task, size, overrides):
    key = f'{task}{size}'
    if key in overrides:
        return overrides[key]
    # Author CVRP references. For new VRPs use the same total-distance scale;
    # both the route limit and the time-window horizon in MTPOMO equal 3.
    total = {20: 30., 50: 45., 100: 80.}.get(size, max(30., 0.8 * size))
    longest = 3.1 if 'L' in task or 'TW' in task else 4.
    return [total, longest]


def empty_archive(template, batch_size):
    return (template.new_empty(batch_size, 0, 2),
            torch.empty((batch_size, 0, 0), dtype=torch.long, device=template.device))


def update_archive(archive, costs, routes):
    """Sort by (cost1, cost2); a new strict low in cost2 is nondominated."""
    old_costs, old_routes = archive
    route_length = max(routes.size(2), old_routes.size(2))
    costs = torch.cat((old_costs, costs), dim=1)
    routes = torch.cat((F.pad(old_routes, (0, route_length - old_routes.size(2))),
                        F.pad(routes, (0, route_length - routes.size(2)))), dim=1)
    by_second = costs[..., 1].argsort(dim=1, stable=True)
    by_first = costs[..., 0].gather(1, by_second).argsort(dim=1, stable=True)
    order = by_second.gather(1, by_first)
    ordered_costs = costs.gather(1, order[..., None].expand(-1, -1, 2))
    second = ordered_costs[..., 1]
    prev_min = F.pad(second.cummin(dim=1).values[:, :-1], (1, 0), value=float('inf'))
    keep = second < prev_min
    width = int(keep.sum(dim=1).max().item())
    # Pack ragged fronts along the second dimension, preserving their order.
    slots = (~keep).long().argsort(dim=1, stable=True)[:, :width]
    valid = keep.gather(1, slots)
    selected = order.gather(1, slots)
    front = costs.gather(1, selected[..., None].expand(-1, -1, 2))
    tours = routes.gather(1, selected[..., None].expand(-1, -1, route_length))
    return front.masked_fill(~valid[..., None], float('inf')), tours.masked_fill(~valid[..., None], 0)


def select_front(costs, preference, reference, neighbors):
    """Reference token plus up to K neighboring non-dominated objective vectors."""
    batch = costs.size(0)
    scores = (costs * preference).sum(dim=-1).masked_fill(~costs.isfinite().all(-1), float('inf'))
    index = scores.topk(min(neighbors, costs.size(1)), largest=False).indices
    selected = costs.gather(1, index[..., None].expand(-1, -1, 2))
    points = torch.cat((reference.expand(batch, 1, 2), selected), dim=1)
    valid = points.isfinite().all(-1)
    mask = torch.zeros_like(points[..., 0]).masked_fill(~valid, float('-inf'))
    return torch.where(valid[..., None], points, reference), mask


def candidate_hv(front, costs, reference):
    """Normalized HV of the selected front plus each individual POMO candidate."""
    n = costs.size(1)
    points = torch.cat((front[:, None].expand(-1, n, -1, -1), costs.unsqueeze(2)), dim=2)
    points = torch.minimum(points, reference)
    x, indices = points[..., 0].sort(dim=2)
    y = points[..., 1].gather(2, indices).cummin(dim=2).values
    end = reference[0].expand(*x.shape[:2], 1)
    width = torch.cat((x[:, :, 1:], end), dim=2) - x
    return (width * (reference[1] - y)).sum(dim=2) / reference.prod()


def rollout(model, env, control, front, front_mask):
    reset_state, _, _ = env.reset()
    model.pre_forward(reset_state, control, front, front_mask)
    state, reward, done = env.pre_step()
    probabilities = []
    while not done:
        chosen, prob = model(state)
        state, reward, done = env.step(chosen)
        if model.training:
            probabilities.append(prob)
    return -reward, env.selected_node_list, probabilities


@torch.no_grad()
def search(model, env, data, preferences, augmentation, config):
    """Native NHDE test: shuffled preferences, rising diversity weight, MPO archive."""
    model.eval()
    model.set_eval_type('argmax')
    batch_size = data[0].size(0)
    env.load_problems(batch_size, problems=data, aug_factor=augmentation)
    reference = data[0].new_tensor(reference_for(env.problem, env.problem_size, config['references']))
    archive = empty_archive(data[0], batch_size)
    # Draw once from the same seed for every batch, so the search order does not
    # depend on how test instances are split across calls or accelerators.
    generator = torch.Generator(device='cpu').manual_seed(config.get('order_seed', 2023))
    order = torch.randperm(len(preferences), generator=generator, device='cpu').to(preferences.device)
    for st, preference in enumerate(preferences[order]):
        hv_weight = st / max(len(preferences) - 1, 1)
        control = torch.cat((preference, preference.new_tensor([1 - hv_weight, hv_weight])))
        front, mask = select_front(archive[0], preference, reference, config['neighbors'])
        costs, routes, _ = rollout(model, env, control, front.repeat(augmentation, 1, 1),
                                   mask.repeat(augmentation, 1))
        costs, routes = pack_candidates(costs, routes, batch_size)
        if costs.size(1) > config['candidate_limit']:
            indices = (costs * preference).sum(-1).topk(config['candidate_limit'], largest=False).indices
            costs = costs.gather(1, indices[..., None].expand(-1, -1, 2))
            routes = routes.gather(1, indices[..., None].expand(-1, -1, routes.size(2)))
        archive = update_archive(archive, costs, routes)
    return archive
