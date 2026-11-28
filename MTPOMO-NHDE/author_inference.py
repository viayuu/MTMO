"""NHDE Table 1 inference with the author's efficient (local) MPO update."""
import torch
import torch.nn.functional as F

from nhde import empty_archive, reference_for, rollout, update_archive
from objectives import pack_candidates


def _gather(archive, indices):
    return tuple(x.gather(1, indices[..., None].expand(-1, -1, x.size(-1))) for x in archive)


@torch.no_grad()
def paper_solutions(policy, env, data, preferences, augmentation):
    """Return each instance's final nondominated objective vectors and actual routes."""
    model, config = policy
    model.eval()
    model.set_eval_type('argmax')
    batch = data[0].size(0)
    env.load_problems(batch, problems=data, aug_factor=augmentation)
    reference = data[0].new_tensor(reference_for(env.problem, env.problem_size, config['references']))
    empty = empty_archive(data[0], batch)
    archive = empty

    # The original N=100 tester shuffles once before batching, without specifying a seed.
    gen = torch.Generator(device='cpu').manual_seed(config.get('order_seed', 2023))
    order = torch.randperm(len(preferences), generator=gen, device='cpu').to(preferences.device)
    for step, weight in enumerate(preferences[order]):
        near, rest = archive, None
        if archive[0].size(1) > config['neighbors']:
            scores = (archive[0] * weight).sum(-1).masked_fill(~archive[0].isfinite().all(-1), float('inf'))
            indices = scores.topk(config['neighbors'], largest=False).indices
            near = _gather(archive, indices)
            remaining = torch.ones_like(scores, dtype=torch.bool).scatter_(1, indices, False)
            rest = tuple(x[remaining].reshape(batch, -1, x.size(-1)) for x in archive)

        front = torch.cat((reference.expand(batch, 1, 2), near[0]), dim=1)
        valid = front.isfinite().all(-1)
        mask = front.new_zeros(valid.shape).masked_fill(~valid, float('-inf'))
        front = torch.where(valid[..., None], front, reference)
        w = step / max(1, len(order) - 1)
        control = torch.cat((weight, weight.new_tensor([1 - w, w])))
        costs, routes, _ = rollout(model, env, control, front.repeat(augmentation, 1, 1),
                                   mask.repeat(augmentation, 1))
        costs, routes = pack_candidates(costs, routes, batch)
        if costs.size(1) > config['candidate_limit']:
            indices = (costs * weight).sum(-1).topk(config['candidate_limit'], largest=False).indices
            costs, routes = _gather((costs, routes), indices)

        # The reference is an attention token. A saved objective must correspond to a vehicle route.
        updated, tours = update_archive(near, costs, routes)
        if rest is not None:
            updated = torch.cat((updated, rest[0]), dim=1)
            tours = torch.cat((tours, F.pad(rest[1], (0, tours.size(2) - rest[1].size(2)))), dim=1)
        archive = updated, tours

    # The published tester does one global update_EP before computing per-instance HV and |NDS|.
    return update_archive(empty, *archive)
