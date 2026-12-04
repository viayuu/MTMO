"""Table 7: batch several Bi-CVRP50 preferences in the same WE-CA forward pass."""
import argparse
import json
import time
from pathlib import Path

import torch

from evaluate import official
from variants import CVRPModel, POMO
from MOCVRPEnv import CVRPEnv


def solve_group(model, env, problems, prefs):
    """Return (instance, preference, objective) for one preference group, without augmentation."""
    batch = len(problems[0])
    weights = prefs.repeat_interleave(batch, dim=0)
    depot, nodes, demand = (x.repeat((len(prefs),) + (1,) * (x.ndim - 1)) for x in problems)
    env.load_problems(len(weights), problems=(depot, nodes, demand))
    env.reset()

    # The official encoder repeats one weight over the whole batch. Here each
    # packed row gets its own weight token; the trained layers and decoder are shared.
    enc = model.encoder
    tokens = torch.cat((enc.embedding_depot(depot),
                        enc.embedding_node(torch.cat((nodes, demand[..., None]), dim=2)),
                        enc.embedding_pref(weights)[:, None, :]), dim=1)
    for layer in enc.layers:
        tokens = layer(tokens)
    model.encoded_nodes = tokens
    model.decoder.set_kv(tokens)
    state, _, done = env.pre_step()
    while not done:
        selected, _ = model(state)
        state, reward, done = env.step(selected)
    best = (reward * weights[:, None, :]).sum(dim=2).argmax(dim=1)
    costs = -reward[torch.arange(len(weights), device=weights.device), best]
    return costs.reshape(len(prefs), batch, 2).transpose(0, 1)


@torch.inference_mode()
def measure_parallel(checkpoint, device='cuda:0', preference_batch=4):
    """Run the 200 author instances and 101 weights on a single device, measuring decode time."""
    if preference_batch < 1:
        raise ValueError('preference_batch must be positive')
    device = torch.device(device)
    with torch.serialization.safe_globals([set]):
        saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    data = torch.load(POMO / 'data/testdata_cvrp_size50.pt', weights_only=True, map_location='cpu')
    with torch.device(device):
        model = CVRPModel(**official.model_params)
        model.load_state_dict(saved['model_state_dict'])
        model.eval()
        env = CVRPEnv(**official.env_params)
        xy = data['node_data'].to(device)
        problems = (xy[:, :1], xy[:, 1:], data['demand_data'].squeeze(-1).to(device))
        weights = torch.tensor([[1 - i/100, i/100] for i in range(101)], dtype=torch.float32)
        weights /= weights.sum(dim=1, keepdim=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        front = torch.cat([solve_group(model, env, problems, p) for p in weights.split(preference_batch)], dim=1)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

    # Exact rectangle sweep for Table 8's 2D HV, outside the timed region.
    ref = front.new_tensor([45., 4.], dtype=torch.float64)
    front = torch.minimum(front.double(), ref)
    x, order = front[:, :, 0].sort(dim=1)
    y = front[:, :, 1].gather(1, order).cummin(dim=1).values
    widths = torch.diff(x, dim=1, append=ref[0].expand(len(x), 1))
    hv = (widths * (ref[1] - y)).sum(dim=1).mean() / ref.prod()
    return dict(seconds=elapsed, normalized_hv=hv.item(), instances=len(x), preferences=len(weights),
                preference_batch=preference_batch, instance_batch=len(x), pomo_starts=env.pomo_size,
                augmentation=1, device=str(device),
                hardware=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=POMO / 'result/train_cvrp_n50/checkpoint_mocvrp-200.pt')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--preference-batch', type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(measure_parallel(args.checkpoint, args.device, args.preference_batch), indent=2))
