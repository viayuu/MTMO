"""Train one PMSA policy on all seven subsets of the three CVRP objectives."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .env import CVRPEnv, random_problems
from .evaluate import DISTANCE_REFERENCES, mean_hv, preference_grid, solve_preferences
from .model import CVRPModel
from .preferences import TASKS, PreferenceSampler


def preference_loss(cost, log_prob):
    # PoMtVRS: compare all strictly ordered POMO trajectories for the same graph/preference.
    wins = cost[:, :, None] < cost[:, None, :]
    delta = log_prob[:, :, None] - log_prob[:, None, :]
    return -(wins * F.logsigmoid(0.03 * delta)).mean()


def train_batch(model, optimizer, xy, demand, directions, scales, pomo_size):
    model.train()
    optimizer.zero_grad()
    batch_loss = xy.new_zeros(())
    for _, direction in directions:
        pref = torch.as_tensor(direction, device=xy.device, dtype=xy.dtype)
        env = CVRPEnv(xy, demand, pomo_size)
        model.pre_forward(env, pref)
        log_prob = xy.new_zeros((len(xy), env.pomo_size))
        costs = None
        while costs is None:
            selected, prob = model(env)
            log_prob = log_prob + prob.log()
            costs = env.step(selected)
        loss = preference_loss((costs * (pref / scales)).sum(dim=-1), log_prob)
        # Accumulate K gradients, keeping just one preference-conditioned PMSA graph live.
        (loss / len(directions)).backward()
        batch_loss += loss.detach()
    optimizer.step()
    return batch_loss.item() / len(directions)


def validation_feedback(model, problems, sampler, scales, reference, batch_size, best_hv):
    # Small fixed development set. The full published test set is reserved for evaluate.py.
    grids = [preference_grid(task, 4, 4) for task in TASKS]
    directions, inverse = torch.unique(torch.cat(grids), dim=0, return_inverse=True)
    model.eval()
    candidates = solve_preferences(model, *problems, directions, scales, batch_size, 1)
    results, gaps = {}, {}
    for (task, indices), group in zip(TASKS.items(), inverse.split([len(g) for g in grids])):
        current = mean_hv(candidates[:, group.numpy()], indices, reference)
        # The pooled solutions give a feasible target even without a specialist checkpoint.
        best_hv[task] = max(best_hv.get(task, 0.), mean_hv(candidates, indices, reference))
        gaps[task] = (best_hv[task] - current) / best_hv[task] if best_hv[task] else 0.
        results[task] = current
    sampler.update(gaps, candidates, scales)
    return results


def rng_state(device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(numpy=[name, keys.tolist(), pos, gaussian, cached], cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_rng(state, device):
    name, keys, pos, gaussian, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state['cpu'])
    if device.type == 'cuda' and state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'], device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, help='Total epochs, including resumed epochs (default 200)')
    parser.add_argument('--episodes', type=int, default=100000, help='Distinct training graphs per epoch')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--min-size', type=int, default=20)
    parser.add_argument('--max-size', type=int, default=100)
    parser.add_argument('--k', type=int, default=7, help='Preferences decoded on each graph per update')
    parser.add_argument('--pomo-size', type=int, help='Default: all customer starting points')
    parser.add_argument('--objective-scales', type=float, nargs=3, default=[1., 1., 1.],
                        metavar=('D', 'M', 'V'), help='Positive WS scales; defaults preserve raw PMSA costs')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--validation-interval', type=int, default=4)
    parser.add_argument('--validation-instances', type=int, default=16)
    parser.add_argument('--save-interval', type=int, default=4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, help='Run directory (default: runs/pmsa-cvrp)')
    parser.add_argument('--resume', type=Path, help='Resume an epoch checkpoint with its training settings')
    args = parser.parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    output = args.output or (args.resume.parent if ckpt else Path('runs/pmsa-cvrp'))
    config = {key: val for key, val in vars(args).items()
              if key not in ('epochs', 'resume', 'output', 'device')}
    if ckpt:
        config = ckpt['train_config']
    epochs = args.epochs if args.epochs is not None else (ckpt['planned_epochs'] if ckpt else 200)
    args = argparse.Namespace(**config)
    if not 2 <= args.min_size <= args.max_size <= 100:
        parser.error('Training sizes must satisfy 2 <= min-size <= max-size <= 100')
    if args.pomo_size is not None and not 2 <= args.pomo_size <= args.min_size:
        parser.error('POMO size must be between 2 and min-size')
    if min(epochs, args.episodes, args.batch_size, args.k, args.save_interval,
           args.validation_interval, args.validation_instances) < 1:
        parser.error('Training budgets and intervals must be positive')
    if not np.isfinite(args.objective_scales).all() or min(args.objective_scales) <= 0:
        parser.error('All objective scales must be finite and positive')
    output.mkdir(parents=True, exist_ok=True)
    if not ckpt and any(output.glob('epoch-*.pt')):
        parser.error(f'{output} already has checkpoints; use --resume or choose another output directory')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed + 1)
        validation = random_problems(args.validation_instances, args.max_size, 'cpu')
    size = args.max_size
    reference = [DISTANCE_REFERENCES.get(size, 2. * size + 2), 4., size + 1.]
    model = CVRPModel(**(ckpt['model_params'] if ckpt else {})).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)
    # Upstream steps at the start of epoch 180; here step after epoch 179.
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[179], gamma=0.1)
    sampler = PreferenceSampler()
    start_epoch, best_hv = 1, {}
    if ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        sampler.load_state_dict(ckpt['sampler'])
        restore_rng(ckpt['rng'], device)
        start_epoch, best_hv = ckpt['epoch'] + 1, ckpt['best_validation_hv']
    if start_epoch > epochs:
        parser.error('Requested total epochs are already complete in this checkpoint')
    scales = torch.tensor(args.objective_scales, device=device)
    print(f'PMSA CVRP | {device} | N={args.min_size}..{size} | K={args.k} | output={output}', flush=True)
    for epoch in range(start_epoch, epochs + 1):
        counts, total_loss = Counter(), 0.
        for offset in range(0, args.episodes, args.batch_size):
            n = int(torch.randint(args.min_size, size + 1, ()).item())
            batch = min(args.batch_size, args.episodes - offset)
            xy, demand = random_problems(batch, n, device)
            directions = sampler.sample(args.k)
            loss = train_batch(model, optimizer, xy, demand, directions, scales, args.pomo_size)
            counts.update(name for name, _ in directions)
            total_loss += batch * loss
            if epoch == start_epoch and offset < 3 * args.batch_size:
                print(f'epoch={epoch} graphs={offset + batch}/{args.episodes} N={n} loss={loss:.5f}', flush=True)
        scheduler.step()
        print(f'epoch={epoch} loss={total_loss / args.episodes:.5f} task_draws={dict(counts)}', flush=True)
        hv = None
        if epoch == 1 or epoch % args.validation_interval == 0 or epoch == epochs:
            hv = validation_feedback(model, validation, sampler, args.objective_scales, reference,
                                     min(args.validation_instances, args.batch_size), best_hv)
            print('validation HV  ' + '  '.join(f'{key}={val:.3%}' for key, val in hv.items()), flush=True)
        if epoch == 1 or epoch % args.save_interval == 0 or epoch == epochs:
            state = dict(epoch=epoch, planned_epochs=epochs, train_config=config, model_params=model.model_params,
                         objective_scales=args.objective_scales, model_state_dict=model.state_dict(),
                         optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                         sampler=sampler.state_dict(), validation_hv=hv, best_validation_hv=best_hv,
                         rng=rng_state(device))
            path = output / f'epoch-{epoch:04d}.pt'
            tmp = path.with_suffix('.tmp')
            torch.save(state, tmp)
            tmp.replace(path)


if __name__ == '__main__':
    main()
