"""Train one of the three PMOCO CVRP20 endpoint-comparison policies."""
import argparse
import logging
import sys
import time
from pathlib import Path

import torch

from pmoco_endpoint_model import OfficialModel, TaskModel

ROOT = Path(__file__).resolve().parents[1]
CVRP = ROOT / 'PMOCO-PO/MOCVRP'
sys.path[:0] = [str(CVRP / 'POMO'), str(CVRP)]
from MOCVRPEnv import CVRPEnv
from MOCVRProblemDef import get_random_problems
from MOCVRPTester import CVRPTester


def preference(variant, generator):
    # The two uniforms reproduce PMOCO's continuous preference distribution.
    u = torch.rand(3, device='cpu', generator=generator)
    if variant != 'original':
        if u[2] < .25:
            return torch.tensor([1., 0.]), 'D'
        if u[2] < .5:
            return torch.tensor([0., 1.]), 'M'
    pref = u[:2] / u[:2].sum()
    return pref.cuda(), 'DM'


class Trainer:
    def __init__(self, args):
        self.variant = args.variant
        # Initialize shared layers on CPU so 3090 and 4090 start with identical weights.
        torch.manual_seed(args.seed)
        self.model_params = dict(embedding_dim=128, sqrt_embedding_dim=128 ** .5,
                                 encoder_layer_num=6, qkv_dim=16, head_num=8,
                                 logit_clipping=10, ff_hidden_dim=512, eval_type='argmax')
        cls = TaskModel if self.variant == 'task' else OfficialModel
        self.model = cls(**self.model_params).cuda()
        torch.set_default_tensor_type('torch.cuda.FloatTensor')  # PMOCO environment factories
        self.env = CVRPEnv(problem_size=20, pomo_size=20)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4, weight_decay=1e-6)
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, [180], gamma=.1)
        # Separate model initialization, graph generation, preference and action sampling.
        torch.random.default_generator.manual_seed(args.seed + 1)
        self.pref_rng = torch.Generator(device='cpu').manual_seed(args.seed + 2)
        torch.cuda.manual_seed(args.seed + 3)

    def train_batch(self, batch_size):
        # All variants see exactly the same PMOCO graphs even when trajectories have different lengths.
        with torch.device('cpu'):
            problems = get_random_problems(batch_size, 20)
        CVRPTester._load_batch(self, *(x.cuda() for x in problems))
        pref, task = preference(self.variant, self.pref_rng)
        if self.variant == 'task':
            self.model.set_task(task)
        state, _, _ = self.env.reset()
        self.model.decoder.assign(pref)
        self.model.pre_forward(state)
        state, reward, done = self.env.pre_step()
        probs = []
        while not done:
            selected, prob = self.model(state)
            state, reward, done = self.env.step(selected)
            probs.append(prob)
        # reward is (-D, -M) for every completed POMO candidate, including the return edges.
        weighted_reward = (reward * pref).sum(dim=2)
        advantage = weighted_reward - weighted_reward.mean(dim=1, keepdim=True)
        log_prob = torch.stack(probs, dim=2).log().sum(dim=2)
        loss = -(advantage * log_prob).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        best = weighted_reward.argmax(dim=1)
        costs = -reward[torch.arange(batch_size), best].mean(dim=0)
        return torch.cat((costs, loss.detach().reshape(1))).cpu()

    def run(self, args):
        history = {key: [] for key in ('train_score_obj1', 'train_score_obj2', 'train_loss')}
        start_epoch = 1
        if args.resume:
            saved = torch.load(args.resume, map_location='cpu', weights_only=True)
            if saved['variant'] != self.variant:
                raise ValueError(f"Checkpoint belongs to {saved['variant']}, requested {self.variant}")
            args.seed = saved['seed']
            self.model.load_state_dict(saved['model_state_dict'])
            self.optimizer.load_state_dict(saved['optimizer_state_dict'])
            self.scheduler.load_state_dict(saved['scheduler_state_dict'])
            history = saved['result_log'][1]
            torch.set_rng_state(saved['graph_rng'])
            self.pref_rng.set_state(saved['preference_rng'])
            torch.cuda.set_rng_state(saved['action_rng'])
            start_epoch = saved['epoch'] + 1
            logging.info('Resuming seed=%d from %s at epoch %d', args.seed, args.resume, start_epoch)
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.monotonic()
            self.scheduler.step()  # Match the order of the official PMOCO trainer.
            totals = torch.zeros(3, device='cpu', dtype=torch.float64)
            for start in range(0, args.train_episodes, 64):
                batch = min(64, args.train_episodes - start)
                totals += batch * self.train_batch(batch)
                seen = start + batch
                if (epoch == 1 and start < 640) or seen == args.train_episodes:
                    logging.info('Epoch %d train %d/%d  D %.6f  M %.6f  loss %.6f',
                                 epoch, seen, args.train_episodes, *(totals / seen).tolist())
            for key, value in zip(history, totals.tolist()):
                history[key].append([epoch, value / args.train_episodes])
            logging.info('Epoch %d/%d complete in %.1fs', epoch, args.epochs, time.monotonic() - started)
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                path = args.output / f'checkpoint_mocvrp-{epoch}.pt'
                tmp = path.with_suffix('.pt.tmp')
                torch.save(dict(epoch=epoch, variant=self.variant, seed=args.seed,
                                model_params=self.model_params, model_state_dict=self.model.state_dict(),
                                optimizer_state_dict=self.optimizer.state_dict(),
                                scheduler_state_dict=self.scheduler.state_dict(),
                                graph_rng=torch.get_rng_state(), preference_rng=self.pref_rng.get_state(),
                                action_rng=torch.cuda.get_rng_state(),
                                result_log=(list(history), history)), tmp)
                tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('original', 'boundary', 'task'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Continue from an epoch checkpoint of this variant')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--train-episodes', type=int, default=100000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[
        logging.FileHandler(args.output / 'run_log'), logging.StreamHandler()])
    logging.info('variant=%s seed=%d N=20 POMO=20 K=1 B=64 epochs=%d episodes/epoch=%d device=%s',
                 args.variant, args.seed, args.epochs, args.train_episodes, torch.cuda.get_device_name(0))
    Trainer(args).run(args)


if __name__ == '__main__':
    main()
