import os
import random
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR

from models.MTLModel import MTLModel
from objectives import objective_env, rollout
from utils import get_env


def _cpu_state(model):
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}


def _save(checkpoint, path):
    tmp = path.with_suffix('.tmp')
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


class Trainer:
    """Parallel two-head EMNH meta-training and hierarchical preference adaptation."""
    def __init__(self, args, env_params, model_params, optimizer_params, trainer_params):
        self.args = args
        self.device = args.device
        self.output = Path(args.log_path)
        self.optimizer_params = optimizer_params['optimizer']
        self.problem = args.problem
        self.epoch = 0
        self.checkpoint = None
        if args.checkpoint:
            self.checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
            if self.checkpoint.get('method') != 'EMNH' or self.checkpoint.get('stage') != 'meta':
                raise ValueError('Supply an EMNH meta checkpoint for resume or fine-tuning.')
            self.problem = self.checkpoint['problem']
            model_params = self.checkpoint['model_params']
            env_params = self.checkpoint['env_params']
            self.epoch = self.checkpoint['epoch']

        self.model_params = dict(model_params, device=self.device)
        self.env_params = dict(env_params, device=self.device)
        self.envs = [objective_env(cls)(**self.env_params) for cls in get_env(self.problem)]
        self.model = MTLModel(**self.model_params).to(self.device)
        if self.checkpoint:
            self.model.load_state_dict(self.checkpoint['model_state_dict'])
        self.scheduler_params = optimizer_params['scheduler']

    def _data(self, env, count):
        return env.get_random_problems(count, self.env_params['problem_size'])

    @torch.no_grad()
    def _objective_scales(self, validation):
        """Balanced-policy costs estimated separately for each training variant."""
        self.model.eval()
        self.model.set_eval_type('argmax')
        scales = {}
        for env, data in zip(self.envs, validation):
            reward, _ = rollout(self.model, env, data, None)
            costs = -reward
            best = costs.sum(-1).argmin(1)
            scales[env.problem] = costs[torch.arange(len(best), device=self.device), best].mean(0)
        return scales

    def _step(self, env, data, weights, optimizer, heads=None):
        self.model.train()
        if heads is not None:
            # Group order is (preference, original instance, POMO start).
            data = tuple(torch.cat([value] * len(heads), dim=0) for value in data)
        reward, probabilities = rollout(self.model, env, data, heads)
        reward = reward.reshape(len(weights), -1, env.pomo_size, 2)
        score = (weights[:, None, None, :] * reward).sum(-1)
        advantage = score - score.mean(-1, keepdim=True)
        log_prob = torch.stack(probabilities, -1).log().sum(-1).reshape_as(score)
        loss = -(advantage * log_prob).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.detach()

    def run(self):
        if self.args.mode == 'finetune':
            if self.checkpoint is None:
                raise ValueError('--mode finetune requires --checkpoint from meta-training.')
            self._finetune_tree()
            return

        args = self.args
        if min(args.train_batch_size, args.inner_steps, args.train_episodes, args.model_save_interval) < 1:
            raise ValueError('Batch sizes, inner_steps, episodes and save interval must be positive.')
        meta_head = self.model.decoder.Wk_logit.weight
        heads = torch.nn.Parameter(meta_head.detach().repeat(2, 1, 1))
        optimizer = Adam([*self.model.parameters(), heads], **self.optimizer_params)
        scheduler = MultiStepLR(optimizer, **self.scheduler_params)
        # A small reproducible training-distribution validation batch, as in EMNH.
        validation = [self._data(env, args.train_batch_size) for env in self.envs]
        if self.checkpoint:
            optimizer.load_state_dict(self.checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(self.checkpoint['scheduler_state_dict'])
            random.setstate(self.checkpoint['python_rng'])
            torch.set_rng_state(self.checkpoint['torch_rng'])
            if self.device.type == 'cuda' and self.checkpoint['cuda_rng'] is not None:
                torch.cuda.set_rng_state(self.checkpoint['cuda_rng'], self.device)
            validation = [tuple(t.to(self.device) for t in data) for data in self.checkpoint['validation']]

        for epoch in range(self.epoch + 1, args.epochs + 1):
            seen = 0
            loss_sum = meta_head.new_zeros(())
            while seen < args.train_episodes:
                scales = self._objective_scales(validation)
                base = torch.distributions.Dirichlet(meta_head.new_ones(2)).sample()
                alpha = 1.0 - ((epoch - 1) + seen / args.train_episodes) / args.epochs
                with torch.no_grad():
                    heads.copy_(meta_head.expand_as(heads))
                for _ in range(args.inner_steps):
                    env = random.choice(self.envs)
                    scale = scales[env.problem]
                    mirrored = (base * scale).flip(0) / scale
                    weights = torch.stack((base, mirrored / mirrored.sum()))
                    size = min(args.train_batch_size, args.train_episodes - seen)
                    loss = self._step(env, self._data(env, size), weights, optimizer, heads)
                    loss_sum += size * loss
                    seen += size
                    if seen == args.train_episodes:
                        break
                with torch.no_grad():
                    meta_head.lerp_(heads.mean(0), alpha)
            scheduler.step()
            print(f'Epoch {epoch}/{args.epochs}, instances {seen}, loss {loss_sum.item() / seen:.6f}', flush=True)
            if epoch % args.model_save_interval == 0 or epoch == args.epochs:
                _save(dict(method='EMNH', stage='meta', epoch=epoch, problem=self.problem,
                           model_params=self.model_params, env_params=self.env_params,
                           model_state_dict=self.model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                           scheduler_state_dict=scheduler.state_dict(), python_rng=random.getstate(),
                           torch_rng=torch.get_rng_state(), validation=validation,
                           cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None),
                      self.output / f'epoch-{epoch}.pt')

    def _finetune_tree(self):
        args = self.args
        if args.preferences < 2 or args.hierarchy_depth < 0 or args.finetune_steps < 1 or args.train_batch_size < 1:
            raise ValueError('Need at least two preferences, nonnegative depth, and positive steps and batch size.')

        def support_set():
            # All policies at a level see the same support set. Cycle the six training
            # variants in shuffled order, so even short fine-tunes share exposure.
            order = list(self.envs)
            batches = []
            for step in range(args.finetune_steps):
                if step % len(order) == 0:
                    random.shuffle(order)
                env = order[step % len(order)]
                batches.append((env, self._data(env, args.train_batch_size)))
            return batches

        def adapt(parent, first_weight, batches):
            self.model.load_state_dict(parent)
            optimizer = Adam(self.model.parameters(), **self.optimizer_params)
            weights = self.model.decoder.Wk_logit.weight.new_tensor([[first_weight, 1 - first_weight]])
            for env, data in batches:
                self._step(env, data, weights, optimizer)
            return _cpu_state(self.model)

        parents = [_cpu_state(self.model)]
        for level in range(1, args.hierarchy_depth + 1):
            batches = support_set()
            count = 2 ** level
            parents = [adapt(parents[i // 2], (i + 0.5) / count, batches) for i in range(count)]
            print(f'Adapted {count} preference intervals at level {level}', flush=True)
        batches = support_set()
        policies = []
        for i in range(args.preferences):
            weight = i / (args.preferences - 1)
            parent_idx = min(i * len(parents) // (args.preferences - 1), len(parents) - 1)
            policies.append(adapt(parents[parent_idx], weight, batches))
        _save(dict(method='EMNH', stage='adapted', epoch=self.epoch, problem=self.problem,
                   model_params=self.model_params, env_params=self.env_params,
                   weights=torch.linspace(0, 1, args.preferences, device='cpu'), policies=policies),
              self.output / 'adapted.pt')
        print(f'Saved {len(policies)} preference policies to {self.output / "adapted.pt"}')
