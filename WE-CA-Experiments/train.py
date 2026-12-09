"""Train one fixed-size WE-CA variant on Bi-CVRP50."""
import argparse
import logging
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sampler import PreferenceSampler
from variants import DECODERS, ENCODERS, make_env, make_model  # also registers the official CVRP50 module paths
from endpoint_replay import replay_endpoint_loss
from branch_supervision import branch_loss
from training_diagnostics import TrainingDiagnostics, grad_norm
from MOCVRProblemDef import get_random_problems
from MOCVRPTrainer import CVRPTrainer
from utils.utils import LogData, create_logger

# Read the author's actual fixed-size defaults. Its script changes cwd on import.
cwd = os.getcwd()
import train_mocvrp_n50 as official
os.chdir(cwd)

PO_DEFAULTS = dict(encoder='original', decoder='original', supervision='none', aux_weight=1., aux_beta=.03,
                   omit='none', endpoint_sampling=False)


def rollout(model, env, pref, fork_steps=None):
    state, _, _ = env.reset()
    model.pre_forward(state, pref)
    state, _, done = env.pre_step()
    probs = []
    while not done:
        if fork_steps is not None and state.selected_count >= 2:
            fork_steps.append(state.ninf_mask.isfinite().sum(-1) > 1)
        selected, prob = model(state)
        state, reward, done = env.step(selected)
        if model.training:
            probs.append(prob)
    log_prob = torch.stack(probs, dim=-1).log().sum(dim=-1) if probs else None
    return -reward, log_prob


def preference_loss(cost, log_prob, *, objectives=None, stats=None):
    # The previous PMOCO-PO objective: every strict pair, with the full P x P denominator.
    wins = cost[:, :, None] < cost[:, None, :]
    delta = log_prob.unsqueeze(2) - log_prob.unsqueeze(1)
    if objectives is not None:
        d, m = (objectives.unsqueeze(2) - objectives.unsqueeze(1)).unbind(-1)
        conflict = ((d > 1e-5) & (m < -1e-5)) | ((d < -1e-5) & (m > 1e-5))
        # Same route scores, with or without gradients to the two residual heads.
        full, trunk_only = delta.unbind(-1)
        delta = torch.where(conflict, full, trunk_only)
        if stats is not None:
            stats['strict_pairs'] = wins.sum()
            stats['conflict_pairs'] = (conflict & wins).sum()
    return -(wins * F.logsigmoid(0.03 * delta)).mean()


class Trainer(CVRPTrainer):
    def __init__(self, args, checkpoint=None):
        self.variant = args.variant
        self.device = args.device
        self.output = args.output
        if args.resume and checkpoint is None:
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        previous = {**PO_DEFAULTS, **(checkpoint or {}).get('po_options', {})}
        self.po_options = getattr(args, 'po_options', previous)
        self.omit = self.po_options.get('omit', 'none')
        decoder = self.po_options['decoder']
        self.logger = logging.getLogger('trainer')
        self.result_log = LogData()
        self.trainer_params = dict(official.trainer_params, epochs=args.epochs,
                                   train_batch_size=args.batch_size, train_episodes=args.episodes)
        # The official environment and POMO start-node factories use the default device.
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)
            torch.set_default_tensor_type(torch.cuda.FloatTensor)
        else:
            torch.set_default_tensor_type(torch.FloatTensor)
        if args.seed is not None:
            torch.manual_seed(args.seed)
        self.model = make_model(self.variant, decoder=decoder, encoder=self.po_options.get('encoder', 'original'),
                                omit_adapter=self.omit == 'adapter', **official.model_params)
        self.env = make_env(decoder, **official.env_params)
        if self.variant != 'task':
            self.graph_rng = torch.Generator(device='cpu')
            self.graph_rng.manual_seed((torch.initial_seed() + 1) % (2**64))
        self.sampler = None
        if self.variant == 'task' or self.omit == 'sampling':
            if args.seed is not None:
                np.random.seed(args.seed % (2**32))
        else:
            self.sampler = PreferenceSampler(self.variant, seed=args.seed,
                                            endpoint_sampling=self.po_options.get('endpoint_sampling', False))
        self.adaptive_sampling = self.variant == 'po' and self.sampler is not None
        self.optimizer = torch.optim.Adam(self.model.parameters(), **official.optimizer_params['optimizer'])
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, **official.optimizer_params['scheduler'])
        self.start_epoch = 1
        interval = getattr(args, 'diagnostic_interval', 50)
        self.diagnostics = (TrainingDiagnostics(self.output / 'diagnostics.jsonl', interval, self.device,
                                               checkpoint['epoch'] if checkpoint else 0)
                            if self.variant == 'po' and interval else None)
        if self.adaptive_sampling:
            # A separate set of eight graphs locates preference switches; training/official test data stay disjoint.
            self.dev_env = make_env(decoder, **official.env_params)
            devices = [self.device.index] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(7283)
                if devices:
                    torch.cuda.manual_seed(7283)
                self.dev_env.load_problems(8)
        if checkpoint is not None:
            self.restore(checkpoint)
        elif self.adaptive_sampling:
            self.refresh_sampler()

    def _train_one_batch(self, batch_size):
        if self.variant == 'task':
            # Use the author's graph generation, Dirichlet draw, rollout and POMO update verbatim.
            return super()._train_one_batch(batch_size)
        diag = self.diagnostics
        stats = {} if diag is not None else None
        sample_grads = diag is not None and diag.start_batch()
        self.model.train()
        # The two custom samplers share a reproducible stream of online WE-CA graphs.
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.set_rng_state(self.graph_rng.get_state())
            problems = get_random_problems(batch_size, self.env.problem_size)
            self.graph_rng.set_state(torch.get_rng_state())
        self.env.load_problems(batch_size, problems=tuple(x.to(self.device) for x in problems))
        if self.sampler is None:
            weights = np.random.dirichlet((1, 1), None)  # WE-CA draws one preference per batch.
        else:
            t, = self.sampler.sample(1)
            weights = [t, 1 - t]
        pref = torch.tensor(weights, dtype=torch.float32, device=self.device)
        supervision = self.po_options['supervision'] if self.po_options['aux_weight'] else 'none'
        fork_steps = [] if supervision == 'branch' else None
        costs, log_prob = rollout(self.model, self.env, pref, fork_steps)
        weighted = (costs * pref).sum(dim=-1)
        if self.variant == 'po' and self.omit != 'po':
            objectives = costs if self.po_options['decoder'] == 'conflict' else None
            loss = preference_loss(weighted, log_prob, objectives=objectives, stats=stats)
        else:
            reward = -weighted
            loss = -((reward - reward.mean(dim=1, keepdim=True)) * log_prob).mean()
        self.optimizer.zero_grad()
        loss.backward()
        total_loss = loss.detach()
        if diag is not None:
            stats['main_loss'] = loss.detach()
        if sample_grads:
            stats['main_grad_norm'] = grad_norm(p.grad for p in self.model.parameters())
            if supervision != 'none':
                main_grads = [p.grad.clone() if p.grad is not None else None for p in self.model.parameters()]
        if supervision != 'none':
            # Accumulate the auxiliary gradients after freeing the main rollout graph.
            actions = self.env.selected_node_list
            beta = self.po_options['aux_beta']
            weight = self.po_options['aux_weight']
            if supervision == 'replay':
                for objective in (0, 1):
                    aux = replay_endpoint_loss(self.model, self.env, actions, costs, objective, beta, stats)
                    aux = aux * (weight / 2)
                    aux.backward()
                    total_loss = total_loss + aux.detach()
            else:
                aux = weight * branch_loss(self.model, self.env, actions, beta, fork_steps, stats)
                aux.backward()
                total_loss = total_loss + aux.detach()
        if sample_grads:
            stats['weighted_aux_grad_norm'] = (grad_norm(p.grad if main is None else p.grad - main
                                                        for p, main in zip(self.model.parameters(), main_grads)
                                                        if p.grad is not None)
                                               if supervision != 'none' else total_loss.new_zeros(()))
        self.optimizer.step()
        best = costs[torch.arange(batch_size), weighted.argmin(dim=1)].mean(dim=0)
        if diag is not None:
            diag.record(batch_size, stats)
        return best[0].item(), best[1].item(), total_loss.item()

    @torch.no_grad()
    def refresh_sampler(self):
        self.model.eval()
        candidates = []
        for t in (0., .25, .5, .75, 1.):
            pref = torch.tensor([t, 1 - t], dtype=torch.float32, device=self.device)
            costs, _ = rollout(self.model, self.dev_env, pref)
            candidates.append(costs)
        self.sampler.update(torch.cat(candidates, dim=1).cpu().numpy())
        if not self.sampler.regions:
            self.logger.info('No observed switch; the adaptive slot uses the full preference interval.')

    def save(self, epoch):
        path = self.output / f'checkpoint_mocvrp-{epoch}.pt'
        keys, values = self.result_log.get_raw_data()
        state = dict(epoch=epoch, variant=self.variant, model_params=official.model_params,
                     model_state_dict=self.model.state_dict(), optimizer_state_dict=self.optimizer.state_dict(),
                     scheduler_state_dict=self.scheduler.state_dict(), result_log=(list(keys), values),
                     cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None)
        if self.variant == 'po':
            state['po_options'] = self.po_options
        if self.variant == 'task':
            state['task_endpoint_width'] = self.model.encoder.task_endpoint_width
        else:
            state['graph_rng'] = self.graph_rng.get_state()
        if self.sampler is None:
            # Store NumPy's MT19937 keys as plain integers for weights_only loading.
            algorithm, keys, *position = np.random.get_state()
            state['numpy_rng'] = (algorithm, keys.tolist(), *position)
        else:
            state['preference_sampler'] = self.sampler.state_dict()
        torch.save(state, path.with_suffix('.pt.tmp'))
        path.with_suffix('.pt.tmp').replace(path)

    def restore(self, state):
        if state['variant'] != self.variant:
            raise ValueError(f"Checkpoint belongs to {state['variant']}, requested {self.variant}")
        self.model.load_state_dict(state['model_state_dict'])
        if self.variant == 'task':
            if 'task_endpoint_width' in state:
                self.model.encoder.task_endpoint_width = state['task_endpoint_width']
            else:
                self.logger.info('Continuing an exact-endpoint task checkpoint with endpoint width %g.',
                                 self.model.encoder.task_endpoint_width)
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        self.scheduler.load_state_dict(state['scheduler_state_dict'])
        keys, values = state['result_log']
        self.result_log.set_raw_data((set(keys), values))
        if self.variant != 'task':
            self.graph_rng.set_state(state['graph_rng'])
        if self.sampler is not None:
            self.sampler.load_state_dict(state['preference_sampler'])
        elif 'numpy_rng' in state:
            np.random.set_state(state['numpy_rng'])
        else:
            self.logger.warning('Epochs through %d in this task checkpoint used boundary sampling. '
                                'Resuming with official Dirichlet sampling.', state['epoch'])
        torch.set_rng_state(state['cpu_rng'])
        if self.device.type == 'cuda' and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'], self.device)
        self.start_epoch = state['epoch'] + 1

    def run(self):
        epochs = self.trainer_params['epochs']
        for epoch in range(self.start_epoch, epochs + 1):
            if self.diagnostics is not None:
                self.diagnostics.epoch, self.diagnostics.batch = epoch, 0
            self.scheduler.step()  # Same epoch order as the WE-CA trainer.
            scores = self._train_one_epoch(epoch)
            if self.diagnostics is not None:
                self.diagnostics.flush()
            for name, value in zip(('train_score_obj1', 'train_score_obj2', 'train_loss'), scores):
                self.result_log.append(name, epoch, value)
            if self.adaptive_sampling:
                self.refresh_sampler()
            if epoch in (1, epochs) or epoch % self.trainer_params['logging']['model_save_interval'] == 0:
                self.save(epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('boundary', 'task', 'po'))
    parser.add_argument('--omit', choices=('none', 'po', 'adapter', 'sampling'),
                        help='Leave one component out of the original PO experiment')
    parser.add_argument('--endpoint-sampling', action='store_true', default=None,
                        help='E6: one pure D and one pure M batch per six training batches')
    parser.add_argument('--encoder', choices=ENCODERS, help='PO encoder (default: original)')
    parser.add_argument('--decoder', choices=DECODERS, help='PO decoder (default: original)')
    parser.add_argument('--supervision', choices=('none', 'replay', 'branch'),
                        help='Auxiliary PO supervision (default: none)')
    parser.add_argument('--aux-weight', type=float, help='Weight of the auxiliary loss (default: 1)')
    parser.add_argument('--aux-beta', type=float, help='Beta for auxiliary ranking only (default: 0.03)')
    parser.add_argument('--output', type=Path, help='Run directory (default: runs/<experiment> or the resume directory)')
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda:0'))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--epochs', type=int, default=official.trainer_params['epochs'])
    parser.add_argument('--episodes', type=int, default=official.trainer_params['train_episodes'])
    parser.add_argument('--batch-size', type=int, default=official.trainer_params['train_batch_size'])
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--diagnostic-interval', type=int, default=50,
                        help='PO training batches per diagnostics.jsonl window (0 disables diagnostics)')
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.batch_size) < 1:
        parser.error('Epochs, episodes and batch size must be positive')
    if args.diagnostic_interval < 0:
        parser.error('--diagnostic-interval must be nonnegative')
    if args.device.type == 'cuda' and args.device.index is None:
        args.device = torch.device('cuda:0')
    checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True) if args.resume else None
    previous = {**PO_DEFAULTS, **(checkpoint or {}).get('po_options', {})}
    args.po_options = {key: previous[key] if getattr(args, key) is None else getattr(args, key)
                       for key in PO_DEFAULTS}
    if checkpoint and args.po_options != previous:
        parser.error('--resume must use the training settings saved in the checkpoint')
    if args.variant != 'po' and args.po_options != PO_DEFAULTS:
        parser.error('encoder, decoder and auxiliary options are for the po variant')
    decoder, supervision = args.po_options['decoder'], args.po_options['supervision']
    omit = args.po_options['omit']
    if args.po_options['endpoint_sampling'] and omit != 'none':
        parser.error('--endpoint-sampling requires the full PO experiment')
    if omit != 'none' and (args.po_options['encoder'], decoder, supervision) != ('original', 'original', 'none'):
        parser.error('--omit removes one component from the original PO experiment')
    weight, beta = args.po_options['aux_weight'], args.po_options['aux_beta']
    if not math.isfinite(weight) or weight < 0 or not math.isfinite(beta) or beta <= 0:
        parser.error('--aux-weight must be finite and nonnegative, --aux-beta finite and positive')
    if supervision == 'none' and (weight, beta) != (PO_DEFAULTS['aux_weight'], PO_DEFAULTS['aux_beta']):
        parser.error('select --supervision replay or branch when configuring the auxiliary loss')
    versions = []
    if args.po_options['endpoint_sampling']:
        versions.append('E6')
    if decoder == 'anchor':
        versions.append('E7')
    if decoder == 'conflict':
        versions.append('E9')
    run = ['+'.join(versions) if versions else args.variant]
    if omit != 'none':
        run.append(f'without_{omit}')
    if args.po_options['encoder'] != 'original':
        run.append(args.po_options['encoder'])
    if decoder not in ('original', 'anchor', 'conflict'):
        run.append(decoder)
    if supervision != 'none':
        run.append(supervision)
        for key in ('aux_weight', 'aux_beta'):
            if args.po_options[key] != PO_DEFAULTS[key]:
                run.append(f'{key}-{args.po_options[key]}')
    default_output = args.resume.parent if args.resume else Path(__file__).resolve().parent / 'runs' / '_'.join(run)
    args.output = (args.output or default_output).resolve()
    create_logger(log_file={'filepath': str(args.output), 'filename': 'run_log'})
    logging.info('WE-CA Bi-CVRP50 variant=%s epochs=%s episodes=%s B=%s K=1 POMO=50 seed=%s device=%s',
                 args.variant, args.epochs, args.episodes, args.batch_size, args.seed, args.device)
    if args.variant == 'po':
        logging.info('PO options: %s', args.po_options)
    Trainer(args, checkpoint).run()


if __name__ == '__main__':
    main()
