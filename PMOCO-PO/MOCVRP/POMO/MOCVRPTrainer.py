import argparse
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch.nn.functional as F
import numpy as np
from logging import getLogger

from MOCVRPEnv import CVRPEnv as Env
from MOCVRPModel import CVRPModel as Model
from preference_sampling import PreferenceSampler

from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

from utils.utils import *

def configure_training(trainer_params, logger_params):
    parser = argparse.ArgumentParser(description='Train the bi-objective PMOCO-PO CVRP solver')
    parser.add_argument('--k', type=int, default=trainer_params.get('preference_count', 4),
                        help='Preferences sampled on each graph')
    parser.add_argument('--pairs-per-update', type=int, default=trainer_params['train_batch_size'],
                        help='Graph-preference pairs per optimizer step (N=100 default: 32)')
    parser.add_argument('--pairs-per-epoch', type=int, default=trainer_params['train_episodes'])
    parser.add_argument('--epochs', type=int, default=trainer_params['epochs'])
    parser.add_argument('--device', default=None, help='For example cuda:0 or cpu')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', help='Run directory, relative to this script or absolute')
    parser.add_argument('--resume', help='Resume a PMOCO-PO epoch checkpoint')
    args = parser.parse_args()
    if min(args.k, args.pairs_per_update, args.pairs_per_epoch, args.epochs) < 1 or args.k > args.pairs_per_update:
        parser.error('Use positive budgets and K <= pairs per update')
    trainer_params.update(preference_count=args.k, train_episodes=args.pairs_per_epoch,
                          train_batch_size=args.pairs_per_update, epochs=args.epochs)
    if args.device:
        device = torch.device(args.device)
        trainer_params.update(use_cuda=device.type == 'cuda', cuda_device_num=device.index or 0)
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    if args.output:
        logger_params['log_file']['filepath'] = args.output
    if args.resume:
        trainer_params['model_load'] = {'enable': True, 'file': args.resume}


def preference_loss(weighted_cost, log_prob):
    # One comparison per strict win, with the original PoMtVRS B x P x P mean.
    wins = weighted_cost[:, :, None] < weighted_cost[:, None, :]
    delta = log_prob[:, :, None] - log_prob[:, None, :]
    return -(wins * F.logsigmoid(0.03 * delta)).mean()


class PolicyRollout(torch.nn.Module):
    # DDP must see the encoder, hypernetwork and all decoding steps in one forward.
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, env, pref, record_log_prob):
        reset_state, _, _ = env.reset()
        self.model.decoder.assign(pref)
        self.model.pre_forward(reset_state, pref)
        state, reward, done = env.pre_step()
        log_prob = pref.new_zeros(env.batch_size, env.pomo_size) if record_log_prob else None
        while not done:
            selected, prob = self.model(state)
            state, reward, done = env.step(selected)
            if record_log_prob:
                log_prob = log_prob + prob.log()
        # env.step has replayed ALL candidates, including each route's return edge.
        return -reward, log_prob


class CVRPTrainer:
    def __init__(self,
                 env_params,
                 model_params,
                 optimizer_params,
                 trainer_params):

        # save arguments
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        # result folder, logger
        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()
        self.result_log = LogData()

        # cuda
        USE_CUDA = self.trainer_params['use_cuda']
        if USE_CUDA:
            cuda_device_num = self.trainer_params['cuda_device_num']
            torch.cuda.set_device(cuda_device_num)
            device = torch.device('cuda', cuda_device_num)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            device = torch.device('cpu')
            torch.set_default_tensor_type('torch.FloatTensor')

        # Main Components
        self.model = Model(**self.model_params)
        self.env = Env(**self.env_params)
        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])

        self.device = device
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.rollout = PolicyRollout(self.model)
        self.train_rollout = self.rollout
        if self.world_size > 1:
            self.train_rollout = DistributedDataParallel(
                self.rollout, device_ids=[device.index] if USE_CUDA else None)
            if self.rank:
                # A shared CLI seed must still give each worker distinct graphs and actions.
                torch.manual_seed((torch.initial_seed() + self.rank) % (2**64))
        self.k = trainer_params.get('preference_count', 4)
        self.logger.info('Workers=%d, global batch=%d graph-preference pairs, K=%d',
                         self.world_size, trainer_params['train_batch_size'], self.k)
        self.sampler = PreferenceSampler()
        self.dev_env = Env(**env_params)
        # Separate, repeatable development graphs for locating preference switches.
        devices = [device.index] if USE_CUDA else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(7283)
            if USE_CUDA:
                torch.cuda.manual_seed(7283)
            self.dev_env.load_problems(8)

        # Restore
        self.start_epoch = 1
        model_load = trainer_params['model_load']
        if model_load['enable']:
            checkpoint_fullname = model_load.get('file') or '{path}/checkpoint_mocvrp-{epoch}.pt'.format(**model_load)
            checkpoint = torch.load(checkpoint_fullname, map_location='cpu', weights_only=True)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.start_epoch = 1 + checkpoint['epoch']
            keys, values = checkpoint['result_log']
            self.result_log.set_raw_data((set(keys), values))
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.sampler.load_state_dict(checkpoint['preference_sampler'])
            saved_rng = checkpoint.get('worker_rng', [(checkpoint['cpu_rng'], checkpoint['cuda_rng'])])
            cpu_rng, cuda_rng = saved_rng[self.rank % len(saved_rng)]
            torch.set_rng_state(cpu_rng)
            if USE_CUDA and cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
            if self.rank >= len(saved_rng):
                # Resuming with additional workers: do not replay the same shard's samples.
                torch.manual_seed(torch.randint(2**31, (), device='cpu').item() + self.rank)
            self.logger.info('Saved Model Loaded !!')

        # utility
        self.time_estimator = TimeEstimator()

    def run(self):
        self.time_estimator.reset(self.start_epoch)
        for epoch in range(self.start_epoch, self.trainer_params['epochs']+1):
            self.logger.info('=================================================================')

            # LR Decay
            self.scheduler.step()

            # Train
            train_score_obj1, train_score_obj2, train_loss = self._train_one_epoch(epoch)
            self.result_log.append('train_score_obj1', epoch, train_score_obj1)
            self.result_log.append('train_score_obj2', epoch, train_score_obj2)
            self.result_log.append('train_loss', epoch, train_loss)
            if self.rank == 0:
                self._refresh_sampler()

            ############################
            # Logs & Checkpoint
            ############################
            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(epoch, self.trainer_params['epochs'])
            self.logger.info("Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]".format(
                epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str))

            all_done = (epoch == self.trainer_params['epochs'])
            model_save_interval = self.trainer_params['logging']['model_save_interval']
            
            # Save Model
            if epoch == self.start_epoch or all_done or (epoch % model_save_interval) == 0:
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None)
                worker_rng = [rng]
                if self.world_size > 1:
                    worker_rng = [None] * self.world_size if self.rank == 0 else None
                    dist.gather_object(rng, worker_rng, dst=0)
                if self.rank != 0:
                    continue
                self.logger.info("Saving trained_model")
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': (list(self.result_log.keys), self.result_log.data),
                    'model_params': self.model_params,
                    'preference_sampler': self.sampler.state_dict(),
                    'cpu_rng': rng[0],
                    'cuda_rng': rng[1],
                    'worker_rng': worker_rng
                }
                path = '{}/checkpoint_mocvrp-{}.pt'.format(self.result_folder, epoch)
                torch.save(checkpoint_dict, path + '.tmp')
                os.replace(path + '.tmp', path)

            # All-done announcement
            if all_done:
                self.logger.info(" *** Training Done *** ")
                self.logger.info("Now, printing log array...")
                util_print_log_array(self.logger, self.result_log)

    def _train_one_epoch(self, epoch):

        score_AM_obj1 = AverageMeter()
        score_AM_obj2 = AverageMeter()
        
        loss_AM = AverageMeter()

        train_num_episode = self.trainer_params['train_episodes']
        episode = 0
        loop_cnt = 0
        while episode < train_num_episode:

            pair_budget = min(self.trainer_params['train_batch_size'], train_num_episode - episode)
            k = min(self.k, pair_budget)
            batch_size = pair_budget // k
            pairs = batch_size * k
            avg_score_obj1, avg_score_obj2, avg_loss = self._train_one_batch(batch_size, k)
            score_AM_obj1.update(avg_score_obj1, pairs)
            score_AM_obj2.update(avg_score_obj2, pairs)
            loss_AM.update(avg_loss, pairs)
            episode += pairs

            # Log First 10 Batch, only at the first epoch
            if epoch == self.start_epoch:
                loop_cnt += 1
                if loop_cnt <= 10:
                    self.logger.info('Epoch {:3d}: Train {:3d}/{:3d}({:1.1f}%)  Obj1 Score: {:.4f}, Obj2 Score: {:.4f},  Loss: {:.4f}'
                                     .format(epoch, episode, train_num_episode, 100. * episode / train_num_episode,
                                             score_AM_obj1.avg, score_AM_obj2.avg, loss_AM.avg))

        # Log Once, for each epoch
        self.logger.info('Epoch {:3d}: Train ({:3.0f}%)  Obj1 Score: {:.4f}, Obj2 Score: {:.4f},  Loss: {:.4f}'
                         .format(epoch, 100. * episode / train_num_episode,
                                 score_AM_obj1.avg, score_AM_obj2.avg, loss_AM.avg))

        return score_AM_obj1.avg, score_AM_obj2.avg, loss_AM.avg

    def _train_one_batch(self, batch_size, k):
        self.model.train()
        local_size = (batch_size + self.world_size - 1 - self.rank) // self.world_size
        # On a very short last batch, empty workers still participate in DDP with zero weight.
        self.env.load_problems(max(1, local_size))
        worker_weight = self.world_size * local_size / batch_size
        self.optimizer.zero_grad()
        totals = torch.zeros(3, device=self.device)
        if self.rank == 0:
            preferences = totals.new_tensor([(t, 1 - t) for t in self.sampler.sample(k)])
        else:
            preferences = totals.new_empty((k, 2))
        if self.world_size > 1:
            dist.broadcast(preferences, src=0)
        for pref in preferences:
            costs, log_prob = self.train_rollout(self.env, pref, record_log_prob=True)
            weighted_cost = (costs * pref).sum(dim=-1)
            loss = preference_loss(weighted_cost, log_prob)
            (loss * (worker_weight / k)).backward()  # One optimizer update for the K preference groups.
            best = weighted_cost.argmin(dim=1)
            totals[:2] += costs[torch.arange(self.env.batch_size, device=self.device), best].mean(dim=0)
            totals[2] += loss.detach()
        self.optimizer.step()
        totals *= local_size
        if self.world_size > 1:
            dist.all_reduce(totals)
        return (totals / (batch_size * k)).tolist()

    @torch.no_grad()
    def _refresh_sampler(self):
        self.model.eval()
        candidates = []
        for t in (0., .25, .5, .75, 1.):
            pref = torch.tensor([t, 1 - t], device=self.device)
            costs, _ = self.rollout(self.dev_env, pref, record_log_prob=False)
            candidates.append(costs)
        self.sampler.update(torch.cat(candidates, dim=1).cpu().numpy())
