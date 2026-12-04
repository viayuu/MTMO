import re
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

from multiobjective import objective_env, rollout, tchebycheff
from utils import *


class POMOBatch(torch.nn.Module):
    """DDP sees the preference assignment, encoder and all decoder steps together."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, data, env, preference):
        reward, probabilities = rollout(self.model, env, data, preference)
        if preference is not None:
            reward = -tchebycheff(-reward, preference)
        advantage = reward - reward.mean(dim=1, keepdim=True)
        log_prob = torch.stack(probabilities, dim=2).log().sum(dim=2)
        loss = (-advantage * log_prob).mean()
        if hasattr(self.model, 'aux_loss'):
            loss = loss + self.model.aux_loss
        score = -reward.max(dim=1).values.mean()
        return score, loss


class Trainer:
    def __init__(self, args, env_params, model_params, optimizer_params, trainer_params):
        # save arguments
        self.args = args
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        self.device = args.device
        self.log_path = args.log_path
        self.result_log = {"val_score": [], "val_gap": []}
        self.multi_objective = model_params.get('multi_objective', False)
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        # Main Components
        self.envs = get_env(self.args.problem)  # a list of envs classes (different problems), remember to initialize it!
        if self.multi_objective:
            self.envs = [objective_env(env) for env in self.envs]
        self.model = get_model(self.args.model_type)(**self.model_params).to(self.device)
        self.batch_model = POMOBatch(self.model)
        if self.world_size > 1:
            devices = [self.device.index] if self.device.type == 'cuda' else None
            self.batch_model = DistributedDataParallel(self.batch_model, device_ids=devices)
        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])
        num_param(self.model)

        # Restore
        self.start_epoch = 1
        if args.checkpoint is not None:
            checkpoint_fullname = args.checkpoint
            checkpoint = torch.load(checkpoint_fullname, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            self.start_epoch = 1 + checkpoint['epoch']
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.result_log = checkpoint.get('result_log', self.result_log)
            if self.rank < len(checkpoint.get('rng_states', [])):
                rng = checkpoint['rng_states'][self.rank]
                random.setstate(rng['python'])
                np.random.set_state(rng['numpy'])
                torch.set_rng_state(rng['cpu'].cpu())
                if self.device.type == 'cuda' and rng['cuda'] is not None:
                    torch.cuda.set_rng_state(rng['cuda'].cpu(), self.device)
            print(">> Checkpoint (Epoch: {}) Loaded!".format(checkpoint['epoch']))

        # utility
        self.time_estimator = TimeEstimator()

    def run(self):
        self.time_estimator.reset(self.start_epoch)
        for epoch in range(self.start_epoch, self.trainer_params['epochs']+1):
            if self.rank == 0:
                print('=================================================================')

            # Train
            train_score, train_loss = self._train_one_epoch(epoch)
            self.scheduler.step()
            self.result_log.setdefault('train_score', []).append(train_score)
            self.result_log.setdefault('train_loss', []).append(train_loss)

            # Logs & Checkpoint
            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(epoch, self.trainer_params['epochs'])
            if self.rank == 0:
                print("Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]".format(epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str))

            all_done = (epoch == self.trainer_params['epochs'])
            model_save_interval = self.trainer_params['model_save_interval']
            validation_interval = self.trainer_params['validation_interval']

            # MTL Validation & save latest images
            if (self.rank == 0 and validation_interval and self.env_params['problem_size'] in (50, 100, 200)
                    and (epoch == 1 or epoch % validation_interval == 0)):
                val_problems = ["CVRP", "OVRP", "VRPB", "VRPL", "VRPTW", "OVRPTW",
                                "OVRPB", "OVRPL", "VRPBL", "VRPBTW", "VRPLTW", "OVRPBL", "OVRPBTW", "OVRPLTW", "VRPBLTW", "OVRPBLTW"]
                val_episodes, problem_size = 1000, self.env_params['problem_size']
                dir = [os.path.join("./data", prob) for prob in val_problems]
                paths = ["{}{}_uniform.pkl".format(prob.lower(), problem_size) for prob in val_problems]
                val_envs = [get_env(prob)[0] for prob in val_problems]
                if self.multi_objective:
                    val_envs = [objective_env(env) for env in val_envs]
                for i, path in enumerate(paths):
                    # if no optimal solution provided, set compute_gap to False
                    env = val_envs[i](problem_size=problem_size, pomo_size=problem_size, device=self.device)
                    score, gap = self._val_and_stat(dir[i], path, env, batch_size=100, val_episodes=val_episodes,
                                                    compute_gap=problem_size in (50, 100))
                    self.result_log["val_score"].append(score)
                    self.result_log["val_gap"].append(gap)

                score_image_prefix = '{}/latest_val_score'.format(self.log_path)
                gap_image_prefix = '{}/latest_val_gap'.format(self.log_path)
                x, y1, y2, label = [], [], [], []
                for i, path in enumerate(paths):
                    y1.append([r for j, r in enumerate(self.result_log["val_score"]) if j % len(paths) == i])
                    y2.append([r for j, r in enumerate(self.result_log["val_gap"]) if j % len(paths) == i])
                    x.append([j * validation_interval for j in range(len(y1[-1]))])
                    label.append(val_problems[i])
                show(x, y1, label, title="Validation", xdes="Epoch", ydes="Score", path="{}.pdf".format(score_image_prefix))
                show(x, y2, label, title="Validation", xdes="Epoch", ydes="Opt. Gap (%)", path="{}.pdf".format(gap_image_prefix))

            rng = {'python': random.getstate(), 'numpy': np.random.get_state(), 'cpu': torch.get_rng_state(),
                   'cuda': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None}
            rng_states = [rng]
            if self.world_size > 1:
                rng_states = [None] * self.world_size
                dist.all_gather_object(rng_states, rng)
            if self.rank == 0:
                checkpoint_dict = {
                    'epoch': epoch,
                    'problem': self.args.problem,
                    'model_type': self.args.model_type,
                    'model_params': self.model_params,
                    'env_params': self.env_params,
                    'objective': 'pmoco_public' if self.multi_objective else 'total_distance',
                    'rng_states': rng_states,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': self.result_log
                }
                latest = os.path.join(self.log_path, 'latest.pt')
                torch.save(checkpoint_dict, latest + '.tmp')
                os.replace(latest + '.tmp', latest)
                if all_done or epoch % model_save_interval == 0:
                    torch.save(checkpoint_dict, '{}/epoch-{}.pt'.format(self.log_path, epoch))

    def _train_one_epoch(self, epoch):
        episode = 0
        score_AM, loss_AM = AverageMeter(), AverageMeter()
        train_num_episode = self.trainer_params['train_episodes']

        while episode < train_num_episode:
            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)

            control = torch.zeros(3, device=self.device)
            if self.rank == 0:
                control[0] = random.randrange(len(self.envs))
                if self.multi_objective:
                    p = torch.rand(2, device=self.device)
                    control[1:] = p / p.sum()
            if self.world_size > 1:
                dist.broadcast(control, src=0)
            env = self.envs[int(control[0].item())](**self.env_params)
            preference = control[1:] if self.multi_objective else None
            data = env.get_random_problems(batch_size // self.world_size, self.env_params["problem_size"])
            avg_score, avg_loss = self._train_one_batch(data, env, preference)
            # print(avg_score, avg_loss)

            score_AM.update(avg_score, batch_size)
            loss_AM.update(avg_loss, batch_size)
            episode += batch_size

        # Log Once, for each epoch
        metrics = torch.tensor([score_AM.avg, loss_AM.avg], device=self.device)
        if self.world_size > 1:
            dist.all_reduce(metrics)
            metrics /= self.world_size
        score, loss = metrics.tolist()
        if self.rank == 0:
            print('Epoch {:3d}: Train ({:3.0f}%)  Score: {:.4f},  Loss: {:.4f}'.format(epoch, 100. * episode / train_num_episode, score, loss), flush=True)
        return score, loss

    def _train_one_batch(self, data, env, preference):
        self.model.train()
        self.model.set_eval_type(self.model_params["eval_type"])
        self.optimizer.zero_grad()
        score_mean, loss_mean = self.batch_model(data, env, preference)
        loss_mean.backward()
        self.optimizer.step()

        return score_mean.item(), loss_mean.item()

    def _val_one_batch(self, data, env, aug_factor=1, eval_type="argmax"):
        self.model.eval()
        self.model.set_eval_type(eval_type)
        batch_size = data.size(0) if isinstance(data, torch.Tensor) else data[-1].size(0)
        with torch.no_grad():
            env.load_problems(batch_size, problems=data, aug_factor=aug_factor)
            reset_state, _, _ = env.reset()
            if self.multi_objective:  # Upstream validation compares total distance to the solver.
                preference = torch.tensor([1., 0.], device=self.device)
                self.model.decoder.assign(preference)
            self.model.pre_forward(reset_state)
            state, reward, done = env.pre_step()
            while not done:
                selected, _ = self.model(state)
                # shape: (batch, pomo)
                state, reward, done = env.step(selected)

        # Return
        if self.multi_objective:
            reward = -tchebycheff(-reward, preference)
        aug_reward = reward.reshape(aug_factor, batch_size, env.pomo_size)
        # shape: (augmentation, batch, pomo)
        max_pomo_reward, _ = aug_reward.max(dim=2)  # get best results from pomo
        no_aug_score = -max_pomo_reward[0, :].float()  # negative sign to make positive value
        max_aug_pomo_reward, _ = max_pomo_reward.max(dim=0)  # get best results from augmentation
        aug_score = -max_aug_pomo_reward.float()  # negative sign to make positive value

        return no_aug_score, aug_score

    def _val_and_stat(self, dir, val_path, env, batch_size=500, val_episodes=1000, compute_gap=False):
        no_aug_score_list, aug_score_list, no_aug_gap_list, aug_gap_list = [], [], [], []
        episode, no_aug_score, aug_score = 0, torch.zeros(0).to(self.device), torch.zeros(0).to(self.device)

        while episode < val_episodes:
            remaining = val_episodes - episode
            bs = min(batch_size, remaining)
            data = env.load_dataset(os.path.join(dir, val_path), offset=episode, num_samples=bs)
            no_aug, aug = self._val_one_batch(data, env, aug_factor=8, eval_type="argmax")
            no_aug_score = torch.cat((no_aug_score, no_aug), dim=0)
            aug_score = torch.cat((aug_score, aug), dim=0)
            episode += bs

        no_aug_score_list.append(round(no_aug_score.mean().item(), 4))
        aug_score_list.append(round(aug_score.mean().item(), 4))

        if compute_gap:
            opt_sol = load_dataset(get_opt_sol_path(dir, env.problem, data[1].size(1)), disable_print=True)[: val_episodes]
            opt_sol = [i[0] for i in opt_sol]
            gap = [(no_aug_score[j].item() - opt_sol[j]) / opt_sol[j] * 100 for j in range(val_episodes)]
            no_aug_gap_list.append(round(sum(gap) / len(gap), 4))
            gap = [(aug_score[j].item() - opt_sol[j]) / opt_sol[j] * 100 for j in range(val_episodes)]
            aug_gap_list.append(round(sum(gap) / len(gap), 4))
            print(">> Val Score on {}: NO_AUG_Score: {}, NO_AUG_Gap: {}% --> AUG_Score: {}, AUG_Gap: {}%".format(val_path, no_aug_score_list, no_aug_gap_list, aug_score_list, aug_gap_list))
            return aug_score_list[0], aug_gap_list[0]
        else:
            print(">> Val Score on {}: NO_AUG_Score: {}, --> AUG_Score: {}".format(val_path, no_aug_score_list, aug_score_list))
            return aug_score_list[0], 0
