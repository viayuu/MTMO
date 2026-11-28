from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

from utils import *
from objectives import objective_env, rollout


def pairwise_loss(cost, probabilities):
    """Bradley–Terry loss over all strictly ranked POMO pairs, as in POCCO-C."""
    token_log_probs = torch.stack(probabilities, dim=-1).log()
    log_prob = token_log_probs.mean(dim=-1)
    winner = cost[:, :, None] < cost[:, None, :]
    margin = log_prob[:, :, None] - log_prob[:, None, :]
    return -(winner * torch.nn.functional.logsigmoid(3.5 * margin)).mean()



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

        # Main Components
        self.envs = [objective_env(env) for env in get_env(self.args.problem)]
        self.model = get_model(self.args.model_type)(**self.model_params)
        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])
        num_param(self.model)

        # Restore
        self.start_epoch = 1
        if args.checkpoint is not None:
            checkpoint_fullname = args.checkpoint
            checkpoint = torch.load(checkpoint_fullname, map_location=self.device)
            if bool(checkpoint.get('mixed_sizes', False)) != args.mixed_sizes:
                raise ValueError("Resume with the same fixed-size or mixed-size setting as the checkpoint.")
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            self.start_epoch = 1 + checkpoint['epoch']
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.result_log = checkpoint['result_log']
            if 'rng_state' in checkpoint:
                rng = checkpoint['rng_state']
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
            print('=================================================================')

            # Train
            train_score, train_loss = self._train_one_epoch(epoch)
            self.scheduler.step()

            # Logs & Checkpoint
            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(epoch, self.trainer_params['epochs'])
            print("Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]".format(epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str))

            all_done = (epoch == self.trainer_params['epochs'])
            model_save_interval = self.trainer_params['model_save_interval']
            validation_interval = self.trainer_params['validation_interval']

            # MTL Validation & save latest images
            if validation_interval and (epoch == 1 or epoch % validation_interval == 0):
                val_problems = ["CVRP", "OVRP", "VRPB", "VRPL", "VRPTW", "OVRPTW",
                                "OVRPB", "OVRPL", "VRPBL", "VRPBTW", "VRPLTW", "OVRPBL", "OVRPBTW", "OVRPLTW", "VRPBLTW", "OVRPBLTW"]
                val_episodes, problem_size = 1000, self.env_params['problem_size']
                dir = [os.path.join("./data", prob) for prob in val_problems]
                paths = ["{}{}_uniform.pkl".format(prob.lower(), problem_size) for prob in val_problems]
                val_envs = [objective_env(get_env(prob)[0]) for prob in val_problems]
                for i, path in enumerate(paths):
                    # if no optimal solution provided, set compute_gap to False
                    score, gap = self._val_and_stat(dir[i], path, val_envs[i](**self.env_params), batch_size=500, val_episodes=val_episodes, compute_gap=True)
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

            if all_done or (epoch % model_save_interval == 0):
                print("Saving trained_model")
                # Store NumPy's key as plain integers for safe weights-only loading.
                name, key, pos, gaussian, cached = np.random.get_state()
                rng = {'python': random.getstate(), 'numpy': (name, key.tolist(), pos, gaussian, cached),
                       'cpu': torch.get_rng_state(),
                       'cuda': torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None}
                checkpoint_dict = {
                    'rng_state': rng,
                    'epoch': epoch,
                    'mixed_sizes': self.args.mixed_sizes,
                    'problem': self.args.problem,
                    'model_state_dict': self.model.state_dict(),
                    'method': 'POCCO-C',
                    'objective': 'total_and_longest_route',
                    'env_params': {k: v for k, v in self.env_params.items() if k != 'device'},
                    'model_params': {k: v for k, v in self.model_params.items() if k != 'device'},
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': self.result_log
                }
                path = os.path.join(self.log_path, 'epoch-{}.pt'.format(epoch))
                torch.save(checkpoint_dict, path + '.tmp')
                os.replace(path + '.tmp', path)

    def _train_one_epoch(self, epoch):
        episode = 0
        score_AM, loss_AM = AverageMeter(), AverageMeter()
        train_num_episode = self.trainer_params['train_episodes']

        while episode < train_num_episode:
            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)

            size = self.env_params['problem_size']
            capacity = None
            if self.args.mixed_sizes:
                # The released POCCO-C training path samples size with probability proportional
                # to N - 19 and its get_random_problems normalizes all demands by 30.
                size = 20 + torch.multinomial(torch.arange(1, 82, device=self.device, dtype=torch.float32), 1).item()
                capacity = 30
            env = random.choice(self.envs)(**dict(self.env_params, problem_size=size,
                                                  pomo_size=min(size, self.env_params['pomo_size'])))
            data = env.get_random_problems(batch_size, size, training_capacity=capacity)
            if epoch == 1 and episode < 3 * self.trainer_params['train_batch_size'] and self.args.mixed_sizes:
                print(f'POCCO-C training batch: {env.problem}, N={size}, capacity={capacity}', flush=True)
            avg_score, avg_loss = self._train_one_batch(data, env)
            # print(avg_score, avg_loss)

            score_AM.update(avg_score, batch_size)
            loss_AM.update(avg_loss, batch_size)
            episode += batch_size

        # Log Once, for each epoch
        print('Epoch {:3d}: Train ({:3.0f}%)  Score: {:.4f},  Loss: {:.4f}'.format(epoch, 100. * episode / train_num_episode, score_AM.avg, loss_AM.avg))

        return score_AM.avg, loss_AM.avg

    def _train_one_batch(self, data, env):
        self.model.train()
        # The public POCCO-C code uses independent positive weights per instance.
        preference = torch.empty((data[0].size(0), 2), device=self.device).uniform_(1e-6, 1.)
        reward, probabilities = rollout(self.model, env, data, preference)
        cost = (-reward * preference[:, None, :]).sum(dim=-1)
        loss = pairwise_loss(cost, probabilities)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return cost.min(dim=1).values.mean().item(), loss.item()

    @torch.no_grad()
    def _val_one_batch(self, data, env, aug_factor=1, eval_type="argmax"):
        self.model.eval()
        self.model.set_eval_type(eval_type)
        preference = torch.tensor([1., 0.], device=self.device)
        reward, _ = rollout(self.model, env, data, preference, augmentation=aug_factor)
        distance = -reward[..., 0].reshape(aug_factor, data[0].size(0), env.pomo_size)
        best_start = distance.min(dim=2).values
        return best_start[0], best_start.min(dim=0).values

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
