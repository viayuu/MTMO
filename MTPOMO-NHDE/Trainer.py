import json
from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

from utils import *
from nhde import candidate_hv, empty_archive, reference_for, rollout, search, select_front, update_archive
from objectives import objective_env


class Trainer:
    def __init__(self, args, env_params, model_params, optimizer_params, trainer_params):
        # save arguments
        self.args = args
        self.env_params = dict(env_params, device=args.device)
        self.model_params = dict(model_params, device=args.device)
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        self.device = args.device
        self.log_path = args.log_path
        self.result_log = {"val_score": [], "val_gap": []}

        # Main Components
        self.envs = [objective_env(cls) for cls in get_env(args.problem)]
        references = {}
        if args.nhde_references:
            with open(args.nhde_references) as file:
                references = json.load(file)
            for key, pair in references.items():
                if len(pair) != 2 or not all(np.isfinite(x) and x > 0 for x in pair):
                    raise ValueError(f'Expected a positive finite HV reference for {key}')
        for cls in self.envs:
            env = cls(**self.env_params)
            key = f'{env.problem}{env.problem_size}'
            references[key] = reference_for(env.problem, env.problem_size, references)
        self.nhde = dict(solving_times=args.solving_times, neighbors=args.neighbors,
                         candidate_limit=args.candidate_limit, references=references, order_seed=args.seed)
        if min(args.solving_times, args.neighbors, args.candidate_limit) < 1:
            raise ValueError('solving_times, neighbors and candidate_limit must be positive')
        self.model = get_model(args.model_type)(**self.model_params).to(self.device)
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
            self.nhde = checkpoint['nhde']
            self.result_log = checkpoint['result_log']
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
            if validation_interval and self.env_params['problem_size'] in (50, 100) and (epoch == 1 or epoch % validation_interval == 0):
                val_problems = ["CVRP", "OVRP", "VRPB", "VRPL", "VRPTW", "OVRPTW",
                                "OVRPB", "OVRPL", "VRPBL", "VRPBTW", "VRPLTW", "OVRPBL", "OVRPBTW", "OVRPLTW", "VRPBLTW", "OVRPBLTW"]
                val_episodes, problem_size = 1000, self.env_params['problem_size']
                dir = [os.path.join("./data", prob) for prob in val_problems]
                paths = ["{}{}_uniform.pkl".format(prob.lower(), problem_size) for prob in val_problems]
                val_envs = [objective_env(get_env(prob)[0]) for prob in val_problems]
                for i, path in enumerate(paths):
                    # if no optimal solution provided, set compute_gap to False
                    score, gap = self._val_and_stat(dir[i], path, val_envs[i](problem_size=problem_size, pomo_size=problem_size, device=self.device), batch_size=500, val_episodes=val_episodes, compute_gap=True)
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
                checkpoint_dict = {
                    'epoch': epoch,
                    'method': 'NHDE', 'model_params': self.model_params, 'env_params': self.env_params,
                    'nhde': self.nhde, 'objective': 'sum_and_longest_route',
                    'problem': self.args.problem,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': self.result_log
                }
                torch.save(checkpoint_dict, '{}/epoch-{}.pt'.format(self.log_path, epoch))

    def _train_one_epoch(self, epoch):
        episode = 0
        score_AM, loss_AM = AverageMeter(), AverageMeter()
        train_num_episode = self.trainer_params['train_episodes']

        while episode < train_num_episode:
            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)

            env = random.sample(self.envs, 1)[0](**self.env_params)
            data = env.get_random_problems(batch_size, self.env_params["problem_size"])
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
        batch_size = data[0].size(0)
        env.load_problems(batch_size, problems=data)
        reference = data[0].new_tensor(reference_for(env.problem, env.problem_size, self.nhde['references']))
        archive = empty_archive(data[0], batch_size)
        total_score = total_loss = 0.
        for _ in range(self.nhde['solving_times']):
            # Dirichlet(1,1) is uniform on the 2D simplex.
            first, hv_weight = torch.rand(2, device=self.device).unbind()
            preference = torch.stack((first, 1 - first))
            control = torch.cat((preference, torch.stack((1 - hv_weight, hv_weight))))
            front, mask = select_front(archive[0], preference, reference, self.nhde['neighbors'])
            costs, routes, probabilities = rollout(self.model, env, control, front, mask)
            scalar_cost = (costs * preference).sum(-1)
            hv = candidate_hv(front, costs, reference)
            reward = -(1 - hv_weight) * scalar_cost + hv_weight * hv
            advantage = reward - reward.mean(dim=1, keepdim=True)
            log_prob = torch.stack(probabilities, dim=2).log().sum(dim=2)
            loss = -(advantage * log_prob).mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            archive = update_archive(archive, costs.detach(), routes)
            total_score += scalar_cost.min(dim=1).values.mean().item()
            total_loss += loss.item()
        steps = self.nhde['solving_times']
        return total_score / steps, total_loss / steps

    def _val_one_batch(self, data, env, aug_factor=1, eval_type="argmax"):
        # Optional upstream endpoint statistic; test.py performs full front evaluation.
        prefs = data[0].new_tensor([[1., 0.]])
        costs, _ = search(self.model, env, data, prefs, 1, self.nhde)
        no_aug = costs[..., 0].amin(dim=1)
        if aug_factor == 1:
            return no_aug, no_aug
        costs, _ = search(self.model, env, data, prefs, aug_factor, self.nhde)
        return no_aug, costs[..., 0].amin(dim=1)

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
