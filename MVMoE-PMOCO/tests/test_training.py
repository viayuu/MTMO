import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Trainer import RolloutModel, Trainer
from train import args2dict, get_parser
from utils import seed_everything


class TrainingResumeTests(unittest.TestCase):
    def make_args(self, directory, checkpoint=None, max_steps=0, topk=2):
        arguments = ['--no_cuda', '--problem', 'CVRP', '--problem_size', '20', '--pomo_size', '4',
                     '--embedding_dim', '16', '--head_num', '2', '--qkv_dim', '8',
                     '--encoder_layer_num', '1', '--ff_hidden_dim', '32', '--expert_loc', 'Enc0', 'Dec',
                     '--run_dir', str(directory), '--epochs', '2',
                     '--train_episodes', '8', '--train_batch_size', '4', '--step_log_interval', '1',
                     '--max_steps', str(max_steps), '--topk', str(topk)]
        if checkpoint:
            arguments += ['--checkpoint', str(checkpoint)]
        args = get_parser().parse_args(arguments)
        args.rank = args.local_rank = 0
        args.world_size = 1
        args.device = torch.device('cpu')
        args.log_path = str(directory)
        return args

    def run_training(self, args):
        seed_everything(args.seed)
        with contextlib.redirect_stdout(io.StringIO()):
            trainer = Trainer(args, *args2dict(args))
            trainer.run()
        return trainer

    def test_sampling_and_broadcast_without_training(self):
        device = torch.device('cpu')
        rank0 = SimpleNamespace(rank=0, world_size=1, device=device, envs=[0, 1])
        torch.manual_seed(53)
        raw = torch.rand(2)
        torch.manual_seed(53)
        task, preference = Trainer._sample_control(rank0)
        torch.testing.assert_close(preference, raw / raw.sum())
        rank1 = SimpleNamespace(rank=1, world_size=2, device=device, envs=[0, 1])
        control = torch.cat((torch.tensor([task]), preference))
        with patch('torch.distributed.broadcast', side_effect=lambda x, src: x.copy_(control)):
            other_task, other_preference = Trainer._sample_control(rank1)
        self.assertEqual(task, other_task)
        torch.testing.assert_close(preference, other_preference)

    def test_raw_reward_and_pomo_baseline(self):
        costs = torch.tensor([[[10., 3.], [8., 4.]]])
        dummy = SimpleNamespace(load_problems=lambda *a, **kw: None, reset=lambda: (None, None, False),
                                pre_step=lambda: (None, None, False), step=lambda selected: (None, -costs, True),
                                problem_size=2)
        class FixedPolicy(torch.nn.Module):
            aux_loss = 0.125
            def assign(self, pref):
                pass
            def pre_forward(self, state):
                pass
            def forward(self, state):
                return None, torch.tensor([[0.25, 0.5]])
        loss, metrics = RolloutModel(FixedPolicy())(torch.zeros(1), dummy, torch.tensor([0.25, 0.75]))
        rewards = torch.tensor([[-2.5, -3.]])
        rl_loss = -((rewards - rewards.mean()) * torch.tensor([[0.25, 0.5]]).log()).mean()
        torch.testing.assert_close(loss, rl_loss + FixedPolicy.aux_loss)
        torch.testing.assert_close(metrics[3:], torch.tensor([2.5, 10., 3., -2.75]))

    def test_checkpoint_without_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            args = self.make_args(directory)
            trainer = Trainer(args, *args2dict(args))
            trainer.global_step, trainer.total_instances = 1, 4
            trainer._save(1, 4, trainer.start_epoch_metrics, completed=False)
            task, pref = trainer._sample_control()
            path = Path(directory) / 'latest.pt'
            args = self.make_args(directory, checkpoint=path)
            restored = Trainer(args, *args2dict(args))
            self.assertEqual((restored.global_step, restored.total_instances, restored.start_episode), (1, 4, 4))
            next_task, next_pref = restored._sample_control()
            self.assertEqual(next_task, task)
            torch.testing.assert_close(next_pref, pref, rtol=0, atol=0)
            for name, value in restored.model.state_dict().items():
                torch.testing.assert_close(value, trainer.model.state_dict()[name])

    def test_mid_epoch_resume_and_semantic_configuration_lock(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                interrupted = root / 'interrupted'
                self.run_training(self.make_args(interrupted, max_steps=1))
                partial = torch.load(interrupted / 'latest.pt', weights_only=False, map_location='cpu')
                self.assertEqual(partial['epoch'], 0)
                self.assertEqual(partial['epoch_episode'], 4)
                self.run_training(self.make_args(interrupted, checkpoint=interrupted / 'latest.pt'))
                continuous = root / 'continuous'
                self.run_training(self.make_args(continuous))
                resumed = torch.load(interrupted / 'latest.pt', weights_only=False, map_location='cpu')
                expected = torch.load(continuous / 'latest.pt', weights_only=False, map_location='cpu')
                self.assertEqual(resumed['global_step'], 4)
                self.assertEqual(resumed['total_instances'], 16)
                self.assertEqual(resumed['scheduler_state_dict'], expected['scheduler_state_dict'])
                for name, value in resumed['model_state_dict'].items():
                    self.assertTrue(torch.equal(value, expected['model_state_dict'][name]), name)
                self.assertTrue(torch.equal(resumed['rng_states'][0]['torch'], expected['rng_states'][0]['torch']))
                bad_args = self.make_args(interrupted, checkpoint=interrupted / 'latest.pt', topk=1)
                with self.assertRaisesRegex(ValueError, 'topk'):
                    self.run_training(bad_args)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == '__main__':
    unittest.main()
