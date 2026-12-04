import sys
import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import PMOCOEnv, evaluation_cases, shared_cvrp
from objectives import tchebycheff
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from report_mtmo import summarize_group
from Tester import Tester, best_candidates, hypervolume, nondominated_mask


class EvaluationTest(unittest.TestCase):
    def test_endpoint_replay_uses_each_test_instance(self):
        from envs import CVRPEnv

        tester = Tester.__new__(Tester)
        tester.args = SimpleNamespace(preferences=101, audit_batch_size=2)
        tester.device = torch.device('cpu')
        data = (torch.zeros(2, 1, 2), torch.tensor([[[.25, 0]], [[.75, 0]]]), torch.ones(2, 1))
        routes = np.array([[[0, 1, 0]], [[0, 1, 0]]])
        costs = np.array([[[.5, .5]], [[1.5, 1.5]]], dtype=np.float32)
        tester._audit(CVRPEnv, 1, data, routes, costs)

    def test_front_and_exact_rectangle_union(self):
        points = np.array([[1., 4.], [2., 2.], [4., 1.], [3., 3.], [2., 2.]])
        self.assertEqual(nondominated_mask(points).tolist(), [True, True, True, False, True])
        self.assertAlmostEqual(hypervolume(points, [5., 5.]), 11.)
        self.assertAlmostEqual(hypervolume(np.vstack((points, [10., .1])), [5., 5.]), 11.)

    def test_units_and_selection_preserve_actual_candidate(self):
        points = np.array([[1., 4.], [2., 2.], [4., 1.]])
        reference, scales = np.array([5., 5.]), np.array([2., 4.])
        hvr = hypervolume(points, reference) / reference.prod()
        self.assertAlmostEqual(hypervolume(points / scales, reference / scales) / (reference / scales).prod(), hvr)
        candidates = torch.tensor([[[1., 4.], [4., 1.]]])
        for pref, expected in [([1., 0.], 0), ([0., 1.], 1), ([.5, .5], 0)]:
            selected = best_candidates(candidates, torch.tensor(pref))
            self.assertEqual(selected.item(), expected)
            self.assertIn(tuple(candidates[0, selected].flatten().tolist()), {(1., 4.), (4., 1.)})

    def test_first_tie_and_uncalibrated_cost(self):
        costs = torch.tensor([[[10., 4.], [10., 2.], [10., 3.]]])
        pref = torch.tensor([0.5, 0.5])
        torch.testing.assert_close(tchebycheff(costs, pref), torch.full((1, 3), 5.))
        self.assertEqual(best_candidates(costs, pref).item(), 0)

    def test_author_env_scores_all_routes_before_selection(self):
        env = PMOCOEnv(problem_size=3, pomo_size=2)
        depot = torch.zeros(1, 1, 2)
        nodes = torch.tensor([[[.25, 0], [.125, 0], [1., 0]]])
        env.load_problems(1, (depot, nodes, torch.full((1, 3), .1)))
        env.reset()
        paths = torch.tensor([[0, 1, 2, 3, 0, 0], [0, 2, 3, 0, 1, 0]])
        for chosen in paths.T:
            _, rewards, done = env.step(chosen[None])
        self.assertTrue(done)
        torch.testing.assert_close(-rewards, torch.tensor([[[2.25, 2.25], [2.5, 2.]]]))
        pref = torch.tensor([0., 1.])
        self.assertEqual(best_candidates(-rewards, pref).item(), 1)
        # The published function on precisely the same candidates chooses the first.
        legacy = super(PMOCOEnv, env)._get_travel_distance()
        self.assertEqual(best_candidates(legacy, pref).item(), 0)

    def test_shared_inputs_and_case_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            path, data = shared_cvrp(Path(d), 20, 2, 2024)
            _, loaded = shared_cvrp(Path(d), 20, 2, 2024)
            self.assertTrue(path.exists())
            for a, b in zip(data, loaded):
                torch.testing.assert_close(a, b)
            from envs import CVRPEnv
            mv = CVRPEnv(problem_size=20, pomo_size=20, device=torch.device('cpu'))
            pm = PMOCOEnv(problem_size=20, pomo_size=20)
            for aug in (1, 8):
                mv.load_problems(2, data, aug)
                pm.load_problems(2, data, aug)
                torch.testing.assert_close(mv.depot_node_xy, pm.depot_node_xy)
                torch.testing.assert_close(mv.depot_node_demand, pm.depot_node_demand)
        cases = list(evaluation_cases('mtmo', 'ALL', [20, 50, 100, 200]))
        self.assertEqual(len(set(cases)), 51)
        self.assertEqual(len(list(evaluation_cases('pmoco', 'ALL', [20, 50, 100, 200]))), 3)

    def test_scripted_candidates_save_routes_by_method_and_augmentation(self):
        # Fixed actions, no neural solver or optimization. Both objectives must follow one candidate.
        paths = torch.tensor([[0, 1, 2, 3, 0, 0], [0, 2, 3, 0, 1, 0], [0, 3, 2, 1, 0, 0]])

        class ScriptedPolicy:
            decoder = SimpleNamespace(assign=lambda pref: None)

            def pre_forward(self, reset):
                pass

            def __call__(self, state):
                return paths[state.POMO_IDX, state.selected_count], None

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            marker = root / 'fixture'
            marker.write_bytes(b'fixed routes and inputs')
            data = (torch.zeros(1, 1, 2), torch.tensor([[[.25, 0.], [.125, 0.], [1., 0.]]]), torch.full((1, 3), .1))
            args = SimpleNamespace(output=root, device=torch.device('cpu'), seed=2024, test_episodes=1,
                                   test_batch_size=1, checkpoint=marker, assets_root=root, preferences=2,
                                   audit_routes=True, audit_batch_size=4, overwrite=False)
            with patch('Tester.load_policy', return_value=(ScriptedPolicy(), 0, 3)), \
                 patch('Tester.shared_cvrp', return_value=(marker, data)):
                for args.method in ('mtmo', 'pmoco', 'mvmoe'):
                    for args.aug_factor in (1, 8):
                        row = Tester(args)._test_case('pmoco', 'CVRP', 3)
                        self.assertNotIn('solver_distance_gap_pct', row)
                        dest = root / args.method / 'pmoco' / f'aug{args.aug_factor}'
                        with np.load(dest / 'CVRP_n3.npz') as result:
                            np.testing.assert_equal(result['objectives'][0, 0], [2.25, 2.25])
                            if args.method != 'mvmoe':
                                np.testing.assert_equal(result['objectives'][0, 1], [2.5, 2.])
                                np.testing.assert_equal(result['routes'][0, 1, :6], paths[1].numpy())

    def test_mean_front_hv_and_common_reference(self):
        # At preference 0, instance 2 is outside the reference; it still enters the mean.
        costs = np.array([[[2., 1.], [5., 1.]], [[8., 3.5], [5., 2.]]])
        row = dict(method='mtmo', problem='CVRP', problem_size=20, augmentation=1, preferences=2,
                   data_sha256='shared', instances=2, mean_objectives=costs.mean(0).tolist())
        base = dict(row, method='pmoco', augmentation=8)
        summarize_group([row, base])
        self.assertEqual(row['hv_reference'], [15, 3])
        self.assertAlmostEqual(row['normalized_hv'], 15 / 45)
        self.assertEqual(row['hv_gap_pct'], 0)
        self.assertNotAlmostEqual(row['normalized_hv'], np.mean([hypervolume(x, [15, 3]) for x in costs]) / 45)
        other = dict(row, problem='OVRP', mean_objectives=[[6., 2.], [5., 1.]])
        augmented = dict(other, augmentation=8, mean_objectives=[[5., 3.3], [5., 1.]])
        summarize_group([other, augmented])
        self.assertEqual(other['hv_reference'], [7, 4])
        self.assertEqual(augmented['hv_reference'], [7, 4])


if __name__ == '__main__':
    unittest.main()
