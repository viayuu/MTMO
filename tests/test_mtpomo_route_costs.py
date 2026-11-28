"""Regression test for the depot boundary on closed and open routes."""
import importlib.util
from pathlib import Path
import torch


def test_vehicle_boundaries():
    xy = torch.tensor([[[0., 0.], [1., 0.], [4., 0.]]])
    paths = torch.tensor([[[0, 1, 0, 2, 0, 0], [0, 2, 0, 1, 0, 0]]])
    for method in ('WE', 'EMNH', 'NHDE', 'POCCO'):
        root = Path(__file__).resolve().parents[1] / ('MTPOMO-' + method)
        spec = importlib.util.spec_from_file_location('objectives', root / 'objectives.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for opened, expected in [(False, [10., 8.]), (True, [5., 4.])]:
            actual = module.route_objectives(xy, paths, open_route=opened)
            torch.testing.assert_close(actual, torch.tensor(expected).expand_as(actual))


if __name__ == '__main__':
    test_vehicle_boundaries()
