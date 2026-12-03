"""Compare the three paired CVRP20 endpoint evaluations at the same training epoch."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('epoch', type=int)
    parser.add_argument('--endpoints-only', action='store_true')
    args = parser.parse_args()
    suffix = '.endpoints.json' if args.endpoints_only else '.json'
    reports = {}
    for name in ('original', 'boundary', 'task'):
        path = args.run / name / 'eval' / f'epoch-{args.epoch:03d}{suffix}'
        reports[name] = json.loads(path.read_text())

    print(f'# CVRP20 三组对照 · 第 {args.epoch} 轮\n')
    print('固定 200 道题。M 是 (0,1) 下的最长闭合路线，D 是 (1,0) 下的总路程，两者均越小越好。')
    optimal = reports['original']['optimal_M_mean']
    print(f'M 的理论最优等于仓库到最远客户距离的两倍，这批题的最优均值为 {optimal:.6f}。\n')
    rng = np.random.default_rng(1234)
    n = reports['original']['instances']
    samples = rng.integers(n, size=(5000, n))
    for aug in ('1x', '8x'):
        print(f'## {aug}\n')
        print('| 组别 | M ↓ | M 达最优题数 | D ↓ | HV ↑ |')
        print('|---|---:|---:|---:|---:|')
        values = {}
        for name, report in reports.items():
            metrics = report['results'][aug]
            values[name] = np.asarray(metrics['M']['per_instance'])
            hv = f"{metrics['HV']:.3%}" if 'HV' in metrics else '计算中'
            print(f"| {name} | {metrics['M']['mean']:.6f} | {metrics['M']['optimal_hits']}/{n} | {metrics['D']['mean']:.6f} | {hv} |")
        print('\n| M 配对差（正值符合猜想） | 均值 | 按题 bootstrap 95% 区间 |')
        print('|---|---:|---:|')
        for a, b in [('original', 'boundary'), ('boundary', 'task')]:
            delta = values[a] - values[b]
            lo, hi = np.quantile(delta[samples].mean(axis=1), [.025, .975])
            print(f'| {a} − {b} | {delta.mean():+.6f} | [{lo:+.6f}, {hi:+.6f}] |')
        print()
    print('每组一个训练种子。区间反映这批测试题的抽样波动。')


if __name__ == '__main__':
    main()
