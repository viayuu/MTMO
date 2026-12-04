"""Report PMOCO mean-front HV and paired total-distance endpoints."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

source_root = Path(__file__).resolve().parents[1]
code_dir = source_root / 'MVMoE-PMOCO'
if not code_dir.is_dir():
    code_dir = source_root / 'MTMO'
sys.path.insert(0, str(code_dir))
from benchmark import CVRP_REFERENCES, endpoint_only, evaluation_cases
from Tester import file_sha256, hypervolume


def summarize_group(cases):
    """All rows share the identical instances, and both augmentations share one reference."""
    if len({(r['data_sha256'], r['instances']) for r in cases}) != 1:
        raise ValueError('Methods or augmentations used different test instances')
    first = cases[0]
    multi = [r for r in cases if r['preferences'] > 1]
    if multi:
        if first['problem'] == 'CVRP' and first['problem_size'] in CVRP_REFERENCES:
            reference = np.array(CVRP_REFERENCES[first['problem_size']])
        else:
            points = np.concatenate([r['mean_objectives'] for r in multi])
            reference = np.floor(points.max(0)).astype(int) + 1
        for row in multi:
            row['hv_reference'] = reference.tolist()
            row['normalized_hv'] = hypervolume(row['mean_objectives'], reference) / reference.prod()
        baseline = next((r for r in multi if r['method'] == 'pmoco' and r['augmentation'] == 8), None)
        if baseline is not None and baseline['normalized_hv'] > 0:
            for row in multi:
                row['hv_gap_pct'] = 100 * (1 - row['normalized_hv'] / baseline['normalized_hv'])
    for row in cases:
        row['endpoint_total'] = row['mean_objectives'][0][0]
        if row['preferences'] > 1:
            row['endpoint_longest'] = row['mean_objectives'][-1][1]


def main(run):
    protocol = json.loads((run / 'protocol.json').read_text())
    training, evaluation = protocol['training'], protocol['evaluation']
    checkpoint = run / 'training/latest.pt'
    trained = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if (trained['epoch'], trained['total_instances']) != (training['epochs'], training['total_instances']):
        raise ValueError('Full training budget is incomplete')
    mtmo_hash = file_sha256(checkpoint)
    groups = defaultdict(list)
    for method in evaluation['methods']:
        for dataset, name, size in evaluation_cases(method, 'ALL', evaluation['problem_sizes']):
            for aug in evaluation['augmentations']:
                base = run / 'evaluation' / method / dataset / f'aug{aug}' / f'{name}_n{size}'
                row = json.loads(base.with_suffix('.json').read_text())
                k = 1 if endpoint_only(method, dataset, name, size) else evaluation['preferences']
                expected = (method, dataset, name, size, aug, evaluation['instances_per_task_size'], k, evaluation['seed'])
                actual = tuple(row[key] for key in ('method', 'dataset', 'problem', 'problem_size', 'augmentation',
                                                     'instances', 'preferences', 'seed'))
                if actual != expected or (method == 'mtmo' and row['checkpoint_sha256'] != mtmo_hash):
                    raise ValueError(f'Unexpected evaluation settings at {base}')
                if file_sha256(base.with_suffix('.npz')) != row['result_sha256']:
                    raise ValueError(f'Different route data at {base}')
                with np.load(base.with_suffix('.npz')) as saved:
                    costs = saved['objectives']
                    if costs.shape != (row['instances'], k, 2):
                        raise ValueError(f'Unexpected objective array at {base}')
                    row['mean_objectives'] = costs.mean(axis=0, dtype=np.float64).tolist()
                groups[(dataset, name, size)].append(row)
    for cases in groups.values():
        summarize_group(cases)
    rows = [row for cases in groups.values() for row in cases]
    out = run / 'report'
    out.mkdir(exist_ok=True)
    columns = ['method', 'dataset', 'problem', 'problem_size', 'training_size', 'augmentation', 'instances', 'preferences',
               'normalized_hv', 'hv_reference', 'hv_gap_pct', 'endpoint_total', 'endpoint_longest',
               'solver_reference', 'solver_distance_gap_pct', 'elapsed_seconds', 'device']
    with (out / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (out / 'results.json').write_text(json.dumps(dict(protocol=protocol, checkpoint_sha256=mtmo_hash, cases=rows),
                                                 indent=2, allow_nan=False) + '\n')
    lines = ['# MTMO 训练与评测', '',
             f"训练规模 N={training['problem_size']}，共 {trained['total_instances']:,} 个实例。",
             '', 'HV 根据每个偏好的跨题均值点计算。普通 CVRP 的 HV Gap 使用同题、修正目标下的 8 倍增强 PMOCO 官方权重为基准。'
             '距离 Gap 按同一固定文件中的实例逐题对齐。求解时间包含解码及选解。', '',
             '| 方法 | 题集 | 任务 | N | 增强 | 归一化 HV ↑ | HV Gap % | 总距离端点 ↓ | 最长距离端点 ↓ | 求解秒数 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values = [f"{row[key]:.5f}" if key in row else '—' for key in
                  ('normalized_hv', 'hv_gap_pct', 'endpoint_total', 'endpoint_longest', 'elapsed_seconds')]
        lines.append('| ' + ' | '.join([row['method'], row['dataset'], row['problem'], str(row['problem_size']),
                                        str(row['augmentation']), *values]) + ' |')
    lines.extend(['', '## 与同题传统求解器的总距离 Gap', '',
                  '| 方法 | 任务 | N | 增强 | 参照文件 | 逐题平均 Gap % |', '|---|---|---:|---:|---|---:|'])
    for row in rows:
        if 'solver_reference' in row:
            lines.append(f"| {row['method']} | {row['problem']} | {row['problem_size']} | {row['augmentation']} "
                         f"| {row['solver_reference']} | {row['solver_distance_gap_pct']:.3f} |")
    lines.extend(['', f"MTMO 的训练规模为 {training['problem_size']}，其余规模测试同一组权重。"
                  "PMOCO 普通 CVRP 各规模使用相应的官方权重。原 MVMoE/4E 使用 N=100 权重评测总距离端点。"])
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    plot_results(run, out, rows, evaluation['primary_size'])


def plot_results(run, out, rows, primary_size):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with (run / 'training/train.jsonl').open() as stream:
        epochs = [r for r in map(json.loads, stream) if r['type'] == 'epoch']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key in zip(axes, ('scalar_cost', 'total_distance', 'max_route_distance')):
        ax.plot([r['epoch'] for r in epochs], [r[key] for r in epochs])
        ax.set(xlabel='Epoch', ylabel=key.replace('_', ' '))
    fig.tight_layout()
    fig.savefig(out / 'training.png')
    plt.close(fig)
    primary = [r for r in rows if r['method'] == 'mtmo' and r['augmentation'] == 8
               and r['problem_size'] == primary_size and r['preferences'] > 1]
    fig, axes = plt.subplots(4, 4, figsize=(14, 12))
    for ax, row in zip(axes.flat, sorted(primary, key=lambda r: r['problem'])):
        points = np.asarray(row['mean_objectives'])
        ax.scatter(points[:, 0], points[:, 1], s=8)
        ax.set(title=row['problem'], xlabel='Mean total distance', ylabel='Mean longest route')
    fig.tight_layout()
    fig.savefig(out / f'candidates_n{primary_size}.png')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_dir', required=True, type=Path)
    main(parser.parse_args().run_dir.resolve())
