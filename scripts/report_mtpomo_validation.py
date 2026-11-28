"""Summarize one solver's epoch-*/summary.json validation results."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


def read_epoch(directory):
    summary = json.loads((directory / 'summary.json').read_text())
    progress_file = directory / 'progress.json'
    progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
    epoch = int(directory.name.removeprefix('epoch-'))
    steps = progress.get('optimizer_steps', summary.get('optimizer_steps'))
    probe = progress.get('emnh_probe', {})
    rows = []
    for task in summary['tasks']:
        with np.load(directory / task['candidates'], allow_pickle=False) as archive:
            weights = archive['preferences']
        # Each mean-front point is the mean of the selected objective pair over instances.
        front = np.asarray(task['mean_front'])
        total_index, = np.flatnonzero((weights == (1, 0)).all(axis=1))
        longest_index, = np.flatnonzero((weights == (0, 1)).all(axis=1))
        rows.append(dict(method=summary['method'], epoch=epoch, optimizer_steps=steps,
                         task=task['task'], group='seen' if task['seen'] else 'unseen',
                         n=task['n'], instances=task['instances'], preferences=task['preferences'],
                         augmentation=task['augmentation'], pomo=task['pomo'],
                         reference_total=task['reference'][0], reference_longest=task['reference'][1],
                         data_sha256=task['data_sha256'], mean_front_hv=task['mean_front_hv'],
                         mean_instance_hv=task['mean_instance_hv'],
                         mean_points_outside_reference=task['mean_points_outside_reference'],
                         emnh_probe_depth=probe.get('depth'), emnh_probe_steps_per_child=probe.get('steps_per_child'),
                         emnh_probe_batch_size=probe.get('batch_size'),
                         total_at_weight_1_0=front[total_index, 0], longest_at_weight_1_0=front[total_index, 1],
                         total_at_weight_0_1=front[longest_index, 0], longest_at_weight_0_1=front[longest_index, 1]))
    return rows


def group_hv(rows, group, metric):
    values = [r[metric] for r in rows if r['group'] == group]
    return mean(values) if values else np.nan


def plot_trend(epochs, destination):
    by_step = all(rows[0]['optimizer_steps'] is not None for rows in epochs)
    x = [rows[0]['optimizer_steps' if by_step else 'epoch'] for rows in epochs]
    fig, panels = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for panel, group in zip(panels, ('seen', 'unseen')):
        for metric, label, color, marker, style in (
                ('mean_front_hv', 'Mean-front HV', '#146476', 'o', '-'),
                ('mean_instance_hv', 'Mean per-instance HV', '#bd5929', 'x', '--')):
            y = [100 * group_hv(rows, group, metric) for rows in epochs]
            panel.plot(x, y, label=label, color=color, marker=marker, linestyle=style,
                       markersize=7, markerfacecolor='none', linewidth=1.6, clip_on=False)
        panel.set_title(f'{group.title()} tasks')
        panel.set_xlabel('Cumulative optimizer steps' if by_step else 'Training epoch')
        if len(set(x)) == 1:
            panel.set_xticks([x[0]])
        else:
            panel.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        panel.yaxis.set_major_formatter(PercentFormatter(100))
        panel.grid(axis='y', color='#d8dde0', linewidth=.7)
        panel.spines[['right', 'top']].set_visible(False)
    panels[0].set_ylabel('Normalized HV')
    low, high = panels[0].get_ylim()
    panels[0].set_ylim(max(0, low), min(100, high))
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
    fig.savefig(destination.with_suffix('.png.tmp'), format='png', dpi=160)
    plt.close(fig)
    destination.with_suffix('.png.tmp').replace(destination)


def markdown(epochs):
    latest = epochs[-1]
    last = latest[0]
    step_text = last['optimizer_steps'] if last['optimizer_steps'] is not None else '未记录'
    lines = [f"# {last['method']} 验证进度", '',
             f"最新已评测 checkpoint 为第 {last['epoch']} 轮，累计训练优化步数为 {step_text}。"]
    protocols = {(r['n'], r['instances'], r['preferences'], r['pomo'], r['augmentation']) for r in latest}
    for n, instances, preferences, pomo, augmentation in sorted(protocols):
        lines.append(f"N={n}，每任务 {instances} 个验证实例、{preferences} 个偏好、{pomo} 个 POMO 起点、{augmentation} 倍增强。")
    if last['emnh_probe_depth'] is not None:
        lines.extend(['', f"本轮用该元训练 checkpoint 独立生成临时偏好策略，层次深度 {last['emnh_probe_depth']}，"
                      f"每个子模型更新 {last['emnh_probe_steps_per_child']} 步，每批 {last['emnh_probe_batch_size']} 个训练实例。"
                      '元训练结束后将使用六层微调并生成 101 个偏好策略。'])
    lines.extend(['', 'HV 均已归一化，越大越好。端点按（总路程，最长单车路程）列出，两项均越小越好。',
                  '每项任务先对实例取平均，组内各任务等权。任一目标达到或超过参考坐标时，该偏好点计入框外或边界。全部点都计入时，平均前沿 HV 为零。',
                  '与单目标 MTPOMO 比较总路程端点时，请匹配 history.csv 的实例哈希、起点数和增强设置。', '',
                  '## 最新 checkpoint', '',
                  '| 任务 | 分组 | 平均前沿 HV | 逐实例 HV 均值 | 框外或边界 / 全部点 | 偏好 (1,0) | 偏好 (0,1) |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    groups = [('seen', '已见'), ('unseen', '未见')]
    for group, label in groups:
        subset = [r for r in latest if r['group'] == group]
        if not subset:
            continue
        metrics = ('mean_front_hv', 'mean_instance_hv', 'total_at_weight_1_0', 'longest_at_weight_1_0',
                   'total_at_weight_0_1', 'longest_at_weight_0_1')
        average = {key: mean(r[key] for r in subset) for key in metrics}
        average.update(task='**组汇总**', mean_points_outside_reference=sum(r['mean_points_outside_reference'] for r in subset),
                       preferences=sum(r['preferences'] for r in subset))
        for row in subset + [average]:
            lines.append(f"| {row['task']} | {label} | {row['mean_front_hv']:.3%} | {row['mean_instance_hv']:.3%} | "
                         f"{row['mean_points_outside_reference']}/{row['preferences']} | "
                         f"({row['total_at_weight_1_0']:.3f}, {row['longest_at_weight_1_0']:.3f}) | "
                         f"({row['total_at_weight_0_1']:.3f}, {row['longest_at_weight_0_1']:.3f}) |")

    lines.extend(['', '## 历次验证', '', '![已见与未见任务的归一化 HV 趋势](trend.png)', '',
                  '| 轮次 | 训练优化步数 | 已见平均前沿 HV | 已见逐实例 HV | 未见平均前沿 HV | 未见逐实例 HV |',
                  '|---:|---:|---:|---:|---:|---:|'])
    for rows in epochs:
        first = rows[0]
        steps = first['optimizer_steps']
        cells = [str(first['epoch']), str(steps) if steps is not None else '—']
        for group, _ in groups:
            for key in ('mean_front_hv', 'mean_instance_hv'):
                hv = group_hv(rows, group, key)
                cells.append(f"{hv:.3%}" if np.isfinite(hv) else '—')
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('validation', type=Path, help='validation/ containing epoch-XXXX/summary.json files')
    root = parser.parse_args().validation
    summaries = sorted(root.glob('epoch-*/summary.json'), key=lambda p: int(p.parent.name.removeprefix('epoch-')))
    if not summaries:
        parser.error(f'No completed epoch-*/summary.json files under {root}')
    epochs = [read_epoch(path.parent) for path in summaries]
    csv_path = root / 'history.csv'
    with csv_path.with_suffix('.csv.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=epochs[0][0].keys())
        writer.writeheader()
        for rows in epochs:
            writer.writerows(rows)
    csv_path.with_suffix('.csv.tmp').replace(csv_path)
    plot_trend(epochs, root / 'trend.png')
    report = root / 'report.md'
    report.with_suffix('.md.tmp').write_text(markdown(epochs), encoding='utf-8')
    report.with_suffix('.md.tmp').replace(report)
    print(f'{csv_path}\n{report}')


if __name__ == '__main__':
    main()
