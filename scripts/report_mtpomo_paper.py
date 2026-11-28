"""Build MTMO2-style reports from individual completed author-protocol evaluation cases."""
import argparse
import csv
import fcntl
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


SEEN = {'CVRP', 'OVRP', 'VRPB', 'VRPL', 'VRPTW', 'OVRPTW'}
GROUP = {'author': '作者题集', 'mvmoe': 'MVMoE'}
MATCH = ('method', 'task', 'dataset', 'augmentation', 'instances', 'preferences', 'pomo',
         'reference', 'data_sha256', 'author_protocol', 'comparison_method', 'scalarization')
METRICS = ('method', 'epoch', 'optimizer_steps', 'dataset', 'task', 'augmentation', 'instances',
           'preferences', 'pomo', 'reference', 'mean_instance_hv', 'mean_front_hv', 'mean_nds',
           'mean_points_outside_reference', 'elapsed_seconds', 'published_hv', 'previous_epoch',
           'delta_hv_pp', 'endpoint_type', 'total_at_distance', 'longest_at_distance',
           'total_at_longest', 'longest_at_longest', 'solver_mean', 'solver_gap_pct', 'pomo_mtl',
           'mvmoe_4e', 'author_protocol', 'scalarization', 'comparison_method', 'data_sha256',
           'checkpoint_sha256', 'validation_checkpoint', 'author_source', 'result_file')
LOSS = re.compile(r'^Epoch\s+(\d+)(?:: Train .*?\bLoss:\s*|/\d+, instances \d+, loss\s+)([-+.\deE]+)')


def fmt(x, spec='.3f'):
    return format(x, spec) if isinstance(x, (float, int, np.number)) and np.isfinite(x) else '—'


def write_csv(path, fields, rows):
    with path.with_suffix('.csv.tmp').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix('.csv.tmp').replace(path)


def write_md(path, lines):
    tmp = path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(path)


def md_table(lines, headings, rows):
    lines.extend(['', '| ' + ' | '.join(headings) + ' |', '|' + '---|' * len(headings)])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)


def save_fig(fig, path):
    tmp = path.with_suffix('.png.tmp')
    fig.savefig(tmp, format='png', dpi=155)
    plt.close(fig)
    tmp.replace(path)


def extract_case(meta):
    row = json.loads(meta.read_text())
    file = meta.with_suffix('.npz')
    row['result_file'] = str(file.relative_to(meta.parents[1]))
    baseline = row.get('baseline') or {}
    for short, full in (('solver_mean', 'solver_total_distance'), ('solver_gap_pct', 'solver_distance_gap_pct'),
                        ('pomo_mtl', 'pomo_mtl_total_distance'), ('mvmoe_4e', 'mvmoe_4e_total_distance')):
        row[short] = baseline.get(short, baseline.get(full, row.get(full)))
    with np.load(file, allow_pickle=False) as a:
        weights = a['preferences']
        front = np.asarray(a['mean_front'] if 'mean_front' in a else row.get('mean_front', []))
        if front.shape != weights.shape:
            front = np.empty((0, 2))
        row['_weights'], row['_front'] = weights, front
        if row['method'].upper().endswith('NHDE'):
            row['endpoint_type'] = 'archive_extrema'
            if 'archive_offsets' in a and 'archive_objectives' in a:
                costs, offsets = a['archive_objectives'], a['archive_offsets']
                pairs = []
                for start, stop in zip(offsets, offsets[1:]):
                    pts = costs[start:stop]
                    pts = pts[np.isfinite(pts).all(axis=1)]
                    if len(pts):
                        pairs.append([pts[np.lexsort((pts[:, 1], pts[:, 0]))[0]],
                                      pts[np.lexsort((pts[:, 0], pts[:, 1]))[0]]])
                if len(pairs) == row['instances']:
                    row['_ends'] = np.mean(pairs, axis=0, dtype=float)
        elif len(front):
            row['endpoint_type'] = 'policy_preferences'
            pos = [np.flatnonzero(np.isclose(weights, w).all(axis=1)) for w in ((1, 0), (0, 1))]
            if all(len(i) == 1 for i in pos):
                row['_ends'] = front[[pos[0][0], pos[1][0]]]
    if '_ends' in row:
        (row['total_at_distance'], row['longest_at_distance']), (
            row['total_at_longest'], row['longest_at_longest']) = row['_ends'].tolist()
    return row


def protocol_key(row):
    return tuple(json.dumps(row.get(k), sort_keys=True) for k in MATCH)


def plot_losses(log, epoch, dest):
    values = {}
    if log.exists():
        for line in log.read_text(errors='replace').splitlines():
            match = LOSS.match(line)
            if match and int(match[1]) <= epoch:
                values[int(match[1])] = float(match[2])
    if not values:
        return None
    xs = sorted(values)
    ys = np.array([values[i] for i in xs])
    fig, ax = plt.subplots(figsize=(7.8, 3.4), constrained_layout=True)
    ax.plot(xs, ys, '.-', color='#4882a1', markersize=3, linewidth=1, label='Epoch loss')
    if len(xs) >= 20:
        ax.plot(xs[19:], np.convolve(ys, np.ones(20)/20, mode='valid'),
                color='#143f59', label='20-epoch moving average')
    ax.set(xlabel='Training epoch', ylabel='Training loss')
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    save_fig(fig, dest)
    return xs[0], ys[0], xs[-1], ys[-1]


def plot_fronts(rows, dest):
    cvrp = [r for r in rows if r['task'] == 'CVRP' and len(r['_front'])]
    datasets = sorted({r['dataset'] for r in cvrp})
    if not datasets:
        return False
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.3 * len(datasets), 3.8),
                             squeeze=False, constrained_layout=True)
    for ax, ds in zip(axes[0], datasets):
        for row in cvrp:
            if row['dataset'] != ds:
                continue
            aug = row['augmentation']
            for source, style in ((row.get('_previous'), '--'), (row, '-')):
                if not source or not len(source['_front']):
                    continue
                front = source['_front']
                ax.plot(*front.T, style, marker='.', ms=3, lw=1.3,
                        color='#1d7282' if aug == 1 else '#be6532',
                        label=f"{aug}x / epoch {source['epoch']}")
        ax.set(title=f'{ds} CVRP100', xlabel='Mean total distance', ylabel='Mean longest route')
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.2)
    save_fig(fig, dest)
    return True


def plot_hv_history(history, destination):
    cases = [r for _, rows in history for r in rows if r['dataset'] == 'author' and r['task'] == 'CVRP'
             and r.get('optimizer_steps') is not None and r.get('mean_instance_hv') is not None]
    if not cases:
        return False
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    for aug in sorted({r['augmentation'] for r in cases}):
        runs = [r for r in cases if r['augmentation'] == aug]
        runs = [r for r in runs if protocol_key(r) == protocol_key(runs[-1])]
        ax.plot([r['optimizer_steps'] for r in runs], [100*r['mean_instance_hv'] for r in runs],
                marker='o', ms=4, label=f'{aug}x augmentation')
    ax.set(xlabel='Training optimizer steps', ylabel='Mean per-instance HV (%)', title='Author CVRP100 test set')
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    save_fig(fig, destination)
    return True


def epoch_report(directory, rows, log):
    first = rows[0]
    epoch, method = first['epoch'], first['method']
    def fname(r):
        return GROUP.get(r['dataset'], r['dataset'])
    pref_rows = []
    lines = [f'# {method} 第 {epoch} 轮论文协议评测', '',
             f"已写入 {len(rows)} 组题集与增强组合，累计训练优化步数 {first.get('optimizer_steps', '—')}。"
             '每行使用一组固定实例。逐实例 HV 先在每题的非支配集上求归一化面积，再跨题取均值，越大越好。', '',
             f"快照 `{first.get('validation_checkpoint') or '详见逐组 JSON'}`。"
             f" 权重 SHA-256 `{first.get('checkpoint_sha256') or '未记录'}`。",
             '', '[历史轮次](../REPORT.md) · [完整指标 CSV](metrics.csv) · [偏好均值 CSV](preference_means.csv)']
    if first.get('author_protocol'):
        lines += ['', f"评测协议 `{first['author_protocol']}`。"]
    if isinstance(first.get('author_source'), str) and first['author_source'].startswith('https://'):
        lines += ['', f"[作者实现和协议]({first['author_source']})"]
    for aug in sorted({r['augmentation'] for r in rows}):
        subset = [r for r in rows if r['augmentation'] == aug]
        lines += ['', f'## {aug} 倍增强', '',
                  'Δ 为本次与表中上一同协议轮次的逐实例 HV 差值，单位为百分点。'
                  '原表 HV 仅列作者 CVRP100 对应行，作为原单任务方法的文献参照。']
        hv_lines, end_lines, base_lines = [], [], []
        for r in subset:
            front, weights = r['_front'], r['_weights']
            archive = r.get('endpoint_type') == 'archive_extrema'
            key = f"{fname(r)} / {r['task']}"
            link = f"[{key}]({Path(r['result_file']).with_suffix('.json')})"
            hv_lines.append([link, '已见' if r['task'] in SEEN else '未见', r['instances'], r['preferences'],
                             r['pomo'], r['reference'], fmt(r.get('mean_instance_hv'), '.3%'),
                             fmt(r.get('mean_nds'), '.2f'), fmt(r.get('elapsed_seconds'), '.1f'),
                             r.get('previous_epoch', '—'), fmt(r.get('delta_hv_pp'), '+.3f'),
                             fmt(r.get('published_hv') if r['task'] == 'CVRP' and r['dataset']=='author' else None, '.3%')])
            end_lines.append([key, '归档极值' if archive else '偏好端点',
                              fmt(r.get('total_at_distance')), fmt(r.get('longest_at_distance')),
                              fmt(r.get('total_at_longest')), fmt(r.get('longest_at_longest')),
                              fmt(r.get('mean_front_hv'), '.3%'), r.get('mean_points_outside_reference', '—')])
            if any(r.get(k) is not None for k in ('solver_mean', 'pomo_mtl', 'mvmoe_4e')):
                base_lines.append([key, fmt(r.get('total_at_distance')), fmt(r.get('pomo_mtl')),
                                   fmt(r.get('mvmoe_4e')), fmt(r.get('solver_mean')), fmt(r.get('solver_gap_pct'))])
            for weight, point in zip(weights, front):
                pref_rows.append(dict(dataset=r['dataset'], task=r['task'], augmentation=aug,
                                      selection='archive_weighted_sum' if archive else 'policy_preferences',
                                      weight_total=weight[0], weight_longest=weight[1],
                                      mean_total=point[0], mean_longest=point[1]))
        md_table(lines, ('题集 / 任务', '分组', '题数', '偏好数', '起点数', 'HV 参考点', '逐实例 HV', '平均 NDS',
                         '求解秒数', '上次轮次', 'Δ', '原表 HV'), hv_lines)
        lines += ['', '### 两端点', '', '两项目标均越小越好。框外点数统计跨实例均值前沿中达到或越过参考框的偏好点。']
        if any(r.get('endpoint_type') == 'archive_extrema' for r in subset):
            lines += ['', 'NHDE 两端点分别逐题取最终档案中总距离最短、最长单车路程最短的路线，再求均值。'
                      '图和偏好 CSV 通过加权和从最终档案选点，用于展示其分布。']
        md_table(lines, ('题集 / 任务', '端点来源', '总距端·总距离', '总距端·最长路', '最长端·总距离',
                         '最长端·最长路', '均值前沿 HV', '框外点数'), end_lines)
        if base_lines:
            lines += ['', '### 同题总距离', '', '差距为逐题相对求解器总距离的百分比，越小越好。']
            md_table(lines, ('题集 / 任务', method, 'POMO-MTL', 'MVMoE/4E', '求解器', '相对求解器差距 %'), base_lines)
    if plot_fronts(rows, directory/'cvrp_fronts.png'):
        lines += ['', '## CVRP 前沿', '', '![CVRP 前沿](cvrp_fronts.png)']
    loss = plot_losses(log, epoch, directory/'train_loss.png')
    if loss:
        lines += ['', '## 训练损失', '',
                  f'记录从第 {loss[0]} 轮的 {loss[1]:.5f} 至第 {loss[2]} 轮的 {loss[3]:.5f}。',
                  '', '![训练损失](train_loss.png)']
    write_csv(directory/'metrics.csv', METRICS, rows)
    write_csv(directory/'preference_means.csv', ('dataset', 'task', 'augmentation', 'selection',
              'weight_total', 'weight_longest', 'mean_total', 'mean_longest'), pref_rows)
    lines += ['', '完整解和偏好在各组 NPZ 中，逐组 JSON 保存输入哈希、求解口径及快照信息。', '',
              ' · '.join(f"[{fname(r)} {r['task']} {r['augmentation']}×]({r['result_file']})" for r in rows)]
    write_md(directory/'REPORT.md', lines)


def build(root):
    previous, history = {}, []
    log = root.parent/'train.log'
    for directory in sorted(root.glob('epoch-*'), key=lambda p: int(p.name.split('-')[1])):
        cases = [p for p in sorted(directory.glob('a[18]/*.json')) if p.with_suffix('.npz').is_file()]
        if not cases:
            continue
        rows = [extract_case(p) for p in cases]
        for row in rows:
            old = previous.get(protocol_key(row))
            if old:
                row['_previous'] = old
                row['previous_epoch'] = old['epoch']
                if old.get('mean_instance_hv') is not None and row.get('mean_instance_hv') is not None:
                    row['delta_hv_pp'] = 100 * (row['mean_instance_hv'] - old['mean_instance_hv'])
        report = directory/'REPORT.md'
        if (not report.exists() or max(p.stat().st_mtime for p in cases) >= report.stat().st_mtime
                or (history and history[-1][0].stat().st_mtime > report.stat().st_mtime)):
            epoch_report(directory, rows, log)
        previous.update({protocol_key(r): r for r in rows})
        history.append((report, rows))
    if not history:
        print(f'No completed paper evaluations in {root}')
        return
    latest, last_rows = history[-1]
    lines = [f"# {last_rows[0]['method']} 论文协议评测", '',
             f"最新快照为[第 {last_rows[0]['epoch']} 轮]({latest.relative_to(root)})，已汇总 {len(last_rows)} 组题集与增强组合。"
             '各轮报告分别列出 1 倍与 8 倍增强的已完成结果。']
    write_csv(root/'history.csv', METRICS, [r for _, rows in history for r in rows])
    lines += ['', '[全部轮次逐任务指标](history.csv)']
    if plot_hv_history(history, root/'author_hv.png'):
        lines += ['', '![作者 CVRP100 逐实例 HV 随训练优化步数变化](author_hv.png)']
    md_table(lines, ('训练轮次', '累计训练优化步', '1 倍已出组数', '8 倍已出组数'),
             [[f"[第 {rs[0]['epoch']} 轮]({p.relative_to(root)})", rs[0].get('optimizer_steps', '—'),
               sum(r['augmentation']==1 for r in rs), sum(r['augmentation']==8 for r in rs)] for p, rs in reversed(history)])
    write_md(root/'REPORT.md', lines)
    print(root/'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='paper-validation directory containing epoch-XXXX/a1 and a8')
    root = parser.parse_args().directory
    with (root/'.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(root)
