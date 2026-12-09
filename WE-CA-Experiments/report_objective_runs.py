"""Refresh a joint Markdown report for Bi-CVRP50 runs."""
import argparse
import csv
from datetime import datetime
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile


PLANS = {3: ('双查询＋历史', None), 2: ('分支', 'branch'),
         1: ('重放', 'replay'), 5: ('双查询＋历史＋分支', 'branch')}
ABLATIONS = {'no_po': ('恢复 REINFORCE', None), 'no_adapter': ('恢复原版编码器', None),
             'no_sampling': ('恢复 Dirichlet(1,1)', None)}
ENDPOINTS = {'E6': ('端点直接训练', None), 'E6+E7': ('端点直接训练＋按偏好组合解码参数', None)}
STAGES = {'training': '训练', 'validation': '开发集验证', 'official_test': '正式测试',
          'complete': '完成', 'failed': '运行失败', 'reference_test': '复测实验三正式基线',
          'waiting_for_branch_selection': '等待方案 2 的共享系数', 'waiting_for_plan2_retry': '等待方案 2 重试',
          'running_slot': '正式训练准备中', 'calibration': '辅助系数筛选', 'queued': '单卡排队'}


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def diagnostics(path):
    if not path.exists():
        return []
    with path.open('rb') as f:
        return [json.loads(line) for line in f if line.endswith(b'\n')]


def table(title, headers, rows):
    return [f'## {title}', '', '| ' + ' | '.join(headers) + ' |',
            '| ' + ' | '.join('---' for _ in headers) + ' |',
            *['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows], '']


def paired_interval(deltas):
    # All formal comparisons are on the same 200 instances (t_199, 0.975).
    d = mean(deltas)
    radius = 1.972 * stdev(deltas) / sqrt(len(deltas))
    return f'{d:+.6f} [{d-radius:+.6f}, {d+radius:+.6f}]'


def paired_changes(report, baseline, aug):
    if (report['dataset_sha256'], report['reference']) != (baseline['dataset_sha256'], baseline['reference']):
        raise ValueError('Paired reports use different test data or HV references')
    base = {row['instance']: row for row in baseline['results'][aug]['per_instance']}
    current = report['results'][aug]['per_instance']
    return [paired_interval([row[k] - base[row['instance']][k] for row in current]) for k in ('hv', 'D', 'M')]


def formal(path, single_batch=False):
    report = read(path)
    if report and (report['split'], report['instances'], report['preferences'],
                   set(report['results'])) != ('official_test', 200, 101, {'1x', '8x'}):
        raise ValueError(f'Unexpected final evaluation protocol in {path}')
    if report and single_batch and report.get('execution', {}).get('batch_size') != 200:
        raise ValueError(f'Expected a single evaluation batch of 200 in {path}')
    for aug, metrics in report.get('results', {}).items():
        samples = metrics['per_instance']
        if len(samples) != 200 or {s['instance'] for s in samples} != set(range(200)):
            raise ValueError(f'Incomplete per-instance results in {path} ({aug})')
        for k in ('hv', 'D', 'M'):
            if abs(mean(s[k] for s in samples) - metrics['mean_' + k]) > 1e-10:
                raise ValueError(f'Mean {k} differs from per-instance values in {path} ({aug})')
    return report


def render(group, e4=False, ablation=False, endpoints=False):
    reference_dir = group / 'reference'
    baseline_file = reference_dir / 'baselines.csv'
    hgs, pomo = {}, {'1x': {}, '8x': {}}
    if baseline_file.exists():
        with baseline_file.open() as f:
            for row in csv.DictReader(f):
                i = int(row['instance'])
                hgs[i] = float(row['hgs_total_distance'])
                for aug in pomo:
                    pomo[aug][i] = float(row[f'pomo50_{aug}_total_distance'])
        if set(hgs) != set(range(200)):
            raise ValueError(f'Expected 200 baseline IDs in {baseline_file}')
    reference = formal(reference_dir / 'official.json', single_batch=endpoints)
    progress, validation, timing, signals, quality, comparison = [], [], [], [], [], []
    final_reports = []
    endpoint_reports = {}
    if endpoints:
        weca = formal(reference_dir / 'weca50.json', single_batch=True)
        if weca:
            if reference and (weca['dataset_sha256'], weca['reference']) != (reference['dataset_sha256'], reference['reference']):
                raise ValueError('WE-CA-50 and E0 use different test data or HV references')
            final_reports.append(('WE-CA-50 发布权重', weca))
    if reference:
        final_reports.append(('已有实验三 PO', reference))
    phases = 0
    plans = {'E4': ('Encoder 双目标全局摘要', None)} if e4 else PLANS
    if ablation:
        plans = ABLATIONS
    if endpoints:
        plans = ENDPOINTS
        if (group / 'E6+E9').is_dir():
            plans = {**plans, 'E6+E9': ('端点直接训练＋目标取舍评分头', None)}
            plans = {key: value for key, value in plans.items() if (group / key).is_dir()}
    main_loss_only = ablation or endpoints
    for plan, (name, method) in plans.items():
        label = f'{plan} · {name}'
        folder = group / (f'plan{plan}' if isinstance(plan, int) else plan)
        hw = read(folder / 'hardware.json')
        status = read(folder / 'status.json')
        flow = read(folder / 'flow-status.json')
        settings = read(folder / 'settings.json')
        grid = group / 'calibration' / str(method)
        selected = read(grid / 'selection.json').get('selected', {}) if method else {}
        options = settings or selected
        coefficients = f"{options['aux_weight']:g} / {options['aux_beta']:g}" if 'aux_weight' in options else '—'
        if flow and (flow['stage'] != 'running_slot' or not status):
            status = flow
        stage = status.get('stage', '')
        phase = STAGES.get(stage, stage)
        if stage in ('training', 'validation'):
            phase += f" 至第 {status['epoch']} 轮" if stage == 'training' else f" 第 {status['epoch']} 轮"
        if stage == 'failed':
            phase += f"（{status.get('failed_stage', '')}）"
        if stage == 'calibration':
            complete = len(list(grid.glob('*/validation.json')))
            phase += f'（{complete}/4 个候选已验证）'
        if not phase:
            phase = '单卡排队' if ablation else '等待进程启动'
        if (folder / 'supervisor.failed').exists() and stage != 'complete':
            phase = f'[进程失败]({folder.name}/supervisor.log)'
        rows = diagnostics(folder / 'training/diagnostics.jsonl')
        graphs = sum(row['graphs'] for row in rows)
        train_time = sum(row['batches'] * row['batch_seconds'] for row in rows)
        latest = rows[-1] if rows else None
        if stage == 'training' and not rows:
            phase += '（首个训练窗口待写入）'
        checkpoint = max((int(path.stem.rsplit('-', 1)[1]) for path in (folder / 'training').glob('checkpoint_mocvrp-*.pt')), default=0)
        address = f"[{hw['node']} · {hw['gpu']} · {hw['uuid'][-8:]}]({folder.name}/hardware.json)" if hw else '待绑定'
        loss_name = 'REINFORCE' if plan == 'no_po' else 'PO'
        progress.append([label, phase, address, loss_name if main_loss_only else coefficients, checkpoint, f'{graphs:,}'])
        if latest:
            grad_key = 'weighted_aux_grad_norm'
            if 'branch_pairs' in latest:
                evidence = (f"D 有效 {latest['branch_D_strict']}/{latest['branch_pairs']}，"
                            f"M 有效 {latest['branch_M_strict']}/{latest['branch_pairs']}，"
                            f"胜者翻转 {latest['branch_flips']}/{latest['branch_both_strict']}")
            elif 'replay_conflict_pairs' in latest:
                evidence = (f"冲突题 {latest['replay_conflict_graphs']}/{latest['graphs']}，"
                            f"每题 {latest['replay_conflict_pairs_per_graph']:.1f} 对")
            else:
                evidence = loss_name
            values = [f'{latest[k]:.4f}' if k in latest else '—'
                      for k in ('main_loss', 'aux_D_loss', 'aux_M_loss', 'main_grad_norm', grad_key)]
            window = [label, f"{latest['epoch']} / {latest['batch']}"]
            signals.append(window + ([loss_name, values[0], values[3]] if main_loss_only else [*values, evidence]))

        val_paths = sorted((folder / 'validation').glob('epoch-*.json'))
        valid = [read(p) for p in val_paths]
        if valid:
            last = valid[-1]
            v = last['results']['1x']
            validation.append([label, f"[{last['epoch']}]({folder.name}/validation/{val_paths[-1].name})",
                               f"{v['mean_hv']:.6f}", f"{v['mean_D']:.6f}", f"{v['mean_M']:.6f}"])
        else:
            validation.append([label, '待验证', '—', '—', '—'])
        final = formal(folder / 'evaluation.json', single_batch=endpoints)
        if final:
            final_reports.append((label, final))
            if endpoints:
                endpoint_reports[plan] = final
            phases += 1
        peak = max((r['peak_cuda_mib'] for r in rows if r['peak_cuda_mib'] is not None), default=None)
        timing.append([label, f'{train_time/3600:.3f}' if rows else '—',
                       f"{latest['batch_seconds']:.3f}" if latest else '—',
                       f'{peak/1024:.2f}' if peak is not None else '—',
                       f"{sum(r['results']['1x']['seconds'] for r in valid):.1f}" if valid else '—',
                       *[f"{final['results'][a]['seconds']:.1f}" if final else '—' for a in pomo]])

    if hgs:
        hgs_mean = mean(hgs.values())
        for name, distances in [('HGS', {a: hgs for a in pomo}), ('POMO50 单目标专训', pomo)]:
            for a in pomo:
                d = mean(distances[a].values())
                quality.append([name, a, '—', f'{d:.6f}', f'{100*(d/hgs_mean-1):+.3f}%', '—'])
    for label, report in final_reports:
        for a, result in report['results'].items():
            d = result['mean_D']
            quality.append([label, a, f"{result['mean_hv']:.6f}", f'{d:.6f}',
                            f'{100*(d/hgs_mean-1):+.3f}%' if hgs else '—', f"{result['mean_M']:.6f}"])
            if not reference or report is reference or (endpoints and report is weca):
                continue
            current = {r['instance']: r for r in result['per_instance']}
            differences = paired_changes(report, reference, a)
            vs_pomo = paired_interval([current[i]['D'] - pomo[a][i] for i in current]) if hgs else '—'
            comparison.append([label, a, *differences, vs_pomo])

    title = 'E4 · Encoder 双目标全局摘要' if e4 else '四组实验'
    if ablation:
        title = '实验三逐项消融'
    if endpoints:
        title = ' 与 '.join(plans)
    lines = [f'# WE-CA Bi-CVRP50 {title}', '',
             f'更新于 {datetime.now().astimezone().isoformat(timespec="minutes")}，已取得 {phases}/{len(plans)} 份正式测试结果。', '']
    if ablation:
        lines += ['完整实验三使用 PO、三个 Adapter 和分层／自适应偏好采样。每组仅移除表中一项，均从头训练。', '']
    if endpoints:
        lines += ['各组均从头训练。每 6 批中纯 D、纯 M 各占 1 批，另外 4 批沿用分层／自适应采样。', '']
    lines += table('训练进度', ['方案', '当前阶段', 'GPU', '训练损失' if main_loss_only else '辅助权重 / β', '已保存轮次', '已记录训练题数'], progress)
    if signals:
        columns = (['损失类型', '主损失', '主梯度范数'] if main_loss_only else
                   ['主 PO', 'D 辅助', 'M 辅助', '主梯度范数', '加权辅助梯度范数', '标签覆盖'])
        lines += table('最近训练窗口', ['方案', '轮 / 窗口末批', *columns], signals)
        lines += ['损失为窗口均值，梯度范数取窗口首批。' if main_loss_only else
                  '损失为窗口均值，梯度范数取窗口首批。分支翻转比例的分母只含两个端点都分出胜负的动作对。', '']
    lines += table('最近一次独立开发集验证', ['方案', '轮次', '1× HV ↑', '1× 总路程 ↓', '1× 最长路线 ↓'], validation)
    lines += ['开发集固定 64 题、21 个偏好。' if main_loss_only else
              '开发集固定 64 题、21 个偏好。辅助系数筛选使用相同 64 题、11 个偏好，表中只列正式训练的周期验证。', '']
    lines += table('实测计算开销', ['方案', '训练步累计 h', '最近窗口 s/batch', '训练峰值 GiB', '开发集推理累计 s', '正式 1× 推理 s', '正式 8× 推理 s'], timing)
    lines += ['训练耗时累计已写入诊断窗口的步数乘平均步时，显存按 PyTorch 分配量计。验证和测试列为构造解的时间，数据加载、HV 归档及辅助系数筛选耗时另计。', '']
    lines += table('正式测试', ['方案', '增强', 'HV ↑', '纯 D ↓', 'HGS Gap ↓', '纯 M ↓'], quality)
    lines += ['正式测试固定作者 200 题、101 个偏好，归一化 HV 的参考点为 (45,4)。HGS Gap 取两个总路程均值之比减一。', '']
    if endpoints:
        lines += ['每个偏好将 200 题作为一个 batch，1× 和 8× 分别在每题 50 和 400 条候选中按加权和选解。', '']
    if comparison:
        lines += table('同题差值与区间', ['方案', '增强', 'ΔHV 对实验三 ↑', 'ΔD 对实验三 ↓', 'ΔM 对实验三 ↓', 'ΔD 对 POMO50 ↓'], comparison)
        lines += ['差值按本方案减对照计算。括号内为 200 个逐题差均值的 95% 配对 t 区间。每个方案只有一个训练种子，区间反映试题间变动，多组比较未作校正。', '']
    for name, report in endpoint_reports.items():
        if name == 'E6' or 'E6' not in endpoint_reports:
            continue
        rows = [[aug, *paired_changes(report, endpoint_reports['E6'], aug)] for aug in ('1x', '8x')]
        lines += table(f'{name} 减 E6 的同题差值与 95% 配对区间', ['增强', 'ΔHV ↑', 'ΔD ↓', 'ΔM ↓'], rows)
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--e4', action='store_true', help='Report the standalone E4 run')
    modes.add_argument('--ablation', action='store_true', help='Report all three leave-one-out runs')
    modes.add_argument('--endpoints', action='store_true', help='Report E6 and its architecture variants')
    args = parser.parse_args()
    group = args.group.resolve()
    content = render(group, args.e4, args.ablation, args.endpoints)
    with NamedTemporaryFile('w', dir=group, delete=False) as f:
        f.write(content)
    path = group / 'report.md'
    Path(f.name).replace(path)
    print(path)
