"""Small development-only coefficient screen for the two PO supervision methods."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


SOURCE = Path(__file__).resolve().parent


def select(group, method):
    folder = group / 'calibration' / method
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    # Match all four starts, online graphs, preference sampler, budget and validation set.
    for beta in ((.03, .10) if method == 'branch' else (.03, .015)):
        for weight in (1., .5):
            run = folder / f'w{weight:g}_b{beta:g}'
            run.mkdir(exist_ok=True)
            ckpt = run / 'checkpoint_mocvrp-1.pt'
            report = run / 'validation.json'
            with (run / 'pilot.log').open('a') as log:
                if not ckpt.exists():
                    subprocess.run([sys.executable, '-u', 'train.py', 'po', '--supervision', method,
                                    '--aux-beta', str(beta), '--aux-weight', str(weight), '--epochs', '1',
                                    '--episodes', '8192', '--batch-size', '64', '--seed', '2023',
                                    '--output', str(run)], cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT, check=True)
                if not report.exists():
                    subprocess.run([sys.executable, '-u', 'evaluate.py', 'po', str(ckpt),
                                    '--dev-data', str(group / 'dev64.pt'), '--preferences', '11',
                                    '--augmentations', '1', '--batch-size', '64', '--output', str(report)],
                                   cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT, check=True)
            metrics = json.loads(report.read_text())['results']['1x']
            rows = [json.loads(line) for line in (run / 'diagnostics.jsonl').read_text().splitlines()]
            results.append(dict(weight=weight, beta=beta, hv=metrics['mean_hv'], D=metrics['mean_D'],
                                M=metrics['mean_M'], gradient_samples=[
                                    [r['main_grad_norm'], r['weighted_aux_grad_norm']] for r in rows]))
            print(method, results[-1], flush=True)
    # Equal importance for the front and both endpoints. Sum midranks, including ties.
    for row in results:
        score = 0.
        for metric, sign in [('hv', -1), ('D', 1), ('M', 1)]:
            value = sign * row[metric]
            score += 1 + sum(sign * x[metric] < value for x in results)
            score += (sum(x[metric] == row[metric] for x in results) - 1) / 2
        row['rank_sum'] = score
    best = min(results, key=lambda x: (x['rank_sum'], -x['hv'], x['weight'], abs(x['beta']-.03)))
    selection = dict(method=method, instances_per_candidate=8192, seed=2023, dev_seed=59137,
                     rule='sum of HV, D and M midranks; ties by HV, lower weight, beta closest to .03',
                     candidates=results, selected=dict(aux_weight=best['weight'], aux_beta=best['beta']))
    dest = folder / 'selection.json'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(selection, indent=2, allow_nan=False) + '\n')
    tmp.replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=Path)
    parser.add_argument('method', choices=('replay', 'branch'))
    args = parser.parse_args()
    select(args.group.resolve(), args.method)
