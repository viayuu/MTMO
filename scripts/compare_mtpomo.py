"""Print a paired four-solver HV table from four test.py summary.json files."""
import argparse
import json
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    methods = ('WE', 'EMNH', 'NHDE', 'POCCO')
    for method in methods:
        parser.add_argument('--' + method.lower(), type=Path, required=True, metavar='SUMMARY')
    args = parser.parse_args()
    runs = [json.loads(getattr(args, m.lower()).read_text()) for m in methods]
    protocol = ('task', 'seen', 'n', 'reference', 'instances', 'preferences',
                'augmentation', 'pomo', 'data_sha256')
    tables = []
    for method, run in zip(methods, runs):
        expected = {'WE': 'WE-CA', 'POCCO': 'POCCO-C'}.get(method, method)
        if run['method'] != expected:
            parser.error(f"{method} input identifies itself as {run['method']}")
        if (run['objective'], run['selection']) != (runs[0]['objective'], runs[0]['selection']):
            parser.error(f'{method} uses a different objective or selection rule')
        table = {row['task']: row for row in run['tasks']}
        if tables:
            if table.keys() != tables[0].keys():
                parser.error(f'{method} covers different tasks')
            for task, row in table.items():
                mismatch = [key for key in protocol if row[key] != tables[0][task][key]]
                if mismatch:
                    parser.error(f"{method} {task}: different {', '.join(mismatch)}")
        tables.append(table)
    print('| VRP | Group | ' + ' | '.join(methods) + ' |')
    print('|---|---|' + '---:|' * len(methods))
    for task, ref in tables[0].items():
        label = 'seen' if ref['seen'] else 'unseen'
        cells = [f"{100 * table[task]['mean_front_hv']:.3f}%" for table in tables]
        print(f"| {task} | {label} | " + ' | '.join(cells) + ' |')
    for seen, label in ((True, 'seen'), (False, 'unseen')):
        tasks = [task for task, row in tables[0].items() if row['seen'] == seen]
        if tasks:
            cells = [f"{100 * mean(table[t]['mean_front_hv'] for t in tasks):.3f}%" for table in tables]
            print(f'| Mean | {label} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
