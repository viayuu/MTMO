"""Prepare the selected coefficients and run one of the four dedicated GPU slots."""
import argparse
from datetime import datetime
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
import subprocess
import sys
import time

from run_objective_slot import SCHEMES, SOURCE, write_json


def flow(group, scheme, folder):
    stage = None

    def status(name, **details):
        nonlocal stage
        stage = name
        record = dict(scheme=scheme, stage=name,
                      updated_at=datetime.now().astimezone().isoformat(timespec='seconds'), **details)
        write_json(folder / 'flow-status.json', record)
        print(json.dumps(record), flush=True)

    def call(*command):
        subprocess.run([sys.executable, '-u', *map(str, command)], cwd=SOURCE, check=True)

    try:
        method = SCHEMES[scheme][1]
        chosen = group / 'calibration' / method / 'selection.json'
        if scheme == 5:
            reference = group / 'reference'
            if not (reference / 'official.json').exists():
                status('reference_test')
                call('evaluate.py', 'po', reference / 'experiment3.pt', '--batch-size', 100,
                     '--save-front', '--output', reference / 'official.json')
            dependency = group / 'plan2' / 'flow-status.json'
            while not chosen.exists():
                state = json.loads(dependency.read_text()) if dependency.exists() else {}
                waiting = 'waiting_for_plan2_retry' if state.get('stage') == 'failed' else 'waiting_for_branch_selection'
                if stage != waiting:
                    status(waiting, dependency=str(chosen))
                time.sleep(15)
        elif method != 'none' and not chosen.exists():
            status('calibration', supervision=method)
            call('select_aux.py', group, method)
        args = []
        settings = {}
        if method != 'none':
            settings = json.loads(chosen.read_text())['selected']
            args = ['--aux-weight', settings['aux_weight'], '--aux-beta', settings['aux_beta']]
        status('running_slot', **settings)
        call('run_objective_slot.py', group, scheme, *args)
        status('complete', report=str(folder / 'evaluation.json'))
    except Exception as error:
        status('failed', failed_stage=stage, error=str(error))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=Path)
    parser.add_argument('scheme', type=int, choices=SCHEMES)
    args = parser.parse_args()
    group = args.group.resolve()
    folder = group / f'plan{args.scheme}'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'flow.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        flow(group, args.scheme, folder)
