"""Evaluate saved N=100 training checkpoints on the fixed 16-task monitoring set."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


def evaluate(method, epoch, checkpoint, directory, source, data, adapted=None):
    directory.mkdir(parents=True, exist_ok=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if state['epoch'] != epoch:
        raise ValueError(f'Expected epoch {epoch} in {checkpoint}')
    steps = max(int(s['step']) for s in state['optimizer_state_dict']['state'].values() if 'step' in s)
    del state
    progress = dict(epoch=epoch, optimizer_steps=steps, training_checkpoint=str(checkpoint))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    policy = adapted or checkpoint
    with (directory / 'evaluation.log').open('a', buffering=1) as log:
        def run(script, *args):
            command = [sys.executable, '-u', script, *(str(arg) for arg in args)]
            print(command, file=log, flush=True)
            subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)

        if method == 'EMNH' and adapted is None:
            adapt = directory / 'probe'
            run('train.py', '--mode', 'finetune', '--checkpoint', checkpoint, '--run_dir', adapt,
                '--hierarchy_depth', 2, '--preferences', 5, '--finetune_steps', 6,
                '--train_batch_size', 4, '--seed', 2023, '--no_cuda')
            policy = adapt / 'adapted.pt'
            progress['emnh_probe'] = dict(depth=2, preferences=5, steps_per_child=6, batch_size=4, seed=2023)
        if adapted is not None:
            progress['full_adapted_checkpoint'] = str(adapted)
        (directory / 'progress.json').write_text(json.dumps(progress, indent=2) + '\n')
        run('test.py', '--checkpoint', policy, '--problem', 'ALL', '--problem_size', 100,
            '--pomo_size', 100, '--preferences', 5, '--test_episodes', 16, '--test_batch_size', 16,
            '--aug_factor', 1, '--seed', 2024, '--data_root', data, '--references', data / 'references.json',
            '--output', directory, '--no_cuda')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['WE', 'EMNH', 'NHDE', 'POCCO'])
    parser.add_argument('method_run', type=Path, help='output directory given to train_mtpomo_n100.sh')
    parser.add_argument('data_root', type=Path, help='output of prepare_mtpomo_validation.py')
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='repository or training source snapshot containing the four model directories')
    args = parser.parse_args()
    method = args.method
    root = args.method_run.resolve()
    data = args.data_root.resolve()
    if not (data / 'references.json').is_file():
        parser.error(f'Validation set not prepared in {data}')
    source = args.source_root.resolve() / f'MTPOMO-{method}'
    validation = root / 'validation'
    if method == 'EMNH':
        epochs = [20, *range(80, 3001, 80), 3000]
    else:
        epochs = [1, *range(5, 201, 5)]

    for epoch in epochs:
        directory = validation / f'epoch-{epoch:04d}'
        while not (directory / 'summary.json').is_file():
            checkpoint = next(root.glob(f'*/epoch-{epoch}.pt'), None)
            if checkpoint is None:
                time.sleep(30)
                continue
            print(f'Evaluating {method} epoch {epoch} from {checkpoint}', flush=True)
            try:
                evaluate(method, epoch, checkpoint, directory, source, data)
            except (EOFError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
                print(f'Epoch {epoch}: {exc}. Retrying in 60 seconds. See {directory}/evaluation.log.', flush=True)
                time.sleep(60)
        subprocess.run([sys.executable, Path(__file__).with_name('report_mtpomo_validation.py'), validation],
                       check=True)
        print(f'Report updated for {method} epoch {epoch}', flush=True)

    if method == 'EMNH':
        full = root / 'finetune' / 'adapted.pt'
        while not full.exists():
            time.sleep(30)
        output = validation / 'final-adapted'
        if not (output / 'summary.json').exists():
            evaluate(method, 3000, root / 'meta' / 'epoch-3000.pt', output, source, data, adapted=full)
        print(f'Full EMNH adaptation evaluated on the same validation set: {output}', flush=True)


if __name__ == '__main__':
    main()
