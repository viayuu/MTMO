"""Evaluate saved MTPOMO checkpoints using each method's published inference protocol."""
import argparse
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


TASKS = ('CVRP', 'OVRP', 'VRPB', 'VRPL', 'VRPTW', 'OVRPTW', 'OVRPB', 'OVRPL',
         'VRPBL', 'VRPBTW', 'VRPLTW', 'OVRPBL', 'OVRPBTW', 'OVRPLTW', 'VRPBLTW', 'OVRPBLTW')


def training_checkpoint(root, epoch, checkpoint_dir):
    filename = f'epoch-{epoch}.pt'
    if checkpoint_dir is not None:
        path = checkpoint_dir / filename
        return path if path.is_file() else None
    matches = list(root.glob(f'[0-9]*/{filename}'))
    if len(matches) > 1:
        raise ValueError(f'Multiple training directories under {root}; specify --checkpoint-dir')
    return matches[0] if matches else None


def run(command, output, env, expected):
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [str(x) for x in command]
    with output.open('a', buffering=1) as log:
        print(shlex.join(command), file=log, flush=True)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
        for path in expected:
            if not path.is_file():
                print(f'Missing expected result {path}', file=log)
                raise FileNotFoundError(path)


def retry(action, log):
    while True:
        try:
            action()
            return
        except (OSError, subprocess.CalledProcessError) as exc:
            logging.error('%s. See %s. Retrying in 60s.', exc, log)
            time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=['WE', 'EMNH', 'NHDE', 'POCCO'])
    parser.add_argument('method_run', type=Path)
    parser.add_argument('eval_source_root', type=Path, help='evaluation code snapshot')
    parser.add_argument('--train-source', type=Path, help='frozen MTPOMO-EMNH folder for interim adaptation')
    parser.add_argument('--checkpoint-dir', type=Path, help='exact training directory containing epoch-*.pt')
    parser.add_argument('--author-data', type=Path, required=True, help='published CVRP100 testdata .pt')
    parser.add_argument('--data-root', type=Path, required=True, help='Routing-MVMoE/data for the 16-task evaluation')
    parser.add_argument('--final', action='store_true', help='only the last checkpoint, on the assigned visible GPU')
    args = parser.parse_args()
    root = args.method_run.resolve()
    source = args.eval_source_root.resolve()
    engine = source / 'scripts' / 'evaluate_mtpomo_paper.py'
    author_data = args.author_data.resolve()
    data_root = args.data_root.resolve()
    train = (args.train_source or root.parent / 'source' / f'MTPOMO-{args.method}').resolve()
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir else None
    if args.method == 'EMNH':
        checkpoint_dir = checkpoint_dir or root / 'meta'
        schedule = [20, 760, 1500, 2260, 3000]
    else:
        schedule = [1, 50, 100, 150, 200]

    validation = root / 'paper-validation'
    validation.mkdir(parents=True, exist_ok=True)
    log_file = validation / ('final-watch.log' if args.final else 'watch.log')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler()])
    device = 'cuda' if args.final else 'cpu'
    env = os.environ.copy()
    if not args.final:
        env['CUDA_VISIBLE_DEVICES'] = ''
    epochs = schedule[-1:] if args.final else schedule[:-1]
    logging.info('%s %s, checkpoint epochs %s, sources %s', args.method, device, epochs, source)

    for epoch in epochs:
        logging.info('Waiting for %s epoch %d', args.method, epoch)
        while (checkpoint := training_checkpoint(root, epoch, checkpoint_dir)) is None:
            time.sleep(30)
        directory = validation / f'epoch-{epoch:04d}'
        policy = checkpoint
        if args.method == 'EMNH':
            if args.final:
                policy = root / 'finetune' / 'adapted.pt'
                logging.info('Waiting for official final adaptation at %s', policy)
                while not policy.exists():
                    time.sleep(30)
            else:
                adapt = directory / 'finetune'
                policy = adapt / 'adapted.pt'
                if not policy.is_file():
                    logging.info('Adapting %s on CPU: depth 6, 101 weights, 20 steps per child, batch 64', checkpoint)
                    log = adapt / 'adapt.log'
                    command = [sys.executable, '-u', train / 'train.py', '--mode', 'finetune', '--checkpoint',
                               checkpoint, '--run_dir', adapt, '--hierarchy_depth', 6, '--preferences', 101,
                               '--finetune_steps', 20, '--train_batch_size', 64, '--seed', 1234, '--no_cuda']
                    retry(lambda: run(command, log, env, [policy]), log)

        for dataset in (('author', 'mvmoe') if args.final else ('author',)):
            tasks = TASKS if dataset == 'mvmoe' else ('CVRP',)
            for augmentation in (1, 8):
                out = directory / f'a{augmentation}'
                cases = [out / f'{dataset}-{task}.json' for task in tasks]
                if all(case.is_file() for case in cases):
                    continue
                if args.final:
                    batch = 32 if augmentation == 1 else 8
                else:
                    batch = 16 if augmentation == 1 else 4
                log = out / f'{dataset}.log'
                logging.info('Evaluating %s epoch %d %s augmentation %d on %s. Log %s',
                             args.method, epoch, dataset, augmentation, device, log)
                command = [sys.executable, '-u', engine, args.method, policy, out, '--training-checkpoint', checkpoint,
                           '--dataset', dataset, '--augmentation', augmentation, '--device', device, '--batch-size', batch,
                           '--author-data', author_data, '--data-root', data_root, '--model-root', source]
                retry(lambda: run(command, log, env, cases), log)
    logging.info('Completed all scheduled evaluations for %s (%s)', args.method, device)


if __name__ == '__main__':
    main()
