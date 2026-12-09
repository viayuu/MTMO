"""Run one Bi-CVRP50 experiment on the visible GPU, including validation and test."""
import argparse
from datetime import datetime
from fcntl import LOCK_EX, LOCK_NB, flock
import hashlib
import json
from pathlib import Path
import subprocess
import sys


SOURCE = Path(__file__).resolve().parent
SCHEMES = {
    3: ('dual_history', 'none'),
    2: ('original', 'branch'),
    1: ('original', 'replay'),
    5: ('dual_history', 'branch'),
}
ABLATIONS = ('no_po', 'no_adapter', 'no_sampling')
ENDPOINTS = {'E6': 'original', 'E6+E7': 'anchor', 'E6+E9': 'conflict'}


def write_json(path, document):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(document, indent=2) + '\n')
    tmp.replace(path)


def run(args, folder):
    dev = (args.dev_data or args.group / 'dev64.pt').resolve()
    training = folder / 'training'
    e4 = args.scheme == 'E4'
    decoder, supervision = SCHEMES.get(args.scheme, (ENDPOINTS.get(args.scheme, 'original'), 'none'))
    config = dict(scheme=args.scheme, decoder=decoder, supervision=supervision, seed=args.seed,
                  epochs=args.epochs, episodes=args.episodes, batch_size=args.batch_size,
                  dev_sha256=hashlib.sha256(dev.read_bytes()).hexdigest())
    if e4:
        config['encoder'] = 'dual_summary'
    if args.scheme in ENDPOINTS:
        config.update(endpoint_sampling=True, official_batch_size=args.eval_batch_size)
    if args.scheme in ABLATIONS:
        omit = args.scheme.removeprefix('no_')
        config.update(omit=omit, loss='reinforce' if omit == 'po' else 'po', adapters=omit != 'adapter',
                      preference_sampling='dirichlet_1_1' if omit == 'sampling' else 'stratified_adaptive')
    if supervision != 'none':
        config.update(aux_weight=args.aux_weight, aux_beta=args.aux_beta)
    config_path = folder / 'settings.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f'Restart settings differ from {config_path}')
    write_json(config_path, config)

    def status(stage, epoch, **extra):
        record = dict(scheme=args.scheme, stage=stage, epoch=epoch,
                      updated_at=datetime.now().astimezone().isoformat(timespec='seconds'), **extra)
        write_json(folder / 'status.json', record)
        print(json.dumps(record), flush=True)

    def execute(stage, epoch, cmd):
        status(stage, epoch)
        with (folder / 'slot.log').open('a') as log:
            print(datetime.now().astimezone().isoformat(), *cmd, file=log, flush=True)
            result = subprocess.run([sys.executable, '-u', *map(str, cmd)], cwd=SOURCE,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            status('failed', epoch, failed_stage=stage, returncode=result.returncode)
            raise subprocess.CalledProcessError(result.returncode, cmd)

    milestones = sorted({1, args.epochs, *range(5, args.epochs + 1, 5)})
    for epoch in milestones:
        ckpt = training / f'checkpoint_mocvrp-{epoch}.pt'
        report = folder / 'validation' / f'epoch-{epoch:03d}.json'
        if report.exists() and (epoch != args.epochs or ckpt.exists()):
            continue
        if not ckpt.exists():
            cmd = ['train.py', 'po', '--decoder', decoder, '--supervision', supervision,
                   '--epochs', epoch, '--episodes', args.episodes, '--batch-size', args.batch_size,
                   '--seed', args.seed, '--device', args.device, '--output', training]
            if e4:
                cmd.extend(['--encoder', config['encoder']])
            if args.scheme in ENDPOINTS:
                cmd.append('--endpoint-sampling')
            if args.scheme in ABLATIONS:
                cmd.extend(['--omit', config['omit']])
            if supervision != 'none':
                cmd.extend(['--aux-weight', args.aux_weight, '--aux-beta', args.aux_beta])
            checkpoints = {int(p.stem.split('-')[-1]): p for p in training.glob('checkpoint_mocvrp-*.pt')}
            previous = max((n for n in checkpoints if n < epoch), default=0)
            if previous:
                cmd.extend(['--resume', checkpoints[previous]])
            execute('training', epoch, cmd)
        if not report.exists():
            execute('validation', epoch, ['evaluate.py', 'po', ckpt, '--dev-data', dev, '--preferences', 21,
                                          '--augmentations', 1, '--batch-size', args.eval_batch_size,
                                          '--device', args.device, '--output', report])
    final = folder / 'evaluation.json'
    if not final.exists():
        execute('official_test', args.epochs, ['evaluate.py', 'po', ckpt, '--save-front',
                                               '--batch-size', args.eval_batch_size, '--device', args.device,
                                               '--output', final])
    status('complete', args.epochs, report=str(final))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=Path)
    parser.add_argument('scheme', choices=[*map(str, SCHEMES), 'E4', *ABLATIONS, *ENDPOINTS])
    parser.add_argument('--dev-data', type=Path)
    parser.add_argument('--aux-weight', type=float, default=1.)
    parser.add_argument('--aux-beta', type=float, default=.03)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--episodes', type=int, default=100_000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int, default=200,
                        help='Instances per evaluation batch (WE-CA Bi-CVRP50 uses 200)')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.batch_size, args.eval_batch_size) < 1:
        parser.error('training and evaluation sizes must be positive')
    if args.scheme.isdigit():
        args.scheme = int(args.scheme)
    folder = args.group.resolve() / (f'plan{args.scheme}' if isinstance(args.scheme, int) else args.scheme)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'slot.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        run(args, folder)


if __name__ == '__main__':
    main()
