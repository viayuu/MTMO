"""Execute the frozen MTMO preset on the GPUs visible to the launcher."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def train_command(train, code, run, gpus):
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}',
           str(code / 'train.py'), '--run_dir', str(run / 'training'), '--problem', train['problem'],
           '--problem_size', str(train['problem_size']), '--pomo_size', str(train['pomo_size']),
           '--epochs', str(train['epochs']), '--train_episodes', str(train['instances_per_epoch']),
           '--train_batch_size', str(train['global_batch']), '--seed', str(train['seed']),
           '--lr', str(train['learning_rate']), '--weight_decay', str(train['weight_decay']),
           '--gamma', str(train['gamma']), '--milestones', *map(str, train['milestones'])]
    checkpoint = run / 'training/latest.pt'
    if checkpoint.is_file():
        cmd += ['--checkpoint', str(checkpoint)]
    return cmd


def evaluation_commands(evaluation, root, code, run, gpus, rank):
    for method in evaluation['methods']:
        for aug in evaluation['augmentations']:
            cmd = [sys.executable, str(code / 'test.py'), '--method', method, '--assets_root', str(root),
                   '--data_root', str(root / 'Routing-MVMoE/data'), '--output', str(run / 'evaluation'),
                   '--problem_sizes', *map(str, evaluation['problem_sizes']),
                   '--test_episodes', str(evaluation['instances_per_task_size']), '--preferences', str(evaluation['preferences']),
                   '--seed', str(evaluation['seed']), '--aug_factor', str(aug), '--gpu_id', str(rank),
                   '--num_shards', str(gpus), '--shard_index', str(rank)]
            if method == 'mtmo':
                cmd += ['--checkpoint', str(run / 'training/latest.pt')]
            yield cmd


def main(root, run, gpus):
    protocol = json.loads((run / 'protocol.json').read_text())
    code = run / 'source/MTMO'

    def status(stage, state='running'):
        temp = run / 'status.json.tmp'
        temp.write_text(json.dumps(dict(stage=stage, status=state)) + '\n')
        temp.replace(run / 'status.json')

    def evaluate(rank):
        with (run / 'evaluation' / f'shard-{rank}.log').open('a') as log:
            for cmd in evaluation_commands(protocol['evaluation'], root, code, run, gpus, rank):
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

    stage = 'training'
    try:
        status(stage)
        with (run / 'training.log').open('a') as log:
            subprocess.run(train_command(protocol['training'], code, run, gpus), stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        stage = 'evaluation'
        status(stage)
        (run / 'evaluation').mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=gpus) as pool:
            list(pool.map(evaluate, range(gpus)))
        stage = 'report'
        status(stage)
        subprocess.run([sys.executable, str(run / 'source/scripts/report_mtmo.py'), '--run_dir', str(run)], check=True)
        status('complete', 'complete')
    except (OSError, subprocess.CalledProcessError, KeyboardInterrupt):
        status(stage, 'failed')
        raise


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
