"""Run the published-weight check (4), then the from-scratch WE-CA experiment (5)."""
import argparse
import hashlib
import importlib
import json
import multiprocessing
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
CVRP = HERE.parent / 'WE-CA/WE-CA/MOCVRP'
MODELS = {
    'fixed': ('POMO', 'train_mocvrp_n50', 'train_cvrp_n50', 'official'),
    'unified': ('POMO-U', 'train_mocvrp', 'train_cvrp_mix', 'unified'),
}


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def add_gap_metrics(report):
    # The paper reports gaps relative to fixed WE-CA-Aug and prints HV to 4 decimals.
    ref = next(r['observed_hv'] for r in report['rows'] if r['case'] == 'fixed-8x')
    for r in report['rows']:
        hv = r['observed_hv']
        r['observed_gap_pct'] = 100 * (ref - hv) / ref
        rounded_ref = round(ref, 4)
        r['gap_at_table_precision_pct'] = round(100 * (rounded_ref - round(hv, 4)) / rounded_ref, 2)


def train_official(name, output, device):
    # This process imports only the matching upstream tree; POMO and POMO-U use identical module names.
    import torch

    folder, entrypoint, _, _ = MODELS[name]
    sys.path.insert(0, str(CVRP / folder))
    config = importlib.import_module(entrypoint)
    config.trainer_params.update(use_cuda=device.startswith('cuda'),
                                 cuda_device_num=torch.device(device).index or 0)
    config.logger_params['log_file']['filepath'] = str(output)
    config.create_logger(**config.logger_params)
    params = dict(model_params=config.model_params, optimizer_params=config.optimizer_params,
                  trainer_params=config.trainer_params)
    if name == 'fixed':
        params['env_params'] = config.env_params
    # The authors' scratch configuration has model_load.enable=False.
    config.Trainer(**params).run()


def ensure_training(name, output, device):
    path = output / 'checkpoint_mocvrp-200.pt'
    if not path.is_file():
        worker = multiprocessing.get_context('spawn').Process(target=train_official, args=(name, output, device))
        worker.start()
        worker.join()
        if worker.exitcode or not path.is_file():
            raise RuntimeError(f'{name} training did not produce the epoch-200 checkpoint in {output}')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('published', 'scratch'))
    parser.add_argument('--output', type=Path, default=HERE / 'runs/paper',
                        help='Shared output root for experiments 4 and 5')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=200,
                        help='Serial evaluation instance batch size (official: 200)')
    parser.add_argument('--preference-batch', type=int, default=4,
                        help='Concurrent weights for the reconstructed Table 7 timing')
    parser.add_argument('--include-unified-training', action='store_true',
                        help='Also train WE-CA-U with the official random 20–100 training sizes')
    args = parser.parse_args()
    if args.include_unified_training and args.phase != 'scratch':
        parser.error('--include-unified-training applies to scratch only; published evaluates both models')
    root = args.output.resolve()
    tables = json.loads((HERE / 'paper_tables.json').read_text())
    published = {}
    if args.phase == 'scratch':
        if not (root / 'published/report.json').is_file():
            parser.error(f'Complete published first with the same --output {root}')
        previous = json.loads((root / 'published/report.json').read_text())
        published = {row['case']: row['observed_hv'] for row in previous['rows']}
    models = ['fixed', 'unified'] if args.phase == 'published' or args.include_unified_training else ['fixed']
    out = root / args.phase
    out.mkdir(parents=True, exist_ok=True)
    from evaluate import evaluate
    from parallel_timing import measure_parallel
    import torch

    report = dict(phase=args.phase, protocol=tables['protocol'], rows=[], models={},
                  serial_instance_batch=args.batch_size, device=args.device,
                  hardware=torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else 'CPU')
    for name in models:
        folder, _, result_dir, variant = MODELS[name]
        if args.phase == 'published':
            path = CVRP / folder / 'result' / result_dir / 'checkpoint_mocvrp-200.pt'
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha != tables['protocol'][f'{name}_checkpoint_sha256']:
                raise ValueError(f'Published checkpoint hash mismatch: {path}')
        else:
            path = ensure_training(name, out / name / 'training', args.device)
        result = evaluate(path, variant=variant, device=args.device, batch_size=args.batch_size,
                          augmentations=(1, 8))
        write_json(out / f'{name}.json', result)
        report['models'][name] = str(path)
        for case in tables['cases']:
            if case['id'].split('-')[0] != name:
                continue
            score = result['results'][f"{case['augmentation']}x"]
            hv = score['mean_hv']
            row = dict(case=case['id'], tables=case['tables'], paper_hv=case['hv'], observed_hv=hv,
                       hv_difference=hv - case['hv'], matches_paper_4dp=round(hv, 4) == case['hv'],
                       paper_gap_pct=case['gap'], paper_seconds=case['seconds'], observed_seconds=score['seconds'])
            if args.phase == 'scratch':
                row['published_checkpoint_hv'] = published[case['id']]
                row['scratch_minus_published_hv'] = hv - published[case['id']]
            report['rows'].append(row)
            print(f"{case['id']}: HV {hv:.6f} (paper {case['hv']:.4f}), "
                  f"time {score['seconds']:.2f}s", flush=True)
        if name == 'fixed':
            parallel = measure_parallel(path, device=args.device, preference_batch=args.preference_batch)
            report['table7'] = dict(paper=tables['parallel_timing'], parallel_local=parallel,
                                    serial_seconds=result['results']['1x']['seconds'],
                                    serial_hv=result['results']['1x']['mean_hv'],
                                    parallel_minus_serial_hv=parallel['normalized_hv'] - result['results']['1x']['mean_hv'])
    add_gap_metrics(report)
    write_json(out / 'report.json', report)
    print(out / 'report.json')


if __name__ == '__main__':
    main()
