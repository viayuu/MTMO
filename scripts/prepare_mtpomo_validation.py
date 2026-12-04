"""Extract fixed MTPOMO validation instances 201–216 from the published N=100 datasets."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path


# MVMoE rows in the MTMO2 epoch-5000 evaluation. Only the HV reference rectangles are reused.
REFERENCE_SOURCE = 'MTPOMO-PMOCO/results/mtmo2/validation/20261128_161315_epoch5000/metrics.csv'
REFERENCES = {
    'CVRP': [60, 3], 'OVRP': [34, 2], 'VRPB': [65, 3], 'VRPL': [60, 3],
    'VRPTW': [57, 3], 'OVRPTW': [32, 2], 'OVRPB': [38, 3], 'OVRPL': [33, 2],
    'VRPBL': [63, 3], 'VRPBTW': [60, 3], 'VRPLTW': [56, 3], 'OVRPBL': [37, 3],
    'OVRPBTW': [33, 2], 'OVRPLTW': [32, 2], 'VRPBLTW': [59, 3], 'OVRPBLTW': [33, 2],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_root', type=Path, help='Routing-MVMoE/data directory')
    parser.add_argument('output_dir', type=Path, help='separate directory used as test.py --data_root')
    args = parser.parse_args()
    source, output = args.data_root.resolve(), args.output_dir.resolve()
    if source == output:
        parser.error('choose a separate output directory to preserve the published data')

    tasks = {}
    for task in REFERENCES:
        relative = Path(task) / f'{task.lower()}100_uniform.pkl'
        original = (source / relative).read_bytes()
        rows = pickle.loads(original)
        subset = rows[200:216]
        if len(subset) != 16:
            raise ValueError(f'{source / relative} contains only {len(rows)} instances')
        payload = pickle.dumps(subset, protocol=4)
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        tasks[task] = dict(path=str(relative), source_instances=len(rows),
                           source_file_sha256=hashlib.sha256(original).hexdigest(),
                           subset_file_sha256=hashlib.sha256(payload).hexdigest())

    manifest = dict(source_root=str(source), problem_size=100, instances_per_task=16,
                    source_slice_zero_based='[200:216]', references_source=REFERENCE_SOURCE, tasks=tasks)
    (output / 'references.json').write_text(json.dumps(REFERENCES, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Prepared {len(tasks)} tasks × 16 instances in {output}')


if __name__ == '__main__':
    main()
