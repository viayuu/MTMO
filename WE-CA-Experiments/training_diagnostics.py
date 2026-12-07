"""Windowed PO training measurements. All label counts keep their denominators."""
import json
from collections import Counter
from time import perf_counter

import torch


def grad_norm(gradients):
    return torch.stack([g.norm() for g in gradients if g is not None]).norm()


class TrainingDiagnostics:
    def __init__(self, path, interval, device, completed_epoch):
        self.path, self.interval, self.device = path, interval, device
        self.epoch = completed_epoch + 1
        self.batch = self.batches = self.graphs = 0
        self.sums = Counter()
        # A restart replays any windows beyond the last restored checkpoint.
        if completed_epoch and path.exists():
            with path.open('rb+') as f:
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if not line.endswith(b'\n') or json.loads(line)['epoch'] > completed_epoch:
                        f.truncate(pos)
                        break

    def start_batch(self):
        if self.batches == 0:
            if self.device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(self.device)
            self.started = perf_counter()
        return self.batches == 0  # one gradient measurement per window

    def record(self, batch_size, stats):
        # Transfer small scalars together; losses are batch means, label counts are sums.
        values = torch.stack([v.detach() for v in stats.values()]).tolist()
        for key, value in zip(stats, values):
            self.sums[key] += value * batch_size if key.endswith('_loss') else value
        self.graphs += batch_size
        self.batch += 1
        self.batches += 1
        if self.batch == 1 or self.batch % self.interval == 0:
            self.flush()

    def flush(self):
        if not self.batches:
            return
        row = dict(epoch=self.epoch, batch=self.batch, batches=self.batches, graphs=self.graphs,
                   batch_seconds=(perf_counter() - self.started) / self.batches,
                   peak_cuda_mib=(torch.cuda.max_memory_allocated(self.device) / 2**20
                                  if self.device.type == 'cuda' else None),
                   grad_batch=self.batch - self.batches + 1)
        for key, value in self.sums.items():
            if key.endswith('_loss'):
                row[key] = value / self.graphs
            elif key.endswith('_norm'):
                row[key] = value
            else:
                row[key] = int(value)
        if 'replay_conflict_pairs' in row:
            row['replay_conflict_graph_fraction'] = row['replay_conflict_graphs'] / self.graphs
            row['replay_conflict_pairs_per_graph'] = row['replay_conflict_pairs'] / self.graphs
        if 'branch_pairs' in row:
            for name in ('D_strict', 'M_strict', 'both_strict', 'depot_customer', 'customer_customer'):
                row[f'branch_{name}_fraction'] = (row[f'branch_{name}'] / row['branch_pairs']
                                                  if row['branch_pairs'] else None)
            row['branch_flip_fraction'] = (row['branch_flips'] / row['branch_both_strict']
                                           if row['branch_both_strict'] else None)
        with self.path.open('a') as f:
            f.write(json.dumps(row) + '\n')
        self.batches = self.graphs = 0
        self.sums.clear()
