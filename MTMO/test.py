import argparse

import torch
from benchmark import SOURCE_ROOT
from Tester import Tester


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PMOCO-style evaluation on shared routing instances')
    parser.add_argument('--method', choices=['mtmo', 'pmoco', 'mvmoe'], default='mtmo')
    parser.add_argument('--checkpoint', help='MTMO checkpoint, or an explicit author checkpoint')
    parser.add_argument('--assets_root', default=str(SOURCE_ROOT), help='Repository containing the downloaded weights')
    parser.add_argument('--dataset', choices=['auto', 'pmoco', 'mvmoe'], default='auto')
    parser.add_argument('--output', required=True)
    parser.add_argument('--problem', default='ALL')
    parser.add_argument('--problem_sizes', nargs='+', type=int, default=[20, 50, 100, 200])
    parser.add_argument('--test_episodes', type=int, default=200)
    parser.add_argument('--test_batch_size', type=int, default=16)
    parser.add_argument('--preferences', type=int, default=101)
    parser.add_argument('--aug_factor', type=int, choices=[1, 8], help='Select one condition. By default evaluate both.')
    parser.add_argument('--data_root', default=str(SOURCE_ROOT / 'Routing-MVMoE' / 'data'))
    parser.add_argument('--shard_index', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--num_threads', type=int, default=2)
    parser.add_argument('--audit_routes', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--audit_batch_size', type=int, default=128)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.method == 'mtmo' and not args.checkpoint:
        parser.error('MTMO needs --checkpoint')
    if args.method == 'pmoco' and args.checkpoint and len(args.problem_sizes) != 1:
        parser.error('Use one training size with an explicit PMOCO checkpoint')
    if args.preferences < 2 or not 0 <= args.shard_index < args.num_shards:
        parser.error('Need at least 2 preferences and a valid shard index.')
    if min(args.test_episodes, args.test_batch_size, args.audit_batch_size, args.num_threads) < 1:
        parser.error('Instance counts, batch sizes and thread count must be positive.')
    torch.set_num_threads(args.num_threads)
    if args.no_cuda:
        args.device = torch.device('cpu')
        torch.set_default_tensor_type(torch.FloatTensor)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable: run inside the GPU allocation.')
        torch.cuda.set_device(args.gpu_id)
        args.device = torch.device('cuda', args.gpu_id)
        torch.set_default_tensor_type(torch.cuda.FloatTensor)
    factors = (1, 8) if args.aug_factor is None else (args.aug_factor,)
    for factor in factors:
        args.aug_factor = factor
        Tester(args).run()
