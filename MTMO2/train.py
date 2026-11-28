import os, random, math, time
import pytz
import argparse
import pprint as pp
from datetime import datetime
import torch.distributed as dist

from Trainer import Trainer
from utils import *


def args2dict(args):
    env_params = {"problem_size": args.problem_size, "pomo_size": args.pomo_size}
    model_params = {"embedding_dim": args.embedding_dim, "sqrt_embedding_dim": args.sqrt_embedding_dim,
                    "encoder_layer_num": args.encoder_layer_num, "decoder_layer_num": args.decoder_layer_num,
                    "qkv_dim": args.qkv_dim, "head_num": args.head_num, "logit_clipping": args.logit_clipping,
                    "ff_hidden_dim": args.ff_hidden_dim, "eval_type": args.eval_type, "problem": args.problem,
                    "norm": args.norm, "norm_loc": args.norm_loc, "multi_objective": args.model_type == 'MTL'}
    if args.model_type in ('MOE', 'MOE_LIGHT'):
        model_params.update(num_experts=args.num_experts, expert_loc=args.expert_loc, topk=args.topk,
                            routing_level=args.routing_level, routing_method=args.routing_method)
    optimizer_params = {"optimizer": {"lr": args.lr, "weight_decay": args.weight_decay},
                        "scheduler": {"milestones": args.milestones, "gamma": args.gamma}}
    trainer_params = {"epochs": args.epochs, "train_episodes": args.train_episodes,
                      "train_batch_size": args.train_batch_size, "validation_interval": args.validation_interval,
                      "model_save_interval": args.model_save_interval, "checkpoint": args.checkpoint}

    return env_params, model_params, optimizer_params, trainer_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MTMO2: MT-POMO with a PMOCO preference-conditioned decoder")
    # env_params
    parser.add_argument('--problem', type=str, default="Train_ALL", choices=["Train_ALL", "CVRP", "OVRP", "VRPB", "VRPL", "VRPTW", "OVRPTW",
                                                                             "OVRPB", "OVRPL", "VRPBL", "VRPBTW", "VRPLTW",
                                                                             "OVRPBL", "OVRPBTW", "OVRPLTW", "VRPBLTW", "OVRPBLTW"])
    parser.add_argument('--problem_size', type=int, default=100)
    parser.add_argument('--pomo_size', type=int, help="number of starts, defaults to the number of customers")

    # model_params
    parser.add_argument('--model_type', type=str, default="MTL", choices=["SINGLE", "MTL", "MOE", "MOE_LIGHT"])
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--sqrt_embedding_dim', type=float, default=128**(1/2))
    parser.add_argument('--encoder_layer_num', type=int, default=6, help="the number of MHA in encoder")
    parser.add_argument('--decoder_layer_num', type=int, default=1, help="the number of MHA in decoder")
    parser.add_argument('--qkv_dim', type=int, default=16)
    parser.add_argument('--head_num', type=int, default=8)
    parser.add_argument('--logit_clipping', type=float, default=10)
    parser.add_argument('--ff_hidden_dim', type=int, default=512)
    parser.add_argument('--num_experts', type=int, default=4, help="the number of FFN in a MOE layer")
    parser.add_argument('--eval_type', type=str, default="argmax", choices=["argmax", "softmax"])
    parser.add_argument('--norm', type=str, default="instance", choices=["batch", "batch_no_track", "instance", "layer", "rezero", "none"])
    parser.add_argument('--norm_loc', type=str, default="norm_last", choices=["norm_first", "norm_last"], help="whether conduct normalization before MHA/FFN/MOE")
    parser.add_argument('--topk', type=int, default=2, help="how many experts (on average) to route for each input")
    parser.add_argument('--expert_loc', type=str, nargs='+', default=['Enc0', 'Enc1', 'Enc2', 'Enc3', 'Enc4', 'Enc5', 'Dec'], help="where to use MOE")
    parser.add_argument('--routing_level', type=str, default="node", choices=["node", "instance", "problem"], help="routing level for MOE")
    parser.add_argument('--routing_method', type=str, default="input_choice", choices=["input_choice", "expert_choice", "soft_moe", "random"], help="only for token-level and instance-level routing")

    # optimizer_params
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--milestones', type=int, nargs='+', default=[4501, ], help='when to decay lr')
    parser.add_argument('--gamma', type=float, default=0.1, help='new_lr = lr * gamma')

    # trainer_params
    parser.add_argument('--epochs', type=int, default=5000, help="total training epochs")
    parser.add_argument('--train_episodes', type=int, default=10000 * 2, help="the num. of training instances per epoch")
    parser.add_argument('--train_batch_size', type=int, default=64 * 2, help="global batch over all training ranks")
    parser.add_argument('--validation_interval', type=int, help="interval for the original total-distance validation; 0 disables it")
    parser.add_argument('--model_save_interval', type=int)
    parser.add_argument('--checkpoint', type=str, default=None, help="resume training")

    # settings (e.g., GPU)
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--log_dir', type=str, default="./results")
    parser.add_argument('--run_dir', type=str, help="directory for latest.pt and periodic checkpoints")
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--occ_gpu', type=float, default=0., help="occupy (X)% GPU memory in advance, please use sparingly.")

    args = parser.parse_args()
    if args.pomo_size is None:
        args.pomo_size = args.problem_size
    if not 1 <= args.pomo_size <= args.problem_size:
        parser.error('pomo_size must be between 1 and problem_size.')
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    args.gpu_id = int(os.environ.get('LOCAL_RANK', args.gpu_id))
    if args.train_batch_size % world_size or args.train_episodes % world_size:
        parser.error('Global batch size and instances per epoch must divide evenly across ranks.')
    if args.validation_interval is None:
        args.validation_interval = 0 if args.model_type == 'MTL' else 50
    if args.model_save_interval is None:
        args.model_save_interval = 100 if args.model_type == 'MTL' else 2500

    if args.problem == "ALL" and args.model_type == "Single":
        assert False, "Cannot solve multiple problems with Single model, please use MTL/MOE/MOE_LIGHT instead."

    # set log & gpu
    torch.set_printoptions(threshold=1000000)
    process_start_time = datetime.now(pytz.timezone("Asia/Singapore"))
    args.log_path = args.run_dir or (os.path.dirname(os.path.abspath(args.checkpoint)) if args.checkpoint
                                    else os.path.join(args.log_dir, process_start_time.strftime("%Y%m%d_%H%M%S")))
    if rank == 0:
        os.makedirs(args.log_path, exist_ok=True)
        print(">> Log Path: {}".format(args.log_path))
    if not args.no_cuda and torch.cuda.is_available():
        occumpy_mem(args) if args.occ_gpu != 0. else print(">> No occupation needed")
        args.device = torch.device('cuda', args.gpu_id)
        torch.cuda.set_device(args.gpu_id)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        args.device = torch.device('cpu')
        torch.set_default_tensor_type('torch.FloatTensor')
    seed_everything(args.seed + rank)
    if world_size > 1:
        dist.init_process_group('nccl' if args.device.type == 'cuda' else 'gloo')
    env_params, model_params, optimizer_params, trainer_params = args2dict(args)
    env_params['device'] = model_params['device'] = args.device
    if rank == 0:
        pp.pprint(dict(model=model_params, env=env_params, optimizer=optimizer_params, trainer=trainer_params,
                       seed=args.seed, world_size=world_size))

    # start training
    print(">> Start {} Training using {} Model ...".format(args.problem, args.model_type))
    trainer = Trainer(args=args, env_params=env_params, model_params=model_params, optimizer_params=optimizer_params, trainer_params=trainer_params)
    trainer.run()
    if world_size > 1:
        dist.destroy_process_group()
    print(">> Finish {} Training using {} Model ...".format(args.problem, args.model_type))
