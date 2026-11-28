# MTMO2 · MT-POMO + PMOCO

本目录由 [Routing-MVMoE 的 `af29e5a`](https://github.com/RoyalSkye/Routing-MVMoE/tree/af29e5af0595f94f3ecc3bc46d72df1089a62682) 完整克隆。默认训练稠密的 `MTLModel`。六层编码器、四个动态状态、各任务的可行性约束和 POMO 起点沿用 MT-POMO。偏好超网络为 `2 → 128 → 128 → 8`，两个隐藏层均接 ReLU，四组二维表示分别生成解码器的 Q、K、V、输出矩阵。

### 训练

在本目录运行。默认 N=100，六个训练任务，每轮 20,000 个实例，共 5,000 轮，全局 batch 128。每个 batch 共用一个任务和一个偏好，偏好由两个独立均匀随机数除以其和得到。训练使用零理想点的原始距离 Tchebycheff 回报和同题 POMO 均值基线。每轮保存 `latest.pt`，每 100 轮另存权重快照，可用 `--checkpoint results/mtmo2/latest.pt` 从下一轮继续。

```bash
conda activate easynco
python train.py --run_dir results/mtmo2
```

使用两张卡时，启动命令为 `torchrun --standalone --nproc-per-node=2 train.py --run_dir results/mtmo2`。全局 batch 仍是 128。

### 双目标评测

```bash
python test.py --checkpoint results/mtmo2/latest.pt --problem ALL --problem_sizes 20 50 100 200 --compare_pmoco
```

普通 CVRP20/50/100 使用与 PMOCO 生成器一致的固定 200 题，默认 seed 2024。两个模型使用同一批输入张量。N=50/100/200 的其他任务及 CVRP200 使用本仓库固定数据的前 200 题。`--compare_pmoco` 从相邻的 `../PMOCO` 加载对应规模的官方权重、模型和环境，可通过 `--pmoco_root` 指定该作者仓库的位置。要复用此前 CVRP100 复现实验保存的输入张量，可以运行下面的命令。

```bash
python test.py --checkpoint results/mtmo2/latest.pt --problem CVRP --problem_size 100 --compare_pmoco \
  --test_set_path ../runs/pmoco_public_reproduction_20261119/inputs/MOCVRP_n100_s0_m200.pt
```

默认分别运行 1 倍和 8 倍增强。101 个偏好从 `(1,0)` 到 `(0,1)`。每题、每个偏好在全部增强和 POMO 起点中按 Tchebycheff 选择首个最优候选。每个偏好先对实例取均值，再计算均值前沿的归一化 HV。CVRP20/50/100 的参考点分别是 `(15,3)`、`(40,3)`、`(60,3)`，其他情形用同次评测各前沿每维最大值的下一个整数。与 PMOCO 同题评测时，Gap 以 8 倍增强的官方权重结果为基准。

第二目标严格沿用 [PMOCO 公开的仓库位置累计差分](https://github.com/Xi-L/PMOCO/blob/8e734c819b0adaa2851c51ac800df5c5c7d5bbb6/MOCVRP/POMO/MOCVRPEnv.py#L198-L230)。它在仓库处计入驶向下一客户的边，因此调换整车的生成顺序可能改变分数。开放任务先按原环境将回仓边置零，再应用相同差分。该定义贯穿训练、选解和路线复算。

结果在 checkpoint 旁的 `evaluation/` 下。`summary*.json` 保存均值前沿、参考点、HV 和端点，`.npz` 保存逐题目标、原始选点顺序、长度、增强编号和起点编号。用指定的 MVMoE `.pkl` 题集对照求解器时，可同时提供配对的 `--test_set_opt_sol_path`，取 `(1,0)` 端点的逐题总距离 Gap。

---

<h1 align="center"> MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts </h1>

<p align="center">
      <a href="https://openreview.net/forum?id=lsQnneYa8p"><img src="https://img.shields.io/static/v1?label=OpenReview&message=Forum&color=green&style=flat-square" alt="Paper"></a>&nbsp;&nbsp;&nbsp;&nbsp;<a href="https://arxiv.org/pdf/2405.01029"><img src="https://img.shields.io/static/v1?label=arXiv&message=PDF&color=yellow&style=flat-square" alt="Paper"></a>&nbsp;&nbsp;&nbsp;&nbsp;<a href=""><img alt="License" src="https://img.shields.io/static/v1?label=ICML'24&message=Vienna&color=9cf&style=flat-square"></a>&nbsp;&nbsp;&nbsp;&nbsp;<a href="https://github.com/RoyalSkye/Routing-MVMoE/blob/main/LICENSE"><img src="https://img.shields.io/static/v1?label=License&message=MIT&color=orange&style=flat-square" alt="Paper"></a>
  </p>

The PyTorch Implementation of *ICML 2024 -- [MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts](https://arxiv.org/pdf/2405.01029)*. MVMoE is a unified neural solver that can cope with 16 VRP variants simultaneously, even in a zero-shot manner. Concretely, the training tasks include `CVRP`, `OVRP`, `VRPB`, `VRPL`, `VRPTW`, and `OVRPTW`. The test tasks include `OVRPB`, `OVRPL`, `VRPBL`, `VRPBTW`, `VRPLTW`, `OVRPBL`, `OVRPBTW`, `OVRPLTW`, `VRPBLTW`, and `OVRPBLTW`. 

* 🇦🇹 *We will attend ICML 2024. Welcome to stop by our poster (Session 6 @ Hall C 4-9 #1003) for discussion.*
* 🚀 *[RL4CO](https://github.com/ai4co/rl4co) adds support for MVMoE - [example](https://github.com/ai4co/rl4co/blob/main/examples/other/1-mtvrp.ipynb).*
* 🎓 *We release an awesome paper list on Foundation Model for Combinatorial Optimization - [FM4CO](https://github.com/ai4co/awesome-fm4co).*

<details>
    <summary><strong>Overview</strong></summary>
<p align="center"><img src="./assets/mvmoe.png" width=95%></p>
</details>

<details>
    <summary><strong>Poster</strong></summary>
<p align="center"><img src="./assets/Poster_ICML24.png" width=95%></p>
</details>

## Dependencies

* Python >= 3.8
* Pytorch >= 1.12

## How to Run

<details>
    <summary><strong>Train</strong></summary>


```shell
# Default: --problem_size=100 --pomo_size=100 --gpu_id=0
# 0. POMO
python train.py --problem={PROBLEM} --model_type=SINGLE

# 1. POMO-MTL
python train.py --problem=Train_ALL --model_type=MTL

# 2. MVMoE/4E 
python train.py --problem=Train_ALL --model_type=MOE --num_experts=4 --routing_level=node --routing_method=input_choice

# 3. MVMoE/4E-L
python train.py --problem=Train_ALL --model_type=MOE_LIGHT --num_experts=4 --routing_level=node --routing_method=input_choice
```

</details>

<details>
    <summary><strong>Evaluation</strong></summary>


```shell
# 0. POMO
python test.py --problem={PROBLEM} --model_type=SINGLE --checkpoint={MODEL_PATH}

# 1. POMO-MTL
python test.py --problem=ALL --model_type=MTL --checkpoint={MODEL_PATH}

# 2. MVMoE/4E
python test.py --problem=ALL --model_type=MOE --num_experts=4 --routing_level=node --routing_method=input_choice --checkpoint={MODEL_PATH}

# 3. MVMoE/4E-L
python test.py --problem=ALL --model_type=MOE_LIGHT --num_experts=4 --routing_level=node --routing_method=input_choice --checkpoint={MODEL_PATH}

# 4. Evaluation on CVRPLIB
python test.py --problem=CVRP --model_type={MODEL_TYPE} --checkpoint={MODEL_PATH} --test_set_path=../data/CVRP-LIB
```

</details>

<details>
    <summary><strong>Baseline</strong></summary>


```shell
# 0. LKH3 - Support for ["CVRP", "OVRP", "VRPL", "VRPTW"]
python LKH_baseline.py --problem={PROBLEM} --datasets={DATASET_PATH} -n=1000 --cpus=32 -runs=1 -max_trials=10000

# 1. HGS - Support for ["CVRP", "VRPTW"]
python HGS_baseline.py --problem={PROBLEM} --datasets={DATASET_PATH} -n=1000 --cpus=32 -max_iteration=20000

# 2. OR-Tools - Support for all 16 VRP variants
python OR-Tools_baseline.py --problem={PROBLEM} --datasets={DATASET_PATH} -n=1000 --cpus=32 -timelimit=20
```

</details>


## How to Customize MoE

MoEs can be easily used in Transformer-based models by replacing a Linear/MLP with an MoE layer. The input and output dimensions are kept the same as the original layer. Below, we provide two examples of how to customize MoEs.

```python
# 0. Our implementation based on https://github.com/davidmrau/mixture-of-experts
# Supported routing levels: node/instance/problem
# Supported routing methods: input_choice/expert_choice/soft_moe/random (only for node/instance gating levels)
from MOELayer import MoE
moe_layer = MoE(input_size={INPUT_DIM}, output_size={OUTPUT_DIM}, hidden_size={HIDDEN_DIM},
                num_experts={NUM_EXPERTS}, k=2, T=1.0, noisy_gating=True, 
                routing_level="node", routing_method="input_choice", moe_model="MLP")

# 1. tutel - https://github.com/microsoft/tutel
from tutel import moe as tutel_moe
moe_layer = tutel_moe.moe_layer(
                gate_type={'type': 'top', 'k': 2},
                model_dim={INPUT_DIM},
                experts={'type': 'ffn', 'count_per_node': {NUM_EXPERTS},
                         'hidden_size_per_expert': {HIDDEN_DIM},
                         'activation_fn': lambda x: torch.nn.functional.relu(x)},
            )
```


## Citation

```tex
@inproceedings{zhou2024mvmoe,
title       ={MVMoE: Multi-Task Vehicle Routing Solver with Mixture-of-Experts},
author      ={Jianan Zhou and Zhiguang Cao and Yaoxin Wu and Wen Song and Yining Ma and Jie Zhang and Chi Xu},
booktitle   ={International Conference on Machine Learning},
year        ={2024}
}
```

## Acknowledgments

* [ICML 2024 Review](https://github.com/RoyalSkye/Routing-MVMoE/blob/main/assets/Reviews_ICML24.md)
* https://github.com/yd-kwon/POMO
* https://github.com/davidmrau/mixture-of-experts
