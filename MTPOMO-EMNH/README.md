# MTPOMO-EMNH

This directory adapts the EMNH two-objective CVRP algorithm to the dense MTPOMO routing model. Run commands from this directory in the `easynco` environment. The six original training variants share an encoder and attention decoder. Each training instance is repeated for two simultaneous preference heads, which share the encoded instance and differ in the final node-key projection. The second objective is the longest vehicle route, with the return edge included only on closed routes.

## Meta-training and adaptation

```bash
python train.py --run_dir results/meta
python train.py --mode finetune --checkpoint results/meta/epoch-3000.pt --run_dir results/finetune
python test.py --checkpoint results/finetune/adapted.pt --problem ALL --problem_size 100 --preferences 101 --output results/evaluation
```

The defaults use 64 fresh instances per inner update, 100 inner updates per meta step, weighted sums, and a linearly annealed meta step for the scoring head. Each inner update samples a training variant. The paired preferences are related by swapping components and accounting for the objective scales of this variant. At every meta step, the policy greedily constructs routes on a fresh batch from each variant. For each instance, the best rollout under equal objective weights supplies the two costs used to estimate the scales. To resume, pass its meta checkpoint with `--checkpoint` to the training command and set the intended final epoch count.

Fine-tuning takes 20 full-model updates per child. Six binary splits produce 64 parent initializations, which are then specialized to the 101 evenly spaced preferences. Each child generates its own support batches, cycling through the training variants in shuffled order. Meta-training and full fine-tuning each start an independent process with the author seed 1234. All children of one fine-tuning tree share its continuously advancing random stream. The bundle `adapted.pt` stores one policy per final weight and can be evaluated on any supported routing variant. Test instances never enter fine-tuning.

For a small CPU run, set `--no_cuda --problem_size 20 --pomo_size 4 --train_batch_size 2 --epochs 1 --train_episodes 4 --inner_steps 2`. During adaptation use `--no_cuda --train_batch_size 2 --finetune_steps 2 --hierarchy_depth 1 --preferences 3`. The model dimensions, routing size and training task list are restored from the meta checkpoint. Match the evaluation preference grid to the saved policies.

[EMNH paper, Algorithms 1–2](https://proceedings.neurips.cc/paper_files/paper/2023/file/b1efde53be364a73914f58805a001731-Paper-Conference.pdf) · [Author CVRP implementation at f5740a8](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/CVRP/run.py)

## Published Bi-CVRP protocol

The paper reports separate unaugmented and 8-fold geometric augmentation results. Each of the 101 uniformly spaced preferences uses its own adapted policy with greedy decoding. For each instance and preference, `author_inference.paper_solutions` returns the route minimizing that preference's weighted sum over its POMO starts and augmentations. The published metric averages the normalized HV of each instance's 101 returned solutions. Bi-CVRP100 uses reference (80, 4) and ideal (0, 0). The author code loads a single fixed set of 200 instances. [Paper §5 and Table 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/b1efde53be364a73914f58805a001731-Paper-Conference.pdf#page=7) · [Supplement D.2, E and G](https://proceedings.neurips.cc/paper_files/paper/2023/file/b1efde53be364a73914f58805a001731-Supplemental-Conference.pdf#page=5) · [Author scoring loop](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/CVRP/run.py#L641-L705)

The published CVRP100 tensor file has SHA-256 `172423c0031c9aa1c5b9ac891fa838f32a959ef63b9dfeaa9892beed2d426caf`. Its bytes match NHDE's published CVRP100 file. EMNH's generation script uses NumPy to draw the instances and sets only the Torch seed. [EMNH test set](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/test_cvrp/testdata_cvrp_size100.pt) · [Generator](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/CVRP/testdata_generate.py) · [NHDE test set](https://github.com/Bill-CJB/NHDE/blob/f9bca1b7a2879d441c612e38355a38597171ee0c/NHDE-P/MOCVRP/POMO/data/testdata_cvrp_size100.pt)

Scale estimation follows Supplement Algorithm 2's greedy rollout. The public CVRP implementation samples actions in this step. During testing, this adaptation uses the eligible customer starts from the MTPOMO environment. This follows the paper's first-customer rule in D.2. The public EMNH test loop uses start indices 0 to N−1, including the depot and omitting customer N. [Supplement Algorithm 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/b1efde53be364a73914f58805a001731-Supplemental-Conference.pdf#page=2) · [Author scale estimation](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/CVRP/run.py#L335-L348) · [Author test start indices](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/CVRP/run.py#L418-L430)

## Original MVMoE documentation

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
