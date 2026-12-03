# PMOCO-PO 双目标 CVRP

开发起点为 [PMOCO 官方提交](https://github.com/Xi-L/PMOCO/tree/8e734c819b0adaa2851c51ac800df5c5c7d5bbb6)。同一张图、同一个 checkpoint 求解纯总路程 D、纯最长闭合路线 M 和双目标折中 DM。训练 PO 判定胜负及评测选解都最小化原始成本的加权和 `t * D + (1 - t) * M`，其中 `t` 是总路程权重。

## 训练

从 MTMO 根目录执行：

```bash
conda activate easynco
cd PMOCO-PO/MOCVRP/POMO
torchrun --standalone --nproc-per-node=2 train_mocvrp_n20.py --output result/dm-po-20
```

- **CVRP20。** 按 PMOCO 的预算训练 200 轮，每轮随机生成 100,000 道题。每次更新抽 1 个偏好，全局 64 道题共享这个偏好，每题 20 个 POMO 起点。双卡分别处理 32 道题并同步更新同一个模型。每轮最后 32 道题按每卡 16 道处理。Adam 学习率 `1e-4`，权重衰减 `1e-6`，学习率调度沿用官方的里程碑 180、衰减系数 0.1。
- **模型。** 在原始仓库与客户 embedding 和第一个 attention block 之间，加入三个输出层零初始化的瓶颈 adapter。单目标分支权重分别为 `t` 和 `1-t`，双目标交互分支权重为 `4*t*(1-t)`。原 POMO 起点、容量 mask、decoder query、超网络及 Q/K/V 和输出投影沿用官方代码。
- **目标。** 环境在完整选点序列上复算所有 POMO 候选。每条边对齐到达节点，因此回仓距离计入刚结束的车辆路线；仓库填充贡献零。按两个成本的加权和对同题同偏好的全部严格胜负对计算 PO。轨迹分数为选择动作的 log 概率之和，固定 `beta=0.03`，平局贡献零。[PoMtVRS 损失实现](https://github.com/Regina921/PoMtVRS/blob/81212157bd839493b50e05cc490fd6da451b3a2f/VRP100/trainer.py#L263-L275)
- **偏好与任务。** 采样按四个名额循环：一个精确端点（交替 D/M）、一个靠近对侧端点的偏好、一个分层覆盖的内点和一个自适应偏好。在 CVRP20 上，`K=1` 使这四个名额分别落在连续四次更新里。每轮从固定种子独立生成并复用的 8 道开发题上，用 5 个方向取得各 POMO 起点的候选。根据每道题的二维下凸包求加权和最优路线的切换点，下一轮在切换点两侧采样。尚无有效切换点时，该名额参与分层覆盖。正式测试题不参与训练采样。
- **预算。** CVRP100 默认 `--pairs-per-update 32 --pairs-per-epoch 100000`。默认一次更新处理 8 道不同图 × 4 个偏好 × 100 个起点，同图的偏好分别反传、统一更新。每轮处理 25,000 道不同图和 100,000 个图–偏好对，与原脚本每轮的解码组数相同。训练保留官方 200 轮、Adam 和学习率计划。CVRP20/50 的入口分别是 `train_mocvrp_n20.py` 和 `train_mocvrp_n50.py`。

例如从第 100 轮继续使用同一组训练参数：

```bash
python train_mocvrp_n100.py --device cuda:0 --resume result/dm-po/checkpoint_mocvrp-100.pt --output result/dm-po
```

## 评测

```bash
python test_mocvrp_n20.py --device cuda:0 \
  --checkpoint result/dm-po-20/checkpoint_mocvrp-200.pt --output result/dm-po-20/hv.json
```

CVRP20 使用 PMOCO 生成器在 CPU 上以种子 `1234` 生成固定的 200 道题。逐题扫描包含两个端点的 101 个均匀偏好，计算参考点 `(30,4)` 下的二维 HV，除以 `120` 后求 200 题的均值，分别报告 1× 和 8×。

```bash
python test_mocvrp_n100.py --device cuda:0 \
  --checkpoint result/dm-po/checkpoint_mocvrp-200.pt --output result/dm-po/hv.json
```

默认在同一份作者的 200 道 CVRP100 实例上扫描 101 个均匀偏好，分别执行 1× 和 8×。每题、每个偏好先复算该次所有增强和 POMO 起点的 D/M，再按加权和选出一条路线。以 `(80,4)` 为参考点计算该题的二维 HV，除以 `320` 后对 200 题平均，输出中的 `DM` 即该值。`D` 和 `M` 为两个精确端点直接求解的一维归一化 HV。JSON 保存的是 0 到 1 的比例，终端以百分比显示。

默认数据位置为仓库根目录下的 `downloads/mtpomo_paper/testdata_cvrp_size100.pt`，也可用 `--data FILE` 指定同格式数据。[测试数据下载与核验](../../docs/MTPOMO_PAPER_PROTOCOL.md)。显存较小时用 `--batch-size` 缩小测试批量。同一评测入口也可显式传入原 PMOCO 权重，此时 adapter 的输出为零，报告中会标明权重来源。
