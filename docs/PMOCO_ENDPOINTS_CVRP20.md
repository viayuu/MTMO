# CVRP20 上的 PMOCO 端点对照实验

主问题是在相同训练预算下，增加端点样本、再显式区分目标任务，能否依次降低偏好 `(0,1)` 的最长闭合路线 M。三个版本均从头训练。另一个使用偏好优化损失的 PMOCO-PO 实验独立运行。

| 版本 | 每个 batch 的偏好 | 模型 |
|---|---|---|
| original | 按 PMOCO 官方代码取两个独立均匀随机数，再除以两数之和 | 官方 PMOCO |
| boundary | 25% 取 `(1,0)`，25% 取 `(0,1)`，50% 按官方方式抽取双目标偏好 | 官方 PMOCO |
| task | 与 boundary 使用同一种子、相同顺序的偏好 | 在仓库节点的 embedding 上加一个 D、M 或 DM 的任务向量，三种任务共享整个 encoder 和 decoder |

两个精确端点分别对应 D 任务（总路程）和 M 任务（最长路线）。两个权重均为正时对应 DM 任务。任务标识查表得到三个零初始化的 128 维向量之一，共新增 384 个可训练参数。每个客户通过对仓库节点的 attention 获得任务信息。三组共享同样的骨干初始参数、训练实例序列、官方 decoder 和超网络。boundary 与 original 之差考察端点采样，task 与 boundary 之差考察相同端点曝光量下显式输入任务身份的效果。

## 训练

三组使用 CVRP20、20 个 POMO 起点、每次更新 64 道题共享 1 个偏好。每轮 100,000 道题，训练 200 轮。Adam 学习率 `1e-4`，权重衰减 `1e-6`，学习率沿用 PMOCO 里程碑 180、倍率 0.1。

三组都使用 POMO 的策略梯度。按生成顺序复算每个候选，把回仓边计入刚结束的车辆路线；用负的原始加权和 `-(w_D D + w_M M)` 作为 reward，减去同一题各起点的平均 reward 得到 advantage。选解时最小化同一加权和。original 表示采用官方网络和官方偏好分布，以上目标修正同样用于这组。

```bash
conda activate easynco
python scripts/train_pmoco_endpoints.py --variant original --seed 2023 --output /path/to/run/original/training
```

将 `original` 换成 `boundary` 或 `task` 即可运行对应组。

## 评测与判读

固定使用 PMOCO 生成器在 CPU 上用种子 1234 生成的 200 道题。对 1× 和 8× 分开报告，选解预算分别为每题每偏好 20 和 160 条候选。主指标为精确偏好 `(0,1)` 选中路线的原始 M，另一端点报告 `(1,0)` 下的原始 D。同时扫描包含端点的 101 个均匀偏好，以 `(30,4)` 为参考点计算每题的二维 HV，除以 120 后对 200 题取平均。

在这个无车数上限的 CVRP 中，任何服务最远客户的闭合路线至少要走该客户到仓库距离的两倍。每位客户单独出车可达到这个下界，因而逐题 M 的最优值可以精确计算。报告列出与逐题最优值相差不超过 `1e-5` 的题数，便于识别端点已收敛到相同最优解的情况。

```bash
python scripts/eval_pmoco_endpoints.py --variant original --device cpu \
  --checkpoint /path/to/run/original/training/checkpoint_mocvrp-1.pt \
  --output /path/to/run/original/eval/epoch-001.json
python scripts/report_pmoco_endpoints.py /path/to/run 1
```

第 1 轮和每 5 轮评测一次。每个 checkpoint 先写 `epoch-NNN.endpoints.json`，随后写含 HV 的 `epoch-NNN.json`。按同一轮、同一增强、同一道题配对，计算 original − boundary、boundary − task 两个 M 差值。两者均明显大于零才支持预期的严格排序。第 200 轮是本次训练的最终比较，每组一个训练种子；配对 bootstrap 区间描述测试题之间的变异。
