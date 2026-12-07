# WE-CA Bi-CVRP50 目标感知实验

以实验三 `po` 为共同基线，保留三个输入 adapter、WE-CA encoder、每批一个偏好的分层／自适应采样、50 个 POMO 起点、加权和与原 PO。D 是总路程，M 是最长单车路线。以下各组共享同一训练、保存和评测实现。[训练方案依据](idea-stage/BICVRP50_OBJECTIVE_AWARENESS.md) · [架构方案依据](idea-stage/BICVRP50_ARCHITECTURE.md)

## 建议比较的五组

所有命令均从 MTMO 仓库根目录执行，先运行 `conda activate easynco`。以下参数接在 `python WE-CA-Experiments/train.py po --seed 2023` 后面，默认训练输出放到 `WE-CA-Experiments/runs/` 的相应子目录。

| 方案 | 追加的训练参数 | 默认子目录 | 与哪组比较、回答什么问题 |
|---|---|---|---|
| 已有实验三 | 无 | `po` | 基线，可直接复用已有权重 |
| 1　端点整路线重放 | `--supervision replay` | `po_replay` | 对比基线，同一批路线增加 D、M 两种排序监督是否有益 |
| 2　同前缀分支监督 | `--supervision branch` | `po_branch` | 对比基线和 1，直接训练一个决策点的偏好是否更有效 |
| 3　目标双查询＋路线历史 | `--decoder dual_history` | `po_dual_history` | 对比基线，只改变模型怎样读取可行动作 |
| 4　双查询＋历史＋整路线重放 | `--decoder dual_history --supervision replay` | `po_dual_history_replay` | 对比 1 和 3，检验架构与整路线监督的组合 |
| 5　双查询＋历史＋分支监督 | `--decoder dual_history --supervision branch` | `po_dual_history_branch` | 对比 2 和 3，检验架构与动作监督的组合 |

## 架构怎样变

| `--decoder` | 每步怎样选点 |
|---|---|
| `original`（默认） | 实验三原解码器 |
| `history` | 原查询加上两个已走里程的线性投影，仍只做一次 attention |
| `dual` | D、M 在原查询上分别加秩 16 残差。两者对同一份缓存 K/V 分别做带掩码的多头 attention，按偏好加权汇聚后用原指针选点 |
| `dual_history` | 在 `dual` 上让 M 查询额外读取本趟已行长度和此前已完成各趟的最长长度 |
| `dual_equal` | 与 `dual_history` 输入、参数量相同，两个读出的合并系数固定为各 0.5。encoder 照常接收真实偏好 |

路线长度按每条 POMO 轨迹单独维护，回仓时计入回仓边，更新已完成最长路线并清零本趟长度。新增投影的输出矩阵以零初始化。每个偏好只编码一次，双查询只产生一个动作分布，两个精确端点可跳过权重为零的读取。固定等权的消融需要始终执行两次读取。以上架构都可与任一种辅助监督搭配。[模型与环境实现](variants.py)

## 训练怎样变

主损失沿用实验三。对同题的全部严格胜负对，按本批偏好的真实加权成本排序，使用固定 β = 0.03、以完整 P×P 为分母的 PO。每批只执行一次优化器更新。

- **整路线重放**。在 D、M 两个精确端点分别重新编码同一张图，强制沿原动作序列走完。在同题中，只比较两个目标排序相反、且两项差值绝对值都超过 `1e-5` 的路线对。各端点用本目标较好的路线作胜者。每题按冲突对数平均，无冲突的题贡献零，再对题和两个端点平均。前两步的强制仓库／起点及结束后的填充对 log-prob 贡献零，实际回仓动作正常计入。两个端点依次回传梯度，以控制峰值显存。[整路线重放](endpoint_replay.py)
- **同前缀分支**。从本批各题都有可分歧轨迹的深度中均匀选一步，每题随机选一条在该步有至少两个可行动作的原 POMO 轨迹。保留其实际采样动作，另选一个合法动作。若仓库与其他客户均可作为备选，各用 50% 概率选择该类，再在可行客户中均匀选取。两个端点共用同一个前缀及动作对，各自强制执行两个动作，随后按对应端点的当前策略无梯度贪心走完。用 WE-CA 环境的真实终局 D 或 M 评定动作胜负，更新分歧处的动作对数概率差。每个端点只在差值超过 `1e-5` 的题上求均值，两端再平均。每题至多增加四次后续路线构造。[同前缀分支](branch_supervision.py)

总损失为主 PO 加 `--aux-weight` 乘辅助损失。辅助权重默认 **1.0**，辅助排序的 `--aux-beta` 默认 **0.03**，两者是对照实验的起点，尚未经独立开发集选择。主 PO 的 β 始终沿用实验三。训练默认 B=64、每轮 100,000 题、200 轮。正式比较时要同时记录训练用时，两种辅助监督的训练计算量不同。[训练入口](train.py)

## 从训练到评测

以第 5 组为例。下列训练命令开启正式预算。断点命令在当前运行已有相应文件时使用，架构、辅助方式、系数及优化器状态从 checkpoint 恢复。

```bash
python WE-CA-Experiments/train.py po --decoder dual_history --supervision branch --seed 2023
python WE-CA-Experiments/train.py po --resume WE-CA-Experiments/runs/po_dual_history_branch/checkpoint_mocvrp-5.pt
python WE-CA-Experiments/evaluate.py po WE-CA-Experiments/runs/po_dual_history_branch/checkpoint_mocvrp-200.pt --output WE-CA-Experiments/runs/po_dual_history_branch/evaluation.json
```

可用 `--output` 指定训练目录。多种子训练应分别指定目录。评测会从新 checkpoint 自动恢复 decoder 和相应的环境，旧实验三 checkpoint 默认使用原 decoder。沿用作者的 200 题和 101 个偏好，按实际加权和选解，分别报告 1×/8× 的逐题归一化平均 HV（参考点 `(45,4)`，分母 180）、纯 D 的平均总路程和纯 M 的平均最长路线。优先比较第 3 组与 `history`、`dual` 和 `dual_equal`，可区分路线历史、额外计算和按偏好融合的贡献。[评测入口](evaluate.py)
