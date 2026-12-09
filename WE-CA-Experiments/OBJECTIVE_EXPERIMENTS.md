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

## 本次四卡实验（3、2、1、5）

四组均从头训练，种子 2023，正式预算各 200 轮。方案 3 整体运行。方案 2 和 1 的辅助系数独立选择，方案 5 复用方案 2 的选择，以便将二者直接比较。系数筛查所用的短程权重与正式训练分开保存。

| 环节 | 数据与口径 |
|---|---|
| 系数筛查 | 每个候选均从实验三架构同种子开始，用 8,192 道在线题更新 128 批。重放试辅助权重 0.5、1.0 与 β 0.015、0.03 的四种组合；分支试相同权重与 β 0.03、0.10 的四种组合。主 PO 的 β 始终是 0.03。 |
| 选系数 | 单独生成固定 64 道开发题（种子 59137），11 个偏好，1× 贪心解码。把 HV（高优先）、纯 D、纯 M（低优先）三项名次等权相加；同名次和时依次看 HV、较小辅助权重和更接近 0.03 的 β。这个选择只代表短预算下该组候选的开发集表现。 |
| 周期验证 | 正式训练第 1 轮、之后每 5 轮，在这 64 题上跑 21 个偏好、1×。用于原偏好采样器的 8 道图仍然单独使用。 |
| 最终测试 | 第 200 轮在作者独立 200 题上跑 101 偏好、1×/8×。保存每题 HV、端点 D/M 和每个偏好选出的两项目标，以及汇总值。另用相同流程复测已有实验三权重，支持逐题配对。 |

训练目录下的 `diagnostics.jsonl` 每 50 批写一个窗口，首批和每轮尾窗也写入。每个窗口记录主 PO 与两端点原始辅助损失、批次时间、峰值已分配显存，以及抽样批次上的主梯度和已乘权重的辅助梯度范数。重放记录冲突题数和冲突对数。分支记录 D/M 非平局、两端都有胜者及翻转次数，以及回仓—客户、客户—客户的对数，翻转比例以两端都严格的题为分母。训练步时间与验证、最终测试用时在报告中分列；跨型号 GPU 的耗时要结合硬件读取。

在同一组目录内先用 `python evaluate.py make-dev GROUP/dev64.pt` 生成开发集，将实验三权重放到 `GROUP/reference/experiment3.pt`。四张独立可见的卡各运行 `python run_objective_flow.py GROUP N`，其中 N 分别为 3、2、1、5。相同命令可用完整 checkpoint 接续训练，并补齐验证和最终测试。执行 `python report_objective_runs.py GROUP` 更新 `GROUP/report.md`，有历史 HGS/POMO 的逐题表时可放在 `GROUP/reference/baselines.csv`。各组的解质量和训练用时应在相同数据、相同解码预算的对应栏比较。此次一次训练种子的逐题区间衡量题目间波动。

## E4 · Encoder 双目标全局摘要

按改进项编号，上一批的方案 3 是 E3+E5，方案 2 是 E2，方案 1 是 E1，方案 5 是 E2+E3+E5。旧方案 4 是双查询、路线历史和端点重放（E1+E3+E5）。本节的 E4 单独比较实验三 WE-CA-PO（E0）与 E0 加双目标全局摘要。

E4 用两个可学习的 128 维 Query 对仓库和 50 位客户的初始节点嵌入分别做缩放点积注意力。按当前偏好加权得到一个实例摘要，用共享的 WE-CA FiLM 产生通道缩放与偏移，以残差形式加到原三个 adapter 的输出。FiLM 投影零初始化，初始化时与 E0 的选点分布一致。两枚 Query 只用于读图，decoder 仍从原 51 个物理节点里选点。新增 33,024 个参数，每题每个偏好读图一次，各 POMO 起点复用结果。

单独训练的入口为 `python train.py po --encoder dual_summary --seed 2023`。完整流程在本目录执行 `python run_objective_slot.py GROUP E4 --dev-data PATH/TO/dev64.pt`，训练和评测产物在 `GROUP/E4/`。正式预算、主 PO、三组输入 adapter、偏好采样器和 decoder 均沿用 E0。第 1 轮及之后每 5 轮在相同的 64 道开发题上验证；第 200 轮在官方 200 题、101 个偏好下分别评测 1× 和 8×，保存逐题 HV 与两个端点的实际目标值。

## 旧实验三的逐项移除消融

对照是已完成的完整实验三（E0）。三组均从头训练，同一张卡依表中顺序执行。每组只替换一项，因而与 E0 的同题差值反映该项在其余两项都存在时的贡献。

| 组 | 训练损失 | 编码器 | 每批偏好 |
|---|---|---|---|
| 完整实验三 E0 | PO | WE-CA＋D/M/DM 三个 adapter | 50% 分层、50% 自适应 |
| `no_po` | WE-CA 的 POMO REINFORCE，使用同题 50 个起点的平均奖励作基线 | 同 E0 | 同 E0 |
| `no_adapter` | 同 E0 | 官方 WE-CA，含原偏好 token 与 FiLM | 同 E0 |
| `no_sampling` | 同 E0 | 同 E0 | 官方连续 Dirichlet(1,1)，全批共享一次抽样 |

正式训练统一使用 Bi-CVRP50、种子 2023、B=64、K=1、50 个 POMO 起点，每轮 100,000 题，共 200 轮。开发集、官方测试集、加权和选解、1×/8× 与 E0 使用相同口径。每组先跑完训练、周期验证和最终测试，再进入下一组。以下命令可从已有检查点和评测接续。

```bash
for group_name in no_po no_adapter no_sampling; do
    python run_objective_slot.py "$GROUP" "$group_name"
done
python report_objective_runs.py "$GROUP" --ablation
```

## E6 与 E7

本项目的一个 `Exx` 表示一个独立版本。组合按组成版本用半角加号连接，例如 `E6+E7`。本轮两组从随机初始化开始训练 200 轮，共用 E0 的主 PO、输入 Adapter、B=64、K=1、50 个 POMO 起点和种子 2023。

| 版本 | 改动 | 单独启用的参数 |
| --- | --- | --- |
| E6 | 每 6 个 batch 按 D、连续、连续、M、连续、连续分配偏好。两个端点各自在自己的偏好下生成 50 条候选并计算原主 PO | `--endpoint-sampling` |
| E7 | 按偏好在纯 D、等权折中、纯 M 三套同初值的 decoder 投影之间线性插值，每步执行一次 WE-CA attention | `--decoder anchor` |

正式运行名是 `E6` 和 `E6+E7`。在本目录运行 `python run_objective_slot.py GROUP E6` 及 `python run_objective_slot.py GROUP E6+E7`。每组只从自身的检查点恢复。开发集沿用 64 题和 21 个偏好。最终测试遵循作者的 Bi-CVRP50 配置，每个偏好一次送入全部 200 题，遍历 101 个偏好，分别报告 1× 和 8×。

## E6+E9

在本目录运行 `python run_objective_slot.py GROUP E6+E9`。E9 在原指针上加入两个 16 维动作评分头，共增加 8,192 个参数。按偏好加权的分数修正在初始化时为零。主干按 E6 原 PO 从全部严格胜负对学习；仅当 D、M 的排序相反且两项绝对差均超过 1e-5 时，该对也给评分头梯度。训练沿同一批采样路线计算一次损失，推理直接使用完整分数。训练日志里的 `strict_pairs` 和 `conflict_pairs` 分别记录每个窗口的有效比较数和其中的明确取舍对数。

正式预算、偏好采样和开发集／官方评测与 E6 相同。用 `python report_objective_runs.py GROUP --endpoints` 查看进度；若组内也有 E6 的正式结果，报告会列出 E6+E9 相对 E6 的逐题差值与配对区间。[设计与开发集诊断](idea-stage/BICVRP50_E9_OBJECTIVE_CONFLICT.md)
