# 四种 MTPOMO 的训练与评测

每行是一张独占训练卡。“论文报告”用于看方法性能，“轻量监控”用于观察两次正式评测之间的变化。报告完成第一组评测后生成，等待情况记录在评测日志。论文协议及作者出处见[完整说明](MTPOMO_PAPER_PROTOCOL.md)。

| 方法 | 节点与物理卡号 | 训练 | 论文报告 | 论文评测进度 | 轻量监控 |
|---|---|---|---|---|---|
| WE-CA | gpu03 · 3090 #3 | [日志](../MTPOMO-WE/runs/mtpomo_four_n100_seed2023_20261128_182507/WE/train.log) | [报告](../MTPOMO-WE/runs/mtpomo_four_n100_seed2023_20261128_182507/WE/paper-validation/REPORT.md) | [中途](../MTPOMO-WE/runs/mtpomo_four_n100_seed2023_20261128_182507/WE/paper-validation/watch.log) · [最终](../MTPOMO-WE/runs/mtpomo_four_n100_seed2023_20261128_182507/WE/paper-validation/final-watch.log) | [报告](../MTPOMO-WE/runs/mtpomo_four_n100_seed2023_20261128_182507/WE/validation/report.md) · [CSV](../MTPOMO-WE/runs/mtpomo_four_n100_seed2023_20261128_182507/WE/validation/history.csv) |
| EMNH | gpu03 · 3090 #4 | [日志](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH/train.log) | [报告](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH/paper-validation/REPORT.md) | [中途](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH/paper-validation/watch.log) · [最终](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH/paper-validation/final-watch.log) | [报告](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH/validation/report.md) · [CSV](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH/validation/history.csv) |
| NHDE | gpu05 · 4090 #0 | [日志](../MTPOMO-NHDE/runs/mtpomo_four_n100_seed2023_20261128_182507/NHDE/train.log) | [报告](../MTPOMO-NHDE/runs/mtpomo_four_n100_seed2023_20261128_182507/NHDE/paper-validation/REPORT.md) | [中途](../MTPOMO-NHDE/runs/mtpomo_four_n100_seed2023_20261128_182507/NHDE/paper-validation/watch.log) · [最终](../MTPOMO-NHDE/runs/mtpomo_four_n100_seed2023_20261128_182507/NHDE/paper-validation/final-watch.log) | [报告](../MTPOMO-NHDE/runs/mtpomo_four_n100_seed2023_20261128_182507/NHDE/validation/report.md) · [CSV](../MTPOMO-NHDE/runs/mtpomo_four_n100_seed2023_20261128_182507/NHDE/validation/history.csv) |
| POCCO-C | gpu05 · 4090 #1 | [日志](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO/train.log) | [报告](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO/paper-validation/REPORT.md) | [中途](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO/paper-validation/watch.log) · [最终](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO/paper-validation/final-watch.log) | [报告](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO/validation/report.md) · [CSV](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO/validation/history.csv) |

## 论文评测

四个作者仓库发布了字节完全一致的 Bi-CVRP100 测试集，共 200 题。WE、EMNH、POCCO-C 扫描 101 个偏好。NHDE 扫描 40 个偏好并维护每题自己的非支配档案。每种方法都分别报告贪心 1 倍和 8 倍增强。按每个实例计算原点至参考点 (80,4) 的归一化 HV，再在 200 题上取均值。报告依次给出各任务 HV、两个目标端点、CVRP 前沿、同题单目标基线、训练 loss 及逐题路线。原论文的单任务数值单列为文献参照。

- WE、NHDE、POCCO-C 在第 1、50、100、150、200 轮按论文协议评测。EMNH 在第 20、760、1500、2260、3000 轮做完整六层适配，每个子策略 20 步，最终生成 101 个偏好策略。
- 中途使用 CPU 评作者 CVRP100；训练中点（第 100 轮或 EMNH 第 1500 轮）和末轮也正式评测全部 16 个 MVMoE 任务各自发布的前 200 道题。末轮使用该方法的 GPU。CPU 与 GPU 耗时分别记录。
- 轻量监控每任务取第 201–216 题，覆盖 6 个已见和 10 个未见组合，使用 5 个偏好和单倍增强。含回程取货的任务使用 80 个合法起点，其余使用 100 个。EMNH 中途轻量探针为两层、每个子模型 6 步，正式报告使用完整适配。可见[验证题集清单](../downloads/mtpomo_paper/validation_data_n100/manifest.json)。

## 训练设定与快照

四个版本共享原 MTPOMO 的训练任务、车辆动态状态和可行性掩码。WE 与 NHDE 的训练源码固定在 [8f46ebb](../scripts/runs/mtpomo_four_n100_seed2023_20261128_182507/source-commit.txt)。POCCO-C 根据作者设定重新从头训练，每批按 N−19 加权选择 20–100 个客户，采用训练时实际调用的数据生成路径，将需求除以 30。[混合规模源码](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/pocco-mixed-source/source-commit.txt) · [旧固定 N=100 日志](../MTPOMO-POCCO/runs/mtpomo_four_n100_seed2023_20261128_182507/POCCO-fixed100-archive/train.log)

EMNH 依据论文算法 2 用贪心解估计尺度，采用作者 seed 1234、独立的元训练与微调随机数流。[论文版训练源码](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/emnh-paper-source/) · [旧采样版日志](../MTPOMO-EMNH/runs/mtpomo_four_n100_seed2023_20261128_182507/EMNH-code-sampling-archive/train.log)
