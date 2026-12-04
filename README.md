# MTMO

多任务、多目标车辆路径优化研究项目。在 MVMoE 或 MT-POMO 上共享跨任务的模型，在推理时通过偏好控制总路程、最长单车路程等目标之间的取舍。PMSA 的 CVRP 扩展还支持将实际出车数作为第三目标。

## 方法与入口

| 实现 | 方法 | 本地训练与评测产物 |
| --- | --- | --- |
| [MVMoE-PMOCO](MVMoE-PMOCO/README.md) | MVMoE/4E 与 PMOCO 偏好超网络 | `MVMoE-PMOCO/runs/` |
| [MTPOMO-PMOCO](MTPOMO-PMOCO/README.md) | 稠密 MT-POMO 与 PMOCO 偏好超网络 | `MTPOMO-PMOCO/results/mtmo2/` |
| [MTPOMO-WE](MTPOMO-WE/README.md) | MT-POMO 与 WE-CA 条件注意力 | `MTPOMO-WE/runs/` |
| [MTPOMO-EMNH](MTPOMO-EMNH/README.md) | MT-POMO 与 EMNH 元训练、层次微调 | `MTPOMO-EMNH/runs/` |
| [MTPOMO-NHDE](MTPOMO-NHDE/README.md) | MT-POMO 与 NHDE 非支配档案和多样性反馈 | `MTPOMO-NHDE/runs/` |
| [MTPOMO-POCCO](MTPOMO-POCCO/README.md) | MT-POMO 与 POCCO-C 条件计算、轨迹配对训练 | `MTPOMO-POCCO/runs/` |
| [PMOCO-PO](PMOCO-PO/MOCVRP/README.md) | 在 PMOCO 上加入任务 adapter、分层偏好采样和成对偏好优化 | `PMOCO-PO/runs/` |
| [WE-CA-Experiments](WE-CA-Experiments/README.md) | 固定 Bi-CVRP50 的边界采样、任务标识、PO 及 WE-CA 论文复现 | `WE-CA-Experiments/runs/` |
| [PMSA-MOCVRP](PMSA-MOCVRP/MOCVRP/README.md) | 复用 PMSA 结构注意力，求解 CVRP 的单、双、三目标组合 | `PMSA-MOCVRP/runs/` |

PMOCO 原论文复现的报告在 `PMOCO/runs/pmoco_table2_mocvrp100/REPORT.md` 和 `PMOCO/runs/pmoco_public_reproduction_20261119/REPORT.md`。CVRP20 的端点偏好消融设计见[实验说明](docs/PMOCO_ENDPOINTS_CVRP20.md)。

从 `PMOCO/runs/pmoco_public_reproduction_20261119/` 复算归档案例时，使用其中的 `evaluate.py`，并将同级实验目录 `pmoco_table2_mocvrp100/vendor/` 加入 `PYTHONPATH`。

四种 MT-POMO 适配方法的实验记录见[联合实验索引](docs/MTPOMO_FOUR_METHODS_RUN.md)。共享验证集在 `downloads/mtpomo_paper/validation_data_n100/`，当时的启动脚本、源码快照和基线缓存保存在 `scripts/runs/`。

## 环境与资源

在仓库根目录激活 `easynco`。首次准备或恢复本地数据和作者权重时运行下载脚本。

```bash
conda activate easynco
bash downloads/download_repositories.sh
```

原始上游目录包括 [Routing-MVMoE](Routing-MVMoE/)、[PMOCO](PMOCO/)、[PMSA](PMSA/) 和 [WE-CA](WE-CA/)。固定提交、下载地址、文件校验和论文引用见 [UPSTREAMS.json](UPSTREAMS.json)、[下载记录](DOWNLOADS.md)、[文件清单](downloads/file_manifest.csv)和[参考文献](papers/references.bib)。

数据集、权重、运行结果和论文下载件保存在本地，由 [.gitignore](.gitignore) 排除。作者的原始 Git 历史保存在本地的 `.upstream-git/`。

## 训练与评测

**MVMoE-PMOCO** 的完整训练和评测入口从仓库根目录运行。默认配置为六个训练任务、N=100、全局 batch 128。启动脚本从对应运行目录读取冻结源码和断点。 [运行配置](configs/full_n100.json) · [实现说明](docs/MTMO_PMOCO_ALIGNMENT.md) · [早期实验记录](docs/IMPLEMENTATION_AND_RUN.md)

```bash
bash scripts/run_full_mtmo.sh
python scripts/mtmo_status.py
```

**MTPOMO 的四种适配方法**共用下面的训练入口。选择 `WE`、`EMNH`、`NHDE` 或 `POCCO`，并指定该方法的输出目录。 [计算环境](docs/COMPUTE_ENVIRONMENT.md)

```bash
bash scripts/train_mtpomo_n100.sh WE MTPOMO-WE/runs/we_n100
```

正式评测使用各方法的论文推理协议，在同一固定题集上分别报告 1 倍和 8 倍增强结果。Bi-CVRP100 的主指标是 **逐题归一化 HV 的均值**，参考点为 `(80, 4)`。训练中轻量验证和候选池重选用的是独立协议。历史 MTPOMO-PMOCO 结果沿用 PMOCO 公开代码的旧版第二目标，汇总时应注明口径。 [正式评测协议](docs/MTPOMO_PAPER_PROTOCOL.md) · [MTPOMO-PMOCO 评测说明](MTPOMO-PMOCO/README.md)

轻量验证示例。第一条命令准备四种方法共用的固定验证集，第二条监控对应训练目录的 checkpoint。

```bash
python scripts/prepare_mtpomo_validation.py Routing-MVMoE/data downloads/mtpomo_paper/validation_data_n100
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/watch_mtpomo_validation.py \
  WE MTPOMO-WE/runs/we_n100 downloads/mtpomo_paper/validation_data_n100
```
