# MTMO

MVMoE 与 PMOCO 的研究初始化工作区。两个项目的作者源码按下列提交原样保存；新增的下载工具、来源清单与说明位于仓库根目录和 `downloads/`。

`MTMO/` 是从 `Routing-MVMoE/` 复制的开发副本：先保存未经改动的副本提交，再在该目录实现多目标多任务融合。原始两个项目继续保留供对照。当前实现及与两篇原作的对应关系见[实施清单](docs/MTMO_PMOCO_ALIGNMENT.md)。

| 项目 | 上游来源 | 固定提交 |
| --- | --- | --- |
| [Routing-MVMoE](Routing-MVMoE/) | [RoyalSkye/Routing-MVMoE](https://github.com/RoyalSkye/Routing-MVMoE) | `af29e5af0595f94f3ecc3bc46d72df1089a62682` |
| [PMOCO](PMOCO/) | [Xi-L/PMOCO](https://github.com/Xi-L/PMOCO) | `8e734c819b0adaa2851c51ac800df5c5c7d5bbb6` |

PMSA 的单、双、三目标 CVRP 实现在 [PMSA 多目标 CVRP](PMSA/PMSA-main/MOCVRP/README.md)，含训练、恢复 checkpoint 和普通 HV 评测命令。

[PMOCO-PO 双目标 CVRP](PMOCO-PO/MOCVRP/README.md) 在独立的 PMOCO 副本上实现 encoder 前任务 adapter、分层偏好采样和全配对 PO，使用官方 decoder 和超网络。

## 保存范围

Git 跟踪两个项目的源码、原始 README 和 MIT 许可证、小型方法示意图、论文引用、下载脚本和校验清单。模型、数据集、基线结果、论文 PDF、论文源码压缩包及解压目录、海报和运行缓存由 [.gitignore](.gitignore) 排除，并保留在下载机器本地。

作者的原始 Git 历史在下载机器的 `.upstream-git/` 中保存。MTMO 中的源码为普通文件，便于后续开发；上游来源与提交见 [UPSTREAMS.json](UPSTREAMS.json)。[.gitattributes](.gitattributes) 禁用换行转换，保留作者文件的原始字节。

## 资源与恢复

- [下载记录和本地资源位置](DOWNLOADS.md)
- [逐文件来源与 SHA-256](downloads/file_manifest.csv)
- [论文引用](papers/references.bib)

获取被忽略的上游资源时，在仓库根目录执行：

```bash
conda activate easynco
bash downloads/download_repositories.sh
python downloads/download_papers.py | tee downloads/logs/papers.log
```

第一个脚本从固定的上游提交恢复本地缺失文件，已有文件保持原状；第二个脚本从官方出版平台下载论文和 LaTeX 源码包。两者的日志保存在 `downloads/logs/`。

MVMoE 官方仓库包含 48 个合成数据集、83 个基线结果文件、CVRPLIB/Solomon 实例和 9 个预训练模型。PMOCO 包含 12 个预训练模型；训练和测试实例由作者的 `get_random_problems` 在线生成，仓库没有独立静态数据包。

原项目的使用和引用方式见各自的 README；原始 MIT 许可证分别保存在 [Routing-MVMoE/LICENSE](Routing-MVMoE/LICENSE) 与 [PMOCO/LICENSE](PMOCO/LICENSE)。

## MTMO 训练与评测入口

当前实现以 MVMoE/4E 为主干，使用 PMOCO 的偏好条件解码器和原始 Tchebycheff 回报。主实验预设为 6 个训练任务、N=100、全局 batch 128。评测按同题、每组 200 个实例及 101 个偏好汇总，两种增强单独报告。[实施清单](docs/MTMO_PMOCO_ALIGNMENT.md) · [运行配置](configs/full_n100.json)

完整入口为 `bash scripts/run_full_mtmo.sh`，默认目录为 `runs/mtmo_pmoco_n100_seed2023`。脚本使用可见的一或两张 GPU，双卡平分全局 batch。单独入口为 `MTMO/train.py` 和 `MTMO/test.py`。旧版运行记录见[首次实现与训练协议](docs/IMPLEMENTATION_AND_RUN.md)。

## 原版 MTPOMO 的四条多目标实验线

四份代码均从 Routing-MVMoE 的 `af29e5af` 独立复制，在 `easynco` 环境中从各自目录运行。数据与预训练文件按上面的恢复命令下载。训练使用在线实例，六个已见 VRP 共享 MTPOMO 状态和可行性掩码。

| 目录和命令说明 | 训练与推理 |
|---|---|
| [MTPOMO-WE](MTPOMO-WE/README.md) | WE-CA 条件注意力，Dirichlet 偏好、加权和及 POMO 回报 |
| [MTPOMO-EMNH](MTPOMO-EMNH/README.md) | 双头元训练，随后按偏好层次微调；评测加载 `adapted.pt` |
| [MTPOMO-NHDE](MTPOMO-NHDE/README.md) | 异构注意力读取实例的非支配档案，偏好与多样性权重进入 MTPOMO 解码器；逐偏好更新档案 |
| [MTPOMO-POCCO](MTPOMO-POCCO/README.md) | POCCO-C 编码、稀疏解码专家和 POMO 轨迹成对胜负训练；正式训练逐批在 N=20–100 采样 |

正式 N=100 训练从仓库根目录执行 `bash scripts/train_mtpomo_n100.sh WE runs/we_n100`。将 `WE` 替换为 `EMNH`、`NHDE` 或 `POCCO`，为每种方法指定独立输出目录和可见 GPU。四组批量均为 64，起点最多 100 个。EMNH 采用作者种子 1234，其他三组采用 2023。POCCO-C 按 N−19 加权抽取 20 至 100 个客户，训练需求按作者实际调用的函数除以 30，评测使用发布题集自带的需求。WE 和 POCCO 各训练 200 轮，每轮 100,000 个新实例，初始学习率分别为 1e-4 和 3e-4。NHDE 训练 200 轮，每轮 5,000 个新实例，每批求解 20 次。EMNH 进行 3,000 次元更新，每次 100 步，完成后自动层次微调出 101 个偏好策略。[单卡启动脚本](scripts/train_mtpomo_n100.sh)

### 统一计分和评测

正式结果使用各自论文的评测器，主报告沿用 MTMO2 的任务表、双目标端点、前沿、同题基线和训练曲线。作者 Bi-CVRP100 题集由四个上游仓库发布，200 题逐字节相同。主指标按实例计算 HV 后取平均；1 倍和 8 倍增强分别报告。[正式协议、数据下载与运行命令](docs/MTPOMO_PAPER_PROTOCOL.md)

#### 训练中的定期验证

从仓库根目录准备一次验证集，再为每条训练线启动一个独立的 CPU 进程。第二条命令的输出目录与对应训练命令一致。训练从快照启动时，可附加 `--source-root <快照的仓库根目录>`。

```bash
python scripts/prepare_mtpomo_validation.py Routing-MVMoE/data runs/validation_data_n100
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/watch_mtpomo_validation.py WE runs/we_n100 runs/validation_data_n100
```

四组固定使用每个任务发布数据的第 201–216 题、5 个均匀偏好、单倍增强及原任务合法的 POMO 起点。16 个任务各自使用固定的 HV 参考矩形。每次评完更新训练输出目录下的 `validation/report.md` 和 `validation/history.csv`，列出平均前沿 HV、逐实例 HV、超出参考框的点数，以及两端偏好的总路程与最长单车路程。WE、NHDE、POCCO 在第 1 轮、之后每 5 轮验证。EMNH 在第 20 轮、之后每 80 轮及第 3000 轮验证。各模型相邻常规验证点间约有 7,800–8,000 次训练更新。

EMNH 每个中途快照独立做二层微调，每个子策略在 6 个训练任务上各更新一次，每批 4 题，再评测 5 个偏好。这些结果描述固定小预算下的适配能力。正式六层微调完成后，用最终偏好策略在同一验证集上另存 `validation/final-adapted/summary.json`。四种方法的监控使用修正的最长单车路程，与历史 MTMO2 的定义有别。

#### 共用候选池的补充评测

四种方法都最小化实际总路程与最长单车路程。每次抵达仓库结束一条路线，开放任务的回仓边长度为零。历史 [MTMO2](MTMO2/README.md) 使用 PMOCO 的旧版第二目标，已有结果适用于当时的计分口径。

从任一方法的目录执行以下命令。EMNH 的偏好网格应当与微调阶段一致。

```bash
python test.py --checkpoint PATH --problem ALL --problem_size 100 --preferences 101 \
  --test_episodes 200 --test_batch_size 16 --aug_factor 8 --output results/paired
```

默认先读本目录的发布数据，再查找同仓库的 `Routing-MVMoE/data`。用 `--data_root` 指定其它发布题集根目录，或用 `--generate --seed 2024` 复用同一批在线生成的实例。默认评测 N=100、8 倍增强，覆盖 6 个已见任务和 10 个未见组合。

每个实例将不同偏好、起点和增强产生的候选汇总，只保留非支配点和对应的完整路线。按每个报告偏好的加权和从该档案中选择一条路线，分别计算跨实例平均前沿的归一化 HV 和逐实例档案 HV 的均值，数值越大越好。NHDE 提供其原生档案。NPZ 中的 `archive_offsets` 按实例分段，`selected_archive_indices` 标识各报告偏好的路线，`archive_route_lengths` 给出含末尾仓库的有效长度。评测口径为候选池重选；各论文原表可能按生成偏好单独选解。

同规模、同任务使用固定 HV 参考点。CVRP 的 20、50、100 客户默认分别使用 (15, 3)、(40, 3)、(60, 3)。其他情况默认使用单位正方形下按规模计算的距离上界，参考框较宽。可用 `--references refs.json` 为本次规模的各任务提供研究用参考点，例如 `{"CVRP":[60,3],"OVRP":[50,4]}`。四种方法应使用同一份文件。`summary.json` 记录实际参考点、落在参考框外或边界上的均值点数、实例哈希、起点和增强预算。NHDE 奖励用的内部参考点在其 checkpoint 中单独记录。

从仓库根目录比较四份评测报告。脚本检查实例、偏好数量、起点、增强、参考点和选解规则，输出各任务、已见和未见任务的 mean-front HV 表。

```bash
python scripts/compare_mtpomo.py --we MTPOMO-WE/results/paired/summary.json \
  --emnh MTPOMO-EMNH/results/paired/summary.json --nhde MTPOMO-NHDE/results/paired/summary.json \
  --pocco MTPOMO-POCCO/results/paired/summary.json
```
