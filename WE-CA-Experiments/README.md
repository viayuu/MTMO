# WE-CA · Bi-CVRP50

三个训练变体和两个复现实验都在 Bi-CVRP50 上测试。原仓库保存在同级 `WE-CA/`，固定提交为 `849f849da0abf950dd026446aa69b4b7a06d09af`。模型使用 WE-CA 自己的偏好 token、FiLM 编码器与 POMO 解码器。[官方代码](https://github.com/Bill-CJB/WE/tree/849f849da0abf950dd026446aa69b4b7a06d09af) · [ICLR 2025 论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/78efbc5386c5a7c241e7fcc482d3c3dc-Paper-Conference.pdf)

| 实验 | 策略和训练损失 | 偏好采样 |
|---|---|---|
| 1 · `boundary` | 官方固定规模 WE-CA，POMO 策略梯度 | 两端密、中间疏 |
| 2 · `task` | 按偏好区间选择仓库任务向量 D、M 或 DM，共新增 384 个参数 | 官方 Dirichlet(1,1)，每批共用一个偏好 |
| 3 · `po` | 三个偏好加权的残差 adapter，全候选对偏好优化 | 分层、自适应各占一半名额 |
| 4 · `published` | 加载作者发布的固定模型与统一模型，复算论文中 Bi-CVRP50 的结果 | 101 个均匀测试偏好 |
| 5 · `scratch` | 调用作者原始训练器从零训练，复用实验 4 的测试入口，与论文和本机发布权重结果比较 | 固定规模训练使用官方 Dirichlet(1,1) |

逐项的代码增删、替换和官方函数入口见[五个实验的代码差异](CODE_CHANGES.md)。

### 边界采样与任务标识

记偏好为 `(t, 1-t)`，依次对应总路程 D 和最长闭合路线 M。实验 1 抽取 `t ~ Beta(0.5, 0.5)`。密度从中间向两端连续升高。距端点小于官方测试网格半个间距（0.005）的样本归到相应端点，其余偏好保留连续值。每个精确端点的理论概率约为 4.51%。

实验 2 直接调用 WE-CA 的批次训练函数，每次更新按官方 `Dirichlet(1,1)` 采样。训练和评测都用本实验设定的阈值 `0.05` 选择仓库任务向量。当 M 的权重不高于 0.05 时用 D，当 D 的权重不高于 0.05 时用 M，其余用 DM。三行向量在训练批次中的理论使用比例依次为 5%、5%、90%。例如偏好 `(0.97,0.03)` 使用 D 向量，官方偏好 token 仍接收 `(0.97,0.03)`，训练回报为 `−(0.97D + 0.03M)`。

### 偏好优化

实验 3 在首层 attention 前对仓库和客户 embedding 应用三个 `Linear(128,32) → ReLU → Linear(32,128)` 残差 adapter。输出层零初始化，三个分支系数依次是 `t`、`1-t` 和 `4t(1-t)`。同题同偏好的 50 个 POMO 候选按 `tD+(1-t)M` 比较。使用轨迹 log 概率之差计算成对损失，固定 `β=0.03`，覆盖所有严格胜负对，平局贡献零。

每批抽一个偏好，连续两次更新分别使用分层和自适应采样。分层部分轮流覆盖八个区间。自适应部分沿用 PMOCO-PO 的做法：在 8 道独立开发题上用 5 个偏好取得候选，求出加权和最优候选切换的位置，再在切换点两侧采样。初始模型先估一次，此后每轮刷新；如果当前开发题没有提供任何切换位置，自适应名额在整个偏好区间内均匀抽取，并在日志中记录；分层名额仍占一半。开发题只用于确定采样位置。

### 数据与评测

- 官方生成器在线生成训练图，仓库及客户坐标均匀分布在单位正方形，需求从 1 至 9 采样后除以 40。三个变体每批 64 道题共享 1 个偏好，每题 50 个起点，每轮 10 万道题，共 200 轮。Adam 学习率 `1e-4`、权重衰减 `1e-6`，milestone 180、倍率 0.1。
- 官方固定规模训练器没有运行独立验证集。三个变体沿用这一设置。测试始终使用作者发布的 200 道题，固定模型与统一模型目录中的数据文件逐字节相同。
- 每题每个偏好独立按加权和选解，1×、8× 分别在 50、400 个候选中选择。官方环境把回仓边计入刚结束的路线。用参考点 `(45,4)` 和理想点 `(0,0)` 对每题计算 HV、除以 180，然后对 200 题取平均。另外输出精确两个端点的原始 D、M 均值。

### 运行

命令从 MTMO 根目录执行，产物写入 `WE-CA-Experiments/runs/`。在新 checkout 中先运行 `bash downloads/download_repositories.sh` 恢复 Git 忽略的权重和数据。作者评测使用的额外 Python 包为 `einops` 和 `hvwfg`。

```bash
conda activate easynco
python WE-CA-Experiments/train.py boundary --seed 2023
python WE-CA-Experiments/train.py task --seed 2023
python WE-CA-Experiments/train.py po --seed 2023
python WE-CA-Experiments/evaluate.py task WE-CA-Experiments/runs/task/checkpoint_mocvrp-200.pt
```

三条训练命令各自独立。用固定种子可复跑各组，所有组在同一份测试题上配对比较。三个变体均支持 `--resume FILE`，评测可用 `--output FILE` 保存 JSON。

```bash
python WE-CA-Experiments/reproduce.py published
python WE-CA-Experiments/reproduce.py scratch
```

实验 4 完成后，同一输出目录下才能执行实验 5。默认从头训练固定规模 N=50 的 WE-CA。表 2 的 WE-CA-U 在实验 4 使用官方统一模型权重；如要从头复现这两个统一模型数值，运行 `scratch --include-unified-training`，会额外执行作者的混合规模训练，同样只在 N=50 上测试。

表 1、2 的固定规模数值共用一次推理。表 7 同时记录串行和偏好并行用时；作者给出了并行方法，没有发布对应计时程序或偏好分批宽度。本地实现默认每次并行 4 个偏好，报告包含硬件和实际用时。表 8 给出 HV 的参考点。完整论文目标值、权重及数据校验值在 [paper_tables.json](paper_tables.json)。

### 发布权重复测（2026-12-04，单张 RTX 3090）

| 论文行 | 1× HV，论文 / 实测 | 8× HV，论文 / 实测 |
|---|---:|---:|
| WE-CA-50（表 1、2） | 0.4090 / 0.408951 | 0.4104 / 0.410377 |
| WE-CA-U（表 2，测试规模 50） | 0.4089 / 0.408847 | 0.4103 / 0.410266 |

四个值在论文展示的四位小数上有三项一致。WE-CA-U 的 1× 另用作者 `POMO-U/test_mocvrp_n50.py` 原评测流程核对，输出也是 0.4088。表 7 的固定模型串行 / 并行分别实测 7.76 / 5.14 秒，论文为 12 / 6 秒；本地并行与串行的 HV 差为 0.000084。[本地实验 4 报告](runs/paper/published/report.json)
