# 五个 Bi-CVRP50 实验相对官方 WE-CA 的代码差异

对照基准为作者仓库提交 `849f849da0abf950dd026446aa69b4b7a06d09af` 的固定规模 Bi-CVRP50。五个实验都通过本目录的入口运行，官方源码目录保留原始文件。下表的「替换或移出」指某段逻辑在对应实验的执行路径中被替代；官方文件的物理删除数为零。[官方训练配置](../WE-CA/WE-CA/MOCVRP/POMO/train_mocvrp_n50.py) · [官方训练器](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py) · [官方模型](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPModel.py)

| 实验 | 相对官方新增 | 替换或移出该实验执行路径 | 复用的核心代码 |
|---|---|---|---|
| 1 · `boundary` | 两端更密的偏好采样器 | 官方每批一次的 Dirichlet 抽样改为 Beta 抽样和端点吸附 | 原模型全部参数、容量约束、加权和 POMO 策略梯度 |
| 2 · `task` | 仓库节点的 D、M、DM 三行任务向量及其选择阈值 0.05 | 在 encoder 的仓库 embedding 输出上加选中向量，端点附近的偏好也参与训练 D、M 两行 | 官方单批训练函数，包含发题、Dirichlet 抽样、解码、损失与优化器更新 |
| 3 · `po` | 三个 adapter、两类偏好名额、用于估计偏好切换点的开发题 | 替换官方 Dirichlet 抽样；用所有严格胜负对的 PO 损失替换 POMO advantage 损失 | 官方节点与偏好 embedding、FiLM 注意力、decoder、路线目标和加权和 |
| 4 · `published` | 发布权重核验、两种增强的批量评测、表格对照及并行计时 | 用统一的报告入口组织作者的单次评测；模型训练更新次数为零 | 作者的固定和统一权重、200 道题、串行测试器与 HV 计算 |
| 5 · `scratch` | 从头训练与实验 4 对照的流程 | 评测权重来源由发布文件换成本次训练的第 200 轮 checkpoint | 作者训练器、训练配置及实验 4 的共同评测入口 |

## 实验 1 和 2 分别检验什么

**`boundary` 检验采样分布。** `make_model('boundary')` 直接返回官方 `CVRPModel`。`PreferenceSampler.sample` 取 `t ~ Beta(0.5, 0.5)`，构造偏好 `(t, 1-t)`；离端点小于 `0.005` 的样本取精确端点。`Trainer._train_one_batch` 根据每题 50 个候选的原始加权成本计算 POMO advantage，并按同一加权和选解。[采样器](sampler.py) · [模型构造](variants.py) · [训练入口](train.py)

**`task` 检验显式任务标识。** 在 `ObjectiveEncoder.forward` 中，设偏好为 `(w_D,w_M)`。当 `w_M ≤ 0.05` 时选 D 行，当 `w_D ≤ 0.05` 时选 M 行，其余选 DM 行。阈值 0.05 是本实验的设置，训练和评测共用同一判定。随后执行 `depot = depot + task_embedding[task]`，参数形状为 `(3,128)`，共 384 个，从零初始化。原始偏好向量继续进入 WE-CA 的偏好 embedding，仓库、客户和偏好 token 一同进入原有的六层 encoder。[实验 encoder](variants.py) · [官方 encoder](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPModel.py)

**D、M 两行如何得到训练。** `CVRPTrainer._train_one_batch` 调用 `np.random.dirichlet((1, 1), None)`，同批 64 道题共用一个偏好。此时 `w_D` 在 `[0,1]` 上均匀分布。按以上区间，D、M、DM 分别在期望 5%、5%、90% 的训练批次中被选中。例如 `(0.03,0.97)` 使用 M 行，用原始加权成本 `0.03D + 0.97M` 计算 POMO 回报和选择候选。评测精确端点 `(0,1)` 时仍选同一行，此时只按 M 选解。直接对照为按官方设置从头训练的实验 5。[官方单批训练函数](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py) · [实验训练调用](train.py)

## 实验 3 的三处算法改动

| 位置 | 具体改动 | 代码 |
|---|---|---|
| Encoder 首层 attention 前 | 对仓库和客户节点向量 `x` 增加 `t·A_D(x) + (1−t)·A_M(x) + 4t(1−t)·A_DM(x)`。每个 adapter 为 `Linear(128,32) → ReLU → Linear(32,128)`，最后一层零初始化，三个分支共新增 25,056 个参数。WE-CA 的偏好 token 单独拼接。 | [ObjectiveEncoder.forward、adapter](variants.py) |
| 训练偏好 | 每两次更新一次分层、一次自适应。分层依次覆盖八个区间；自适应用固定的 8 道开发题、5 个探测偏好得到候选，求加权和最优路线的切换位置，再在切换点两侧抽样。训练开始前及每轮末刷新；当候选没有切换点，自适应名额覆盖整个区间。 | [PreferenceSampler.sample](sampler.py) · [Trainer.refresh_sampler](train.py) · [复用的下凸包与分层函数](../PMOCO-PO/MOCVRP/POMO/preference_sampling.py) |
| 训练损失 | 对同题同偏好的全部 50 个候选，按 `t·D + (1−t)·M` 定胜负。每个严格胜负对使用 `−log σ(0.03 × (log p胜 − log p负))`，平局贡献零，按完整的每题 `50 × 50` 矩阵求平均。轨迹分数为各采样动作 log 概率之和。 | [rollout、preference_loss、Trainer._train_one_batch](train.py) |

## 实验 4、5 的运行代码

- **共同评测。** `evaluate` 读取作者的 N=50 配置及测试文件，对 200 道题扫描含端点的 101 个方向。串行路径调用官方 `CVRPTester.run`，用 `Pareto_sols`、`cal_ps_hv` 计算每题 HV，以 `(45,4)` 为参考点，除以 180，再对实例取平均。本地入口一次输出 1×、8× 的 HV、计时及端点原始 D、M 均值，并支持加载前三种模型。固定版与统一版的模型源文件和 N=50 测试数据相同。[统一评测入口](evaluate.py) · [官方测试器](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTester.py) · [官方评测脚本](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py)
- **实验 4。** `published` 分别核对并加载 WE-CA-50、WE-CA-U 权重，按表 1、2 的 Bi-CVRP50 行比较 HV、Gap 和时间。表 7 的 `solve_group` 将多个偏好与实例堆成一个 batch，复用训练好的编码层和 decoder，默认每组 4 个偏好。作者公开代码逐偏好串行运行，偏好并行是本地按论文描述补写的计时实现。表 8 的理想点和参考点记录在表格配置中。[实验驱动](reproduce.py) · [并行计时](parallel_timing.py) · [论文表格与权重映射](paper_tables.json)
- **实验 5。** `train_official` 读取作者入口的配置，设置运行设备、日志目录并调用 `config.Trainer(...).run()`，使用原始在线发题、Dirichlet、WS-POMO 和学习率计划。`scratch` 读取实验 4 的报告，拿本次第 200 轮权重走同一评测，再报告相对论文和本地发布权重的差值。默认只训练固定 N=50；显式选择统一模型训练时调用作者的混合规模入口，测试规模仍为 50。[训练与比较](reproduce.py) · [固定规模官方入口](../WE-CA/WE-CA/MOCVRP/POMO/train_mocvrp_n50.py) · [统一模型官方入口](../WE-CA/WE-CA/MOCVRP/POMO-U/train_mocvrp.py)

## 三个训练变体共用的运行改动

`train.py` 读取官方配置并使用官方 `_train_one_epoch` 的 batch 循环。新增选择变体、种子、输出位置和断点的命令行入口，封装每轮日志、原子写 checkpoint 及恢复随机状态。实验 1、3 用独立的 CPU 随机数流调用作者的在线生成器，可按种子配对训练图。实验 2 由官方单批函数直接调用 `env.load_problems`，题目与动作沿用官方 Torch 随机流。实验 2 与实验 1、3 使用相同种子时，三组仍可抽到不同训练图。三个变体默认仍为每批 64 题共享 1 个偏好、每题 50 个 POMO 起点、200 轮 × 100,000 题。环境直接采用作者的容量掩码和包含回仓边的最长路线计算。[训练封装](train.py) · [官方环境](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPEnv.py)

新 `task` checkpoint 保存任务区间宽度 `task_endpoint_width`，以及 NumPy 和 Torch 的随机状态。评测时读取权重记录的区间宽度。旧权重缺少该字段时使用宽度 0，沿用当时只在精确端点选 D、M 行的规则。从旧断点续训会在日志标出切换，此后的轮次使用官方连续采样和宽度 0.05。若旧断点来自更早的边界采样版本，日志也会提示原采样协议。用于比较新任务划分效果的权重应从头按新协议训练。[Trainer.save 和 Trainer.restore](train.py) · [评测入口](evaluate.py)
