# PMSA 多目标 CVRP

同一个 checkpoint 求解总里程 D、最长单车路线 M、实际出车数 V 的七个非空子集。每题一套坐标，同质车辆可主动回仓，每辆车执行一条非空闭合路线。D 和 M 计入回程，V 数仓库到客户的出发次数。

官方仓库提供了 MOTSP 代码。此目录直接导入其编码层、FiLM、结构注意力、边更新和 FFN，并按论文的 CVRP 描述接入 POMO 容量环境。上游版本为 [RongshengJia/PMSA @ c4dc1607](https://github.com/RongshengJia/PMSA/tree/c4dc1607315b1449ccd607e45da774d2ff961f9f)。[PMSA 原论文](https://proceedings.mlr.press/v306/jia26l.html)

## 训练

从 MTMO 仓库根目录执行：

```bash
conda activate easynco
cd PMSA/PMSA-main
python -m MOCVRP.train --device cuda:0 --output runs/pmsa-cvrp
```

默认沿用 PMSA 的 6 层、128 维、8 头、Adam、学习率 `1e-4`、第 180 轮学习率乘 0.1、200 轮、每轮 100,000 道新题、图批量 64。每批均匀抽 N=20…100，每位客户各作为一个起点。N=20/50/100 的容量分别为 30/40/50，中间规模按 WE-CA 的 40、70 两个分界划分。每道题训练 `--k 7` 个偏好，每个偏好分别编码和解码，按 K 平均梯度后更新一次。同样多的题和起点下，K=7 的偏好解码次数为原 K=1 的七倍。

- **模型。** encoder 前的 adapter 接收 D/M/V 的身份、偏好和图表示。单目标通道按各自权重融合，两两交互按权重乘积启用，三方交互在三个权重都为正时启用。原 PMSA 结构层接收融合后的偏好 token 和真实距离图。CVRP decoder 读取当前节点、剩余容量、当前路线长度、已完成路线最大长度及剩余总需求。
- **任务拆分。** 一半偏好名额按单、双、三目标族轮转，族内覆盖具体子集。精确端点在同一图批中至多出现一次。双目标在开边上分段，近端点有更高的采样密度。三目标轮换内部、近边和近角。
- **分配剩余名额。** 第 1 轮及默认每 4 轮，在固定的独立生成验证集上计算七项普通 HV。每个子集的当前 HV 与验证候选汇合后在该子集上取得的历史最好 HV 比较，用相对缺口分配额外名额。当含 V 的折中任务有可观测的车数切换区间时，一半该类额外抽样向这些区间倾斜。正式测试集独立于采样器。
- **训练回报。** 用加权和给同题同偏好的 POMO 路线排序，对每个严格胜负对使用 `logsigmoid(0.03 * (logp_win - logp_lose))` 的负值，轨迹 logp 为所选动作 log 概率之和。平局贡献零，按完整配对矩阵平均。默认使用原始成本单位。`--objective-scales D M V` 可以指定三个正尺度，评测会根据 checkpoint 换算输入偏好，使外部权重始终表示原始成本的加权和。[PoMtVRS 损失来源](https://github.com/Regina921/PoMtVRS/blob/81212157bd839493b50e05cc490fd6da451b3a2f/VRP100/trainer.py#L263-L275)

第 1 轮、第 4 轮的倍数以及末轮保存 checkpoint。继续训练时使用已保存的训练配置、优化器、随机状态与偏好采样状态：

```bash
python -m MOCVRP.train --device cuda:0 --resume runs/pmsa-cvrp/epoch-0100.pt
```

## 普通 HV 评测

```bash
python -m MOCVRP.evaluate --device cuda:0 --checkpoint runs/pmsa-cvrp/epoch-0200.pt \
  --augmentation 1 --output runs/pmsa-cvrp/hv-1x.json
python -m MOCVRP.evaluate --device cuda:0 --checkpoint runs/pmsa-cvrp/epoch-0200.pt \
  --augmentation 8 --output runs/pmsa-cvrp/hv-8x.json
```

默认读工作区的 200 道作者 CVRP100 题，数据获取方式见[原始评测协议](../../../docs/MTPOMO_PAPER_PROTOCOL.md)。`--data FILE` 可指定同格式文件，`--generate --size 100 --instances 200 --seed 1234` 可改用固定种子生成的数据。

按每个偏好在所有起点及增强中选加权成本最小的路线，在每道题的有效目标维度上算普通 HV，除以参考盒体积后对题取平均。单目标用端点的一维 HV，双目标用 101 个等距方向，三目标用 105 个单纯形网格方向。默认评七项，原 Bi-CVRP 比较可加 `--tasks DM`。CVRP100 的 D/M 参考点沿用 `(80,4)`。新增 V 维默认取 `N+1`，是非空路线数的严格上界；普通三维 HV 因此使用 `(80,4,101)`。这个车辆参考点是本项目的选择，跨方法对照时需固定。可用 `--reference D M V` 显式设置。
