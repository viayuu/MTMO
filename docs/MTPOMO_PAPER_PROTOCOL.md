# 四种 MTPOMO 方法的论文口径

正式报告位于每种训练输出的 `paper-validation/REPORT.md`。报告保留 MTMO2 的快照信息、与上一同协议轮次的差值、任务指标、两个偏好端点、CVRP 前沿、同题单目标参照、训练损失及逐题路线。历史 MTMO2 使用另一种最长路线计分，这里沿实际车辆分段复算。

| 方法 | 正式训练 | Bi-CVRP100 推理 |
|---|---|---|
| WE-CA | N=100，200 轮，每轮 100,000 题，B=64，Adam 初始学习率 1e-4 | 扫描 101 个均匀偏好，每个偏好分别按加权和选择该次解码的最佳路线。 [作者代码](https://github.com/Bill-CJB/WE/tree/849f849da0abf950dd026446aa69b4b7a06d09af/WE-CA/MOCVRP/POMO) |
| EMNH | N=100，3,000 次元更新，每次 100 个内循环步骤，B=64。完整适配包含六层二分和 101 个子策略，每个子策略更新 20 次 | 每个偏好用其专属策略，每次在起点及增强内按加权和取最优。尺度估计遵循论文算法 2 的贪心解码，依次轮换训练变体构造适配数据。 [论文附录](https://proceedings.neurips.cc/paper_files/paper/2023/file/b1efde53be364a73914f58805a001731-Supplemental-Conference.pdf) · [作者实现](https://github.com/Bill-CJB/EMNH/blob/f5740a86a1747706efd9a85ac879e6481c30cc8b/CVRP/run.py) |
| NHDE | N=100，200 轮，每轮 5,000 个新实例，B=64，每批 20 次偏好求解，初始学习率 1e-4 | 打乱 40 个等距偏好，逐步提高多样性权重。以最多 20 个邻居做局部档案更新，每轮最多保留 200 个候选，最后全局筛非支配解。 [作者配置与测试器](https://github.com/Bill-CJB/NHDE/tree/f9bca1b7a2879d441c612e38355a38597171ee0c/NHDE-P/MOCVRP/POMO) |
| POCCO-C | 每批按 N−19 加权抽取 20 至 100 个客户，200 轮，每轮 100,000 题，B=64，初始学习率 3e-4。作者训练环境实际调用的生成器在整个区间均将需求除以 30 | 101 个偏好，8 倍时同时作几何增强及偏好比例缩放。训练截断值 50，作者测试器设为 10。每个偏好从其自身起点、增强中选择最佳路线。8 倍时按作者每 100 题共享一组缩放系数，实际拆小批不改变缩放。 [作者训练生成器](https://github.com/mingfan321/POCCO/blob/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOCVRP/MOCVRProblemDef.py) · [作者求解器](https://github.com/mingfan321/POCCO/tree/79fa144be4383826a359b00c45dcbe0408ad2232/POCCO-C/MOCVRP/POMO) |

四种方法按 MTPOMO 的六类训练环境抽题，共享车辆约束和合法起点。NHDE 将偏好与多样性权重拼入 MTPOMO 解码上下文。原论文把同一套前沿机制接在 PMOCO 或 MDRL 上。普通 CVRP100 有 100 个合法起点，含回程取货的任务按 MTPOMO 环境取 80 个。论文未规定跨 VRP 变体的训练比例、随机数流和中途评测频率，本实验沿用任务均匀采样并记录这些设置。

## 正式评测

四组使用同一份作者发布的 200 题。需求张量已归一化，直接读取。理想点为 (0,0)，Bi-CVRP100 参考点为 (80,4)。在每个实例上计算非支配解覆盖的二维面积，除以 320，再对 200 题取平均。1 倍、8 倍增强分别报告。NHDE 同时报平均非支配解数；其端点从每实例最终档案中提取。其他方法按生成偏好报告端点。报告中排除模型加载、路线复算和基线推理的时间，另记实际设备与批量。CPU 中期耗时不能复现论文的 GPU 耗时。

```bash
mkdir -p downloads/mtpomo_paper
curl -fL https://raw.githubusercontent.com/Bill-CJB/EMNH/f5740a86a1747706efd9a85ac879e6481c30cc8b/test_cvrp/testdata_cvrp_size100.pt \
  -o downloads/mtpomo_paper/testdata_cvrp_size100.pt
sha256sum downloads/mtpomo_paper/testdata_cvrp_size100.pt
```

SHA-256 为 `172423c0031c9aa1c5b9ac891fa838f32a959ef63b9dfeaa9892beed2d426caf`。同题参照运行原版 MTPOMO 和 MVMoE/4E 的发布权重。单目标传统求解器仅在能逐题匹配时报告总距离 Gap。最后一轮还在 MVMoE 发布数据的每个任务前 200 题上运行相同推理预算，参考框继续固定为 (80,4)。这 16 项是方法迁移到多任务后的结果。

中期正式评测在 CPU 独立进行。WE、NHDE、POCCO-C 使用第 1、50、100、150 轮快照；EMNH 使用第 20、760、1500、2260 轮，针对每个快照重新进行完整的 101 策略适配。训练完毕后，独立的最终评测进程使用对应 GPU 评第 200 轮或 EMNH 第 3000 轮的完整微调模型。另设独立的中点进程，在第 100 轮（EMNH 第 1500 轮）对 16 个任务运行每任务 200 题、两种增强的完整评测。另有较频繁的 16 题轻量验证，保存在 `validation/`。

从仓库根目录为每种方法各启动三个独立进程，替换方法、输出路径并设置最终评测的可见 GPU。训练从源码快照启动时，传入相应的 `--train-source`，第二个源码根目录参数用于定位论文评测代码。

```bash
python scripts/watch_mtpomo_paper.py WE MTPOMO-WE/runs/we_n100 . \
  --author-data downloads/mtpomo_paper/testdata_cvrp_size100.pt --data-root Routing-MVMoE/data
python scripts/watch_mtpomo_paper.py WE MTPOMO-WE/runs/we_n100 . --midpoint-tasks \
  --author-data downloads/mtpomo_paper/testdata_cvrp_size100.pt --data-root Routing-MVMoE/data
CUDA_VISIBLE_DEVICES=0 python scripts/watch_mtpomo_paper.py WE MTPOMO-WE/runs/we_n100 . --final \
  --author-data downloads/mtpomo_paper/testdata_cvrp_size100.pt --data-root Routing-MVMoE/data
```
