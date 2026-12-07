# 五个 WE-CA Bi-CVRP50 实验的代码改动

「原代码」取自 WE-CA 作者提交 `849f849da0abf950dd026446aa69b4b7a06d09af`，「现代码」取自本目录的实验实现及其复用函数。每段摘录保留源码中的变量名，链接定位到片段起始行。两个目标分别是总路程 `D` 和最长闭合路线 `M`，偏好为 `(w_D, w_M)`。

## 实验一 · 边界偏好采样（`boundary`）

### 改动一 · 用 Beta 采样增加两端偏好

**原代码**

官方每批抽取一个 `Dirichlet(1,1)` 向量。两目标时，第一个权重在 `[0,1]` 上均匀分布，第二个权重为它的补数。

[MOCVRPTrainer.py 第 152 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L152)

```python
alpha = 1
pref = np.random.dirichlet((alpha, alpha), None)
pref = torch.tensor(pref).float()
```

**现代码**

从 `Beta(0.5, 0.5)` 抽取第一个权重，两端的样本更多。距离端点小于 `0.005` 时吸附到精确端点，其余样本保留连续值。例如 `t=0.003` 会形成 `(0,1)`，`t=0.20` 会形成 `(0.20,0.80)`。

[sampler.py 第 15 行](sampler.py#L15)

```python
def sample(self, k):
    if self.variant == 'boundary':
        # Continuous U-shaped density. Give the two endpoint evaluation cells
        # their exact labels; keep every other draw continuous.
        weights = self.rng.beta(.5, .5, size=k)
        half_cell = .5 / 100  # 101 evenly spaced WE-CA test preferences
        weights[weights < half_cell] = 0.
        weights[weights > 1 - half_cell] = 1.
        self.draws += k
        return weights.tolist()
```

### 改动二 · 将新偏好接入官方 WE-CA 的 POMO 训练

**原代码**

官方从环境生成训练题，固定规模配置走 `WS` 分支。代码里的 `tch_reward` 是历史变量名，执行的成本为 `w_D * D + w_M * M`。当成本取负变为回报后，用同题 50 个起点的均值计算 advantage。

[MOCVRPTrainer.py 第 149 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L149)

```python
self.model.train()
self.env.load_problems(batch_size)
```

[MOCVRPTrainer.py 第 178 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L178)

```python
# reward was negative, here we set it to positive to calculate TCH
reward = - reward
if self.trainer_params['dec_method'] == "WS":
    tch_reward = (pref * reward).sum(dim=2)
elif self.trainer_params['dec_method'] == "TCH":
    z = torch.ones(reward.shape).cuda() * 0.0
    tch_reward = pref * (reward - z)
    tch_reward, _ = tch_reward.max(dim=2)
else:
    return NotImplementedError

# set back reward and group_reward to negative
reward = -reward
tch_reward = -tch_reward

log_prob = prob_list.log().sum(dim=2)
## shape = (batch, group)

tch_advantage = tch_reward - tch_reward.mean(dim=1, keepdim=True)

tch_loss = -tch_advantage * log_prob # Minus Sign
# shape = (batch, group)
loss_mean = tch_loss.mean()
```

**现代码**

`boundary` 直接构造官方 `CVRPModel`。本地训练器用独立的 CPU 随机流调用同一个在线发题函数，再把题移到训练设备。每批取一个 `t`，仍用加权和计算 POMO loss，并用同一成本选出每题记录到日志的候选。

[variants.py 第 61 行](variants.py#L61)

```python
def make_model(variant, **model_params):
    model = CVRPModel(**model_params)
    if variant != 'boundary':
        model.encoder = ObjectiveEncoder(model.encoder, variant)
    return model
```

[train.py 第 92 行](train.py#L92)

```python
self.model.train()
# The two custom samplers share a reproducible stream of online WE-CA graphs.
with torch.random.fork_rng(devices=[]), torch.device('cpu'):
    torch.set_rng_state(self.graph_rng.get_state())
    problems = get_random_problems(batch_size, self.env.problem_size)
    self.graph_rng.set_state(torch.get_rng_state())
self.env.load_problems(batch_size, problems=tuple(x.to(self.device) for x in problems))
t, = self.sampler.sample(1)
pref = torch.tensor([t, 1 - t], dtype=torch.float32, device=self.device)
costs, log_prob = rollout(self.model, self.env, pref)
weighted = (costs * pref).sum(dim=-1)
if self.variant == 'po':
    loss = preference_loss(weighted, log_prob)
else:
    reward = -weighted
    loss = -((reward - reward.mean(dim=1, keepdim=True)) * log_prob).mean()
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
best = costs[torch.arange(batch_size), weighted.argmin(dim=1)].mean(dim=0)
return best[0].item(), best[1].item(), loss.item()
```

## 实验二 · 仓库任务向量（`task`）

### 改动一 · 在仓库嵌入上加一行任务向量

**原代码**

仓库、客户、偏好分别做线性嵌入，拼接后进入六层 encoder。

[MOCVRPModel.py 第 102 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPModel.py#L102)

```python
def forward(self, depot_xy, node_xy_demand, pref):
    # depot_xy.shape: (batch, 1, 2)
    # node_xy_demand.shape: (batch, problem, 3)

    embedded_depot = self.embedding_depot(depot_xy)
    # shape: (batch, 1, embedding)
    embedded_node = self.embedding_node(node_xy_demand)
    # shape: (batch, problem, embedding)

    embedded_pref = self.embedding_pref(pref)[None, None, :].repeat(depot_xy.shape[0], 1, 1)

    out = torch.cat((embedded_depot, embedded_node, embedded_pref), dim=1)

    for layer in self.layers:
        out = layer(out)

    return out
```

**现代码**

复用原来的三个嵌入层和 encoder 层，另加一个零初始化的 `(3,128)` 参数矩阵，共 384 个参数。三行分别对应 D、M、DM。选中向量加到仓库嵌入，客户嵌入照常拼接。

[variants.py 第 22 行](variants.py#L22)

```python
def __init__(self, encoder, variant):
    super().__init__()
    self.embedding_depot = encoder.embedding_depot
    self.embedding_node = encoder.embedding_node
    self.embedding_pref = encoder.embedding_pref
    self.layers = encoder.layers
    self.variant = variant
    dim = self.embedding_node.out_features
    if variant == 'task':
        self.task_endpoint_width = 0.05
        self.task_embedding = nn.Parameter(torch.zeros(3, dim))
```

[variants.py 第 40 行](variants.py#L40)

```python
def forward(self, depot_xy, node_xy_demand, pref):
    depot = self.embedding_depot(depot_xy)
    wd, wm = pref.unbind()
    if self.variant == 'task':
        # Bin only the task ID. WE-CA still receives the sampled preference.
        width = self.task_endpoint_width
        task = torch.where(wm <= width, 0, torch.where(wd <= width, 1, 2))
        depot = depot + self.task_embedding[task]
    nodes = torch.cat((depot, self.embedding_node(node_xy_demand)), dim=1)
```

偏好 token 继续接收原始权重。例如 `(0.03,0.97)` 选 M 向量，偏好嵌入仍读入 `(0.03,0.97)`。两个精确端点也落入对应的 D、M 区间。

[variants.py 第 53 行](variants.py#L53)

```python
# WE-CA's native preference token and its FiLM attention layers.
embedded_pref = self.embedding_pref(pref)[None, None, :].expand(nodes.size(0), 1, -1)
out = torch.cat((nodes, embedded_pref), dim=1)
for layer in self.layers:
    out = layer(out)
return out
```

### 改动二 · 单批训练直接调用官方实现

**原代码**

官方单批函数负责在线发题、抽取一组偏好并启动 rollout。

[MOCVRPTrainer.py 第 145 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L145)

```python
def _train_one_batch(self, batch_size):

    # Prep
    ###############################################
    self.model.train()
    self.env.load_problems(batch_size)

    alpha = 1
    pref = np.random.dirichlet((alpha, alpha), None)
    pref = torch.tensor(pref).float()

    reset_state, _, _ = self.env.reset()

    self.model.pre_forward(reset_state, pref)
```

**现代码**

任务分支调用同一个单批函数。已经包装好的 encoder 在 `pre_forward` 中选择任务向量，因此原来的发题、均匀偏好、POMO loss 和优化器更新都继续执行。例如 `(0.03,0.97)` 的训练成本仍为 `0.03D + 0.97M`。默认区间宽度 `0.05` 下，D、M、DM 在训练批次中的理论使用比例为 5%、5%、90%。

[train.py 第 88 行](train.py#L88)

```python
def _train_one_batch(self, batch_size):
    if self.variant == 'task':
        # Use the author's graph generation, Dirichlet draw, rollout and POMO update verbatim.
        return super()._train_one_batch(batch_size)
```

### 改动三 · 在 checkpoint 中记录任务区间宽度

**原代码**

官方 tester 构造标准 `Model`，再从传入或按路径读取的 checkpoint 加载模型参数。

[MOCVRPTester.py 第 50 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTester.py#L50)

```python
# ENV and MODEL
self.env = Env(**self.env_params)
self.model = Model(**self.model_params)

# Restore
if checkpoint_dict:
    self.model.load_state_dict(checkpoint_dict['model_state_dict'])
else:
    model_load = tester_params['model_load']
    checkpoint_fullname = '{path}/checkpoint_mocvrp-{epoch}.pt'.format(**model_load)
    checkpoint = torch.load(checkpoint_fullname, map_location=device)
    self.model.load_state_dict(checkpoint['model_state_dict'])
```

**现代码**

训练保存当前 `task_endpoint_width`。评测先构造对应变体，再从权重恢复区间宽度。缺少该字段的旧权重按宽度 `0` 评测，也就是只有精确 `(1,0)` 和 `(0,1)` 使用独立的 D、M 向量。

[train.py 第 134 行](train.py#L134)

```python
if self.variant == 'task':
    # Store NumPy's MT19937 keys as plain integers for weights_only loading.
    algorithm, keys, *position = np.random.get_state()
    state['numpy_rng'] = (algorithm, keys.tolist(), *position)
    state['task_endpoint_width'] = self.model.encoder.task_endpoint_width
```

[evaluate.py 第 47 行](evaluate.py#L47)

```python
factory = MOCVRPTester.Model
if variant not in ('official', 'unified'):
    def factory(**params):
        return make_model(variant, **params)

with patch.object(MOCVRPTester, 'Model', factory):
    tester = MOCVRPTester.CVRPTester(official.env_params, official.model_params, config,
                                      checkpoint_dict=saved)
if variant == 'task':
    # Older checkpoints were trained with task IDs only at the exact endpoints.
    tester.model.encoder.task_endpoint_width = saved.get('task_endpoint_width', 0.)
```

续训入口读到已有字段时沿用它。旧 checkpoint 缺少字段时，会用当前 encoder 默认的 `0.05` 继续训练并记日志。独立评测旧权重和用旧权重继续训练的默认宽度由各自入口决定。

[train.py 第 148 行](train.py#L148)

```python
self.model.load_state_dict(state['model_state_dict'])
if self.variant == 'task':
    if 'task_endpoint_width' in state:
        self.model.encoder.task_endpoint_width = state['task_endpoint_width']
    else:
        self.logger.info('Continuing an exact-endpoint task checkpoint with endpoint width %g.',
                         self.model.encoder.task_endpoint_width)
```

## 实验三 · 成对偏好优化（`po`）

### 改动一 · 在 encoder 首层之前加入三个残差 adapter

**原代码**

仓库、客户的基础嵌入直接和偏好 token 拼接。

[MOCVRPModel.py 第 106 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPModel.py#L106)

```python
embedded_depot = self.embedding_depot(depot_xy)
# shape: (batch, 1, embedding)
embedded_node = self.embedding_node(node_xy_demand)
# shape: (batch, problem, embedding)

embedded_pref = self.embedding_pref(pref)[None, None, :].repeat(depot_xy.shape[0], 1, 1)

out = torch.cat((embedded_depot, embedded_node, embedded_pref), dim=1)

for layer in self.layers:
    out = layer(out)

return out
```

**现代码**

为总路程、最长路线、联合目标分别构造一个 `128 → 32 → 128` adapter，中间用 ReLU，最后一层权重和偏置置零。三个分支共新增 25,056 个参数。

[variants.py 第 14 行](variants.py#L14)

```python
def adapter(dim):
    layers = nn.Sequential(nn.Linear(dim, dim // 4), nn.ReLU(), nn.Linear(dim // 4, dim))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers
```

[variants.py 第 29 行](variants.py#L29)

```python
dim = self.embedding_node.out_features
if variant == 'task':
    self.task_endpoint_width = 0.05
    self.task_embedding = nn.Parameter(torch.zeros(3, dim))
elif variant == 'po':
    self.distance_adapter = adapter(dim)
    self.makespan_adapter = adapter(dim)
    self.joint_adapter = adapter(dim)
```

仓库和客户节点先分别编码，然后对拼接后的节点向量 `nodes` 加三个残差。分支系数依次为 `w_D`、`w_M`、`4 * w_D * w_M`。例如 `(1,0)` 只打开总路程分支，`(0.5,0.5)` 的三个系数分别为 `0.5、0.5、1`。随后拼接原 WE-CA 的偏好 token。

[variants.py 第 48 行](variants.py#L48)

```python
nodes = torch.cat((depot, self.embedding_node(node_xy_demand)), dim=1)
if self.variant == 'po':
    nodes = (nodes + wd * self.distance_adapter(nodes) + wm * self.makespan_adapter(nodes)
             + (4 * wd * wm) * self.joint_adapter(nodes))

# WE-CA's native preference token and its FiLM attention layers.
embedded_pref = self.embedding_pref(pref)[None, None, :].expand(nodes.size(0), 1, -1)
out = torch.cat((nodes, embedded_pref), dim=1)
for layer in self.layers:
    out = layer(out)
return out
```

### 改动二 · 交替使用分层偏好与自适应偏好

**原代码**

每次更新独立抽取一组均匀的二目标偏好。

[MOCVRPTrainer.py 第 152 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L152)

```python
alpha = 1
pref = np.random.dirichlet((alpha, alpha), None)
pref = torch.tensor(pref).float()
```

**现代码**

每个训练 batch 调用一次 `sample(1)`。偶数序号的抽样轮流覆盖八个区间，奇数序号的抽样在候选路线切换点的一侧抽取。若当前没有切换点，自适应名额在整个 `[0,1]` 内均匀抽取。

[sampler.py 第 28 行](sampler.py#L28)

```python
result = []
for _ in range(k):
    if self.draws % 2 == 0:
        t = self._cover()  # Original eight-stratum coverage.
    elif self.regions:
        left, center, right = self.regions[self.rng.integers(len(self.regions))]
        side = left if self.rng.integers(2) == 0 else right
        t = center + (side - center) * self.rng.uniform(.1, .9)
    else:
        # No development switch localizes this adaptive draw; its support
        # is the entire interval. Keep the stratified slot counter separate.
        t = self.rng.uniform(0., 1.)
    self.draws += 1
    result.append(float(t))
return result
```

分层区间顺序沿用 PMOCO-PO 的 `_cover`。固定的 8 道开发题由初始化时的随机种子 `7283` 生成。首次训练前和每轮结束后，用 `0、0.25、0.5、0.75、1` 五个距离权重探测开发题，每题最多提供 `5 × 50` 个候选目标向量。

[preference_sampling.py 第 39 行](../PMOCO-PO/MOCVRP/POMO/preference_sampling.py#L39)

```python
def _cover(self):
    # Visit all eight strata, spreading consecutive draws over the interval.
    bins = (0, 4, 2, 6, 1, 5, 3, 7)
    cell = bins[self.cover_index % len(bins)]
    self.cover_index += 1
    return float(np.clip((cell + self.rng.random()) / len(bins), 1e-6, 1 - 1e-6))
```

[train.py 第 74 行](train.py#L74)

```python
if self.variant == 'po':
    # A separate set of eight graphs locates preference switches; training/official test data stay disjoint.
    self.dev_env = CVRPEnv(**official.env_params)
    devices = [self.device.index] if self.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(7283)
        if devices:
            torch.cuda.manual_seed(7283)
        self.dev_env.load_problems(8)
if args.resume:
    self.restore(args.resume)
elif self.variant == 'po':
    self.refresh_sampler()
```

[train.py 第 114 行](train.py#L114)

```python
@torch.no_grad()
def refresh_sampler(self):
    self.model.eval()
    candidates = []
    for t in (0., .25, .5, .75, 1.):
        pref = torch.tensor([t, 1 - t], dtype=torch.float32, device=self.device)
        costs, _ = rollout(self.model, self.dev_env, pref)
        candidates.append(costs)
    self.sampler.update(torch.cat(candidates, dim=1).cpu().numpy())
    if not self.sampler.regions:
        self.logger.info('No observed switch; the adaptive slot uses the full preference interval.')
```

每题的候选先求加权和下凸包。若相邻候选的代价相等时切换最优路线，距离权重就是下面的 `switches`。`update` 据此生成切换点两侧的采样区间，单侧宽度上限为 `0.05`，并缩在相邻切换点之间。开发题的候选只用于确定偏好采样位置。

[preference_sampling.py 第 22 行](../PMOCO-PO/MOCVRP/POMO/preference_sampling.py#L22)

```python
switches = []
for (da, ma), (db, mb) in zip(hull, hull[1:]):
    switches.append((ma - mb) / ((db - da) + (ma - mb)))
return switches[::-1]  # Increasing t = lambda_D.
```

[preference_sampling.py 第 69 行](../PMOCO-PO/MOCVRP/POMO/preference_sampling.py#L69)

```python
def update(self, candidate_costs):
    """Refresh from positive [graph, candidate, (D,M)] costs of training/development graphs."""
    regions = []
    for points in np.asarray(candidate_costs, dtype=np.float64):
        cuts = [0.] + _weighted_sum_switches(points) + [1.]
        for a, center, b in zip(cuts, cuts[1:], cuts[2:]):
            # Sample on either side, without crossing another switch on this graph.
            left = center - min(0.05, (center - a) / 2)
            right = center + min(0.05, (b - center) / 2)
            if min(center - left, right - center) > 1e-6:
                regions.append((float(left), float(center), float(right)))
    self.regions = regions
```

### 改动三 · 用严格胜负对替换 POMO advantage loss

**原代码**

每个候选的回报减去同题回报均值，乘上该候选的轨迹 log 概率，再求平均。

[MOCVRPTrainer.py 第 193 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L193)

```python
log_prob = prob_list.log().sum(dim=2)
## shape = (batch, group)

tch_advantage = tch_reward - tch_reward.mean(dim=1, keepdim=True)

tch_loss = -tch_advantage * log_prob # Minus Sign
# shape = (batch, group)
loss_mean = tch_loss.mean()
```

**现代码**

`rollout` 将每步选中动作的 log 概率相加，并从环境的负回报恢复正的 `(D,M)` 成本。两个候选以同一偏好下的加权成本比较，`wins[b,i,j]` 只在候选 `i` 严格优于 `j` 时成立。平局贡献零。`mean()` 的分母包含每题完整的 `50 × 50` 个位置。

[train.py 第 24 行](train.py#L24)

```python
def rollout(model, env, pref):
    state, _, _ = env.reset()
    model.pre_forward(state, pref)
    state, _, done = env.pre_step()
    probs = []
    while not done:
        selected, prob = model(state)
        state, reward, done = env.step(selected)
        if model.training:
            probs.append(prob)
    log_prob = torch.stack(probs, dim=-1).log().sum(dim=-1) if probs else None
    return -reward, log_prob


def preference_loss(cost, log_prob):
    # The previous PMOCO-PO objective: every strict pair, with the full P x P denominator.
    wins = cost[:, :, None] < cost[:, None, :]
    delta = log_prob[:, :, None] - log_prob[:, None, :]
    return -(wins * F.logsigmoid(0.03 * delta)).mean()
```

进入损失的比例系数固定为 `0.03`。`boundary` 走 `else` 分支保留 POMO loss。两个实验都用加权成本最小的候选记录训练 D、M。

[train.py 第 99 行](train.py#L99)

```python
t, = self.sampler.sample(1)
pref = torch.tensor([t, 1 - t], dtype=torch.float32, device=self.device)
costs, log_prob = rollout(self.model, self.env, pref)
weighted = (costs * pref).sum(dim=-1)
if self.variant == 'po':
    loss = preference_loss(weighted, log_prob)
else:
    reward = -weighted
    loss = -((reward - reward.mean(dim=1, keepdim=True)) * log_prob).mean()
self.optimizer.zero_grad()
loss.backward()
self.optimizer.step()
best = costs[torch.arange(batch_size), weighted.argmin(dim=1)].mean(dim=0)
return best[0].item(), best[1].item(), loss.item()
```

## 实验四 · 用发布权重复现论文（`published`）

### 改动一 · 一次核验并测两份发布权重

**原代码**

固定模型和统一模型各有一个 N=50 测试入口。其权重路径分别指向 `train_cvrp_n50` 和 `train_cvrp_mix`。

[test_mocvrp_n50.py 第 57 行](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py#L57)

```python
'model_load': {
    'path': './result/train_cvrp_n50',
    'info': "MOCVRP50 Retrain WS Test WS Right Makespan",
    'epoch': 200,
},
```

[test_mocvrp_n50.py 第 57 行](../WE-CA/WE-CA/MOCVRP/POMO-U/test_mocvrp_n50.py#L57)

```python
'model_load': {
    'path': './result/train_cvrp_mix',
    'info': "MOCVRP50 Retrain WS Test WS Right Makespan",
    'epoch': 200,
},
```

**现代码**

`published` 同时遍历 `fixed` 和 `unified`。读取各自发布的第 200 轮权重，先和 `paper_tables.json` 中的 SHA-256 对比，再调用共同评测入口。一轮复现包含两份权重各自的 1× 和 8× 结果，训练更新次数为 0。

[reproduce.py 第 13 行](reproduce.py#L13)

```python
MODELS = {
    'fixed': ('POMO', 'train_mocvrp_n50', 'train_cvrp_n50', 'official'),
    'unified': ('POMO-U', 'train_mocvrp', 'train_cvrp_mix', 'unified'),
}
```

[reproduce.py 第 98 行](reproduce.py#L98)

```python
for name in models:
    folder, _, result_dir, variant = MODELS[name]
    if args.phase == 'published':
        path = CVRP / folder / 'result' / result_dir / 'checkpoint_mocvrp-200.pt'
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != tables['protocol'][f'{name}_checkpoint_sha256']:
            raise ValueError(f'Published checkpoint hash mismatch: {path}')
    else:
        path = ensure_training(name, out / name / 'training', args.device)
    result = evaluate(path, variant=variant, device=args.device, batch_size=args.batch_size,
                      augmentations=(1, 8))
    write_json(out / f'{name}.json', result)
```

发布权重的校验值与论文表 1、2 的目标数值由 [paper_tables.json](paper_tables.json#L10) 维护。评测按模型分别读取 `POMO` 或 `POMO-U` 的测试文件，两份 N=50 测试文件逐字节相同。

[evaluate.py 第 31 行](evaluate.py#L31)

```python
data_dir = POMO.with_name('POMO-U') if variant == 'unified' else POMO
dataset = data_dir / 'data/testdata_cvrp_size50.pt'
data = torch.load(dataset, map_location='cpu', weights_only=True)
xy = data['node_data'].to(device)
demand = data['demand_data'].squeeze(-1).to(device)
size = official.env_params['problem_size']
count = official.tester_params['test_episodes']
if xy.shape != (count, size + 1, 2) or demand.shape != (count, size):
    raise ValueError(f'Unexpected shapes in the author dataset: {xy.shape}, {demand.shape}')
```

### 改动二 · 统一输出 1×、8× HV 和目标端点

**原代码**

通过配置中的 `aug_factor` 为单次运行选择增强倍数。对每个测试偏好串行调用 `tester.run`，将每题实际选中的 `D、M` 放入 `sols`。随后对每题的前沿计算 HV，再平均。

[test_mocvrp_n50.py 第 62 行](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py#L62)

```python
    'test_episodes': 200,
    'test_batch_size': 200,
    'augmentation_enable': True,
    'aug_factor': 1, #8,
    'aug_batch_size': 200
}
```

[test_mocvrp_n50.py 第 135 行](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py#L135)

```python
for bi in range(0, b_cnt):
    b_start = bi * mini_batch_size
    b_end = b_start + mini_batch_size
    for i in range(n_sols):
        pref = torch.zeros(2).cuda()
        pref[0] = 1 - i / (n_sols - 1)
        pref[1] = i / (n_sols - 1)
        pref = pref / torch.sum(pref)

        test_timer_start = time.time()
        aug_score = tester.run(shared_depot_xy, shared_node_xy, shared_node_demand, pref, episode=b_start)
        test_timer_end = time.time()
        total_test_time += test_timer_end - test_timer_start
        print('Ins{:d} Test Time(s): {:.4f}'.format(i, test_timer_end - test_timer_start))

        sols[b_start:b_end, i, 0] = np.array(aug_score[0].flatten())
        sols[b_start:b_end, i, 1] = np.array(aug_score[1].flatten())
```

[test_mocvrp_n50.py 第 180 行](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py#L180)

```python
nd_sort = Pareto_sols(p_size=env_params['problem_size'], pop_size=sols.shape[0], obj_num=sols.shape[2])
sols_t = torch.Tensor(sols)
nd_sort.update_PE(objs=sols_t)
p_sols, p_sols_num, _ = nd_sort.show_PE()
hvs = cal_ps_hv(pf=p_sols, pf_num=p_sols_num, ref=ref)


print('Run Time(s): {:.4f}'.format(total_time))
print('HV Ratio: {:.4f}'.format(hvs.mean()))
```

**现代码**

同一次调用循环切换 `aug_factor`，继续使用官方 `CVRPTester.run`。101 个测试方向包含 `(1,0)` 和 `(0,1)`。每题每个偏好分别在 1× 的 50 个候选或 8× 的 400 个候选中按加权和选解。除了平均 HV，报告还读出两个精确端点下的平均 D 和平均 M。

[evaluate.py 第 59 行](evaluate.py#L59)

```python
directions = []
for i in range(101):
    pref = torch.tensor((1 - i / 100, i / 100), device=device, dtype=torch.float32)
    directions.append(pref / pref.sum())
ref = np.array([45., 4.])
report = dict(variant=variant, checkpoint=str(checkpoint), epoch=saved['epoch'], dataset=str(dataset),
              instances=count, preferences=len(directions), reference=ref.tolist(), results={})
for aug in augmentations:
    config['aug_factor'] = aug
    front = torch.empty(count, len(directions), 2, device='cpu')
    started = perf_counter()
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        for i, pref in enumerate(directions):
            d, m = tester.run(xy[:, :1], xy[:, 1:], demand, pref, episode=start)
            front[start:stop, i, :] = torch.cat((d, m), dim=1)
    seconds = perf_counter() - started
    archive = Pareto_sols(p_size=size, pop_size=count, obj_num=2)
    archive.update_PE(objs=front.to(device))
    pf, n, _ = archive.show_PE()
    hv = cal_ps_hv(pf, n, ref)
    report['results'][f'{aug}x'] = dict(mean_hv=float(hv.mean()), seconds=seconds,
                                         mean_D=front[:, 0, 0].double().mean().item(),
                                         mean_M=front[:, -1, 1].double().mean().item())
```

HV 继续调用作者的 `cal_ps_hv`。参考点取 `(45,4)`，默认理想点取 `(0,0)`，每题面积除以 `45 × 4 = 180` 后再平均。实验一至三与实验五共用这一评测入口。

[cal_ps_hv.py 第 12 行](../WE-CA/WE-CA/utils/cal_ps_hv.py#L12)

```python
hvs = numpy.zeros([batch_size, 1])
ref_region = 1
for i in range(ref.shape[0]):
    # ref_region = ref_region * ref[i]
    ref_region = ref_region * (ref[i] - ideal[i])
for k in range(batch_size):
    num = pf_num[k]
    # cur_pf_sort = pf[k].sum(-1).argsort(-1)
    # cur_pf = pf[k][cur_pf_sort[:num+1]]
    hv = hvwfg.wfg(pf[k][:num].cpu().numpy().astype(float), ref.astype(float))
    # hv = hv / (ref[0] * ref[1])
    hv = hv / ref_region
    # hvs.append(hv)
    hvs[k] = hv
```

### 改动三 · 增加论文表 7 的偏好并行计时

**原代码**

单次推理把同一个偏好 token 复制给批内所有实例，由外层循环逐个测试偏好。

[MOCVRPModel.py 第 111 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPModel.py#L111)

```python
embedded_pref = self.embedding_pref(pref)[None, None, :].repeat(depot_xy.shape[0], 1, 1)

out = torch.cat((embedded_depot, embedded_node, embedded_pref), dim=1)

for layer in self.layers:
    out = layer(out)

return out
```

**现代码**

把一组偏好与 200 道题拼入同一批次。每行都有自己的偏好 token，训练好的 encoder 层和 decoder 继续复用。每行按自己的权重从 POMO 候选中选解。

[parallel_timing.py 第 14 行](parallel_timing.py#L14)

```python
def solve_group(model, env, problems, prefs):
    """Return (instance, preference, objective) for one preference group, without augmentation."""
    batch = len(problems[0])
    weights = prefs.repeat_interleave(batch, dim=0)
    depot, nodes, demand = (x.repeat((len(prefs),) + (1,) * (x.ndim - 1)) for x in problems)
    env.load_problems(len(weights), problems=(depot, nodes, demand))
    env.reset()

    # The official encoder repeats one weight over the whole batch. Here each
    # packed row gets its own weight token; the trained layers and decoder are shared.
    enc = model.encoder
    tokens = torch.cat((enc.embedding_depot(depot),
                        enc.embedding_node(torch.cat((nodes, demand[..., None]), dim=2)),
                        enc.embedding_pref(weights)[:, None, :]), dim=1)
    for layer in enc.layers:
        tokens = layer(tokens)
    model.encoded_nodes = tokens
    model.decoder.set_kv(tokens)
    state, _, done = env.pre_step()
    while not done:
        selected, _ = model(state)
        state, reward, done = env.step(selected)
    best = (reward * weights[:, None, :]).sum(dim=2).argmax(dim=1)
    costs = -reward[torch.arange(len(weights), device=weights.device), best]
    return costs.reshape(len(prefs), batch, 2).transpose(0, 1)
```

本地默认每组并行 4 个偏好，表 7 的并行路径用 1× 增强。GPU 计时在起止处同步，HV 在计时结束后计算。这段并行计时是本地复现逻辑。

[parallel_timing.py 第 57 行](parallel_timing.py#L57)

```python
weights = torch.tensor([[1 - i/100, i/100] for i in range(101)], dtype=torch.float32)
weights /= weights.sum(dim=1, keepdim=True)
if device.type == 'cuda':
    torch.cuda.synchronize(device)
start = time.perf_counter()
front = torch.cat([solve_group(model, env, problems, p) for p in weights.split(preference_batch)], dim=1)
if device.type == 'cuda':
    torch.cuda.synchronize(device)
elapsed = time.perf_counter() - start
```

### 改动四 · 将观测值和论文表格对齐输出

**原代码**

单次测试将时长、HV 和参考点写入文本。

[test_mocvrp_n50.py 第 209 行](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py#L209)

```python
f.write(f"Model Epoch: {tester_params['model_load']['epoch']}\n")
f.write(f"Hyper Hidden Dim: {model_params['hyper_hidden_dim']}\n")
f.write(f"Batch Size: {batch_size}\n")
f.write(f"Aug Factor: {tester_params['aug_factor']}\n")
f.write('Test Time(s): {:.4f}\n'.format(total_test_time))
f.write('Run Time(s): {:.4f}\n'.format(total_time))
f.write('HV Ratio: {:.4f}\n'.format(hvs.mean()))
f.write('NDS: {:.4f}\n'.format(p_sols_num.float().mean()))
f.write(f"Ref Point:[{ref[0]},{ref[1]}] \n")
f.write(f"Info: {tester_params['model_load']['info']}\n")
```

**现代码**

按模型和增强倍数对应论文表格条目，保存实测 HV、论文 HV、差值、四位小数是否一致以及计时。固定规模模型的 1× 和 8× 结果分别用于表 1、2 对照，固定规模 1× 另输出表 7 的并行计时。Gap 以当前报告中固定规模 8× 的实测 HV 为基准。

[reproduce.py 第 111 行](reproduce.py#L111)

```python
for case in tables['cases']:
    if case['id'].split('-')[0] != name:
        continue
    score = result['results'][f"{case['augmentation']}x"]
    hv = score['mean_hv']
    row = dict(case=case['id'], tables=case['tables'], paper_hv=case['hv'], observed_hv=hv,
               hv_difference=hv - case['hv'], matches_paper_4dp=round(hv, 4) == case['hv'],
               paper_gap_pct=case['gap'], paper_seconds=case['seconds'], observed_seconds=score['seconds'])
    if args.phase == 'scratch':
        row['published_checkpoint_hv'] = published[case['id']]
        row['scratch_minus_published_hv'] = hv - published[case['id']]
    report['rows'].append(row)
    print(f"{case['id']}: HV {hv:.6f} (paper {case['hv']:.4f}), "
          f"time {score['seconds']:.2f}s", flush=True)
```

[reproduce.py 第 125 行](reproduce.py#L125)

```python
    if name == 'fixed':
        parallel = measure_parallel(path, device=args.device, preference_batch=args.preference_batch)
        report['table7'] = dict(paper=tables['parallel_timing'], parallel_local=parallel,
                                serial_seconds=result['results']['1x']['seconds'],
                                serial_hv=result['results']['1x']['mean_hv'],
                                parallel_minus_serial_hv=parallel['normalized_hv'] - result['results']['1x']['mean_hv'])
add_gap_metrics(report)
write_json(out / 'report.json', report)
print(out / 'report.json')
```

[reproduce.py 第 25 行](reproduce.py#L25)

```python
def add_gap_metrics(report):
    # The paper reports gaps relative to fixed WE-CA-Aug and prints HV to 4 decimals.
    ref = next(r['observed_hv'] for r in report['rows'] if r['case'] == 'fixed-8x')
    for r in report['rows']:
        hv = r['observed_hv']
        r['observed_gap_pct'] = 100 * (ref - hv) / ref
        rounded_ref = round(ref, 4)
        r['gap_at_table_precision_pct'] = round(100 * (rounded_ref - round(hv, 4)) / rounded_ref, 2)
```

## 实验五 · 按官方设置从头训练（`scratch`）

### 改动一 · 从复现入口调用作者训练器

**原代码**

固定规模脚本构造作者的 `Trainer` 并调用 `run`。作者的训练配置默认将 `model_load.enable` 设为 `False`。

[train_mocvrp_n50.py 第 79 行](../WE-CA/WE-CA/MOCVRP/POMO/train_mocvrp_n50.py#L79)

```python
'model_load': {
    'enable': False,  # enable loading pre-trained model
    'path': './result/train_cvrp_n50',  # directory path of pre-trained model and log files saved.
    'epoch': 1,  # epoch version of pre-trained model to laod.
}
```

[train_mocvrp_n50.py 第 95 行](../WE-CA/WE-CA/MOCVRP/POMO/train_mocvrp_n50.py#L95)

```python
def main():
    if DEBUG_MODE:
        _set_debug_mode()

    create_logger(**logger_params)
    _print_config()

    trainer = Trainer(env_params=env_params,
                      model_params=model_params,
                      optimizer_params=optimizer_params,
                      trainer_params=trainer_params)


    copy_all_src(trainer.result_folder)

    trainer.run()
```

**现代码**

缺少本次输出目录中的第 200 轮 checkpoint 时，使用独立子进程导入对应的官方训练入口，设置设备和输出目录，再调用原 `Trainer.run`。已有第 200 轮文件时直接复用它。默认跑固定规模 50，指定 `--include-unified-training` 时另外调用作者的统一模型训练入口。

[reproduce.py 第 35 行](reproduce.py#L35)

```python
def train_official(name, output, device):
    # This process imports only the matching upstream tree; POMO and POMO-U use identical module names.
    import torch

    folder, entrypoint, _, _ = MODELS[name]
    sys.path.insert(0, str(CVRP / folder))
    config = importlib.import_module(entrypoint)
    config.trainer_params.update(use_cuda=device.startswith('cuda'),
                                 cuda_device_num=torch.device(device).index or 0)
    config.logger_params['log_file']['filepath'] = str(output)
    config.create_logger(**config.logger_params)
    params = dict(model_params=config.model_params, optimizer_params=config.optimizer_params,
                  trainer_params=config.trainer_params)
    if name == 'fixed':
        params['env_params'] = config.env_params
    # The authors' scratch configuration has model_load.enable=False.
    config.Trainer(**params).run()


def ensure_training(name, output, device):
    path = output / 'checkpoint_mocvrp-200.pt'
    if not path.is_file():
        worker = multiprocessing.get_context('spawn').Process(target=train_official, args=(name, output, device))
        worker.start()
        worker.join()
        if worker.exitcode or not path.is_file():
            raise RuntimeError(f'{name} training did not produce the epoch-200 checkpoint in {output}')
    return path
```

统一模型训练时，每个 batch 在 `20…100` 之间抽一个规模，POMO 起点数随该规模变化。之后仍在 Bi-CVRP50 上评测。

[MOCVRPTrainer.py 第 146 行](../WE-CA/WE-CA/MOCVRP/POMO-U/MOCVRPTrainer.py#L146)

```python
self.model.train()
size = torch.randint(20, 101, (1,))
self.env.problem_size = size.item()
self.env.pomo_size = size.item()
self.env.load_problems(batch_size)

alpha = 1
pref = np.random.dirichlet((alpha, alpha), None)
pref = torch.tensor(pref).float()
```

### 改动二 · 用新训练权重重跑实验四的评测

**原代码**

固定规模测试的默认路径指向作者发布目录中的第 200 轮文件。

[test_mocvrp_n50.py 第 57 行](../WE-CA/WE-CA/MOCVRP/POMO/test_mocvrp_n50.py#L57)

```python
'model_load': {
    'path': './result/train_cvrp_n50',
    'info': "MOCVRP50 Retrain WS Test WS Right Makespan",
    'epoch': 200,
},
```

**现代码**

`scratch` 先读同一输出根目录下的实验四报告。被评测的权重改为 `scratch/<模型>/training/checkpoint_mocvrp-200.pt`，仍走相同的 `evaluate` 入口和两种增强。报告分别给出「重训 HV − 论文 HV」和「重训 HV − 本机复测发布权重 HV」。

[reproduce.py 第 80 行](reproduce.py#L80)

```python
root = args.output.resolve()
tables = json.loads((HERE / 'paper_tables.json').read_text())
published = {}
if args.phase == 'scratch':
    if not (root / 'published/report.json').is_file():
        parser.error(f'Complete published first with the same --output {root}')
    previous = json.loads((root / 'published/report.json').read_text())
    published = {row['case']: row['observed_hv'] for row in previous['rows']}
models = ['fixed', 'unified'] if args.phase == 'published' or args.include_unified_training else ['fixed']
```

[reproduce.py 第 105 行](reproduce.py#L105)

```python
else:
    path = ensure_training(name, out / name / 'training', args.device)
result = evaluate(path, variant=variant, device=args.device, batch_size=args.batch_size,
                  augmentations=(1, 8))
write_json(out / f'{name}.json', result)
report['models'][name] = str(path)
```

[reproduce.py 第 116 行](reproduce.py#L116)

```python
row = dict(case=case['id'], tables=case['tables'], paper_hv=case['hv'], observed_hv=hv,
           hv_difference=hv - case['hv'], matches_paper_4dp=round(hv, 4) == case['hv'],
           paper_gap_pct=case['gap'], paper_seconds=case['seconds'], observed_seconds=score['seconds'])
if args.phase == 'scratch':
    row['published_checkpoint_hv'] = published[case['id']]
    row['scratch_minus_published_hv'] = hv - published[case['id']]
report['rows'].append(row)
```

## 实验一至三共用的运行改动

### 改动一 · 复用训练配置，并增加选择变体和种子的入口

**原代码**

固定 Bi-CVRP50 使用 50 个 POMO 起点，每轮在线生成 10 万道题，每批最多 64 道题，默认训练 200 轮。Adam 学习率为 `1e-4`、权重衰减为 `1e-6`。学习率计划里 milestone 为 `180`，系数为 `0.1`。

[train_mocvrp_n50.py 第 27 行](../WE-CA/WE-CA/MOCVRP/POMO/train_mocvrp_n50.py#L27)

```python
env_params = {
    'problem_size': 50,
    'pomo_size': 50,
}
```

[train_mocvrp_n50.py 第 45 行](../WE-CA/WE-CA/MOCVRP/POMO/train_mocvrp_n50.py#L45)

```python
optimizer_params = {
    'optimizer': {
        'lr': 1e-4,
        'weight_decay': 1e-6
    },
    'scheduler': {
        'milestones': [180,],
        'gamma': 0.1
    }
}

trainer_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'dec_method': 'WS',

    'evaluate': True,
    "evaluate_interval": 5,
    'epochs': 200,
    'train_episodes': 100 * 1000,
    'train_batch_size': 64,
```

**现代码**

命令行添加变体、设备、种子、输出目录和断点，轮数、每轮题数和 batch size 的默认值直接读取官方配置。

[train.py 第 185 行](train.py#L185)

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=('boundary', 'task', 'po'))
    parser.add_argument('--output', type=Path, help='Run directory (default: runs/<variant> next to this script)')
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda:0'))
    parser.add_argument('--seed', type=int)
    parser.add_argument('--epochs', type=int, default=official.trainer_params['epochs'])
    parser.add_argument('--episodes', type=int, default=official.trainer_params['train_episodes'])
    parser.add_argument('--batch-size', type=int, default=official.trainer_params['train_batch_size'])
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.episodes, args.batch_size) < 1:
        parser.error('Epochs, episodes and batch size must be positive')
    if args.device.type == 'cuda' and args.device.index is None:
        args.device = torch.device('cuda:0')
    args.output = (args.output or Path(__file__).resolve().parent / 'runs' / args.variant).resolve()
    create_logger(log_file={'filepath': str(args.output), 'filename': 'run_log'})
    logging.info('WE-CA Bi-CVRP50 variant=%s epochs=%s episodes=%s B=%s K=1 POMO=50 seed=%s device=%s',
                 args.variant, args.epochs, args.episodes, args.batch_size, args.seed, args.device)
    Trainer(args).run()
```

模型和环境沿用官方规模。实验一、三用独立的 CPU 发题随机流，可用相同种子配对训练题。实验二直接走官方环境的发题路径，同一整数种子不能保证它与实验一、三逐题相同。每轮的 batch 循环继承官方 `_train_one_epoch`。

[train.py 第 60 行](train.py#L60)

```python
if args.seed is not None:
    torch.manual_seed(args.seed)
self.model = make_model(self.variant, **official.model_params)
self.env = CVRPEnv(**official.env_params)
if self.variant == 'task':
    if args.seed is not None:
        np.random.seed(args.seed % (2**32))
else:
    self.graph_rng = torch.Generator(device='cpu')
    self.graph_rng.manual_seed((torch.initial_seed() + 1) % (2**64))
    self.sampler = PreferenceSampler(self.variant, seed=args.seed)
self.optimizer = torch.optim.Adam(self.model.parameters(), **official.optimizer_params['optimizer'])
self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, **official.optimizer_params['scheduler'])
```

### 改动二 · 增加随机状态保存和断点恢复

**原代码**

官方 checkpoint 保存轮数、模型、优化器、学习率调度器和训练记录。

[MOCVRPTrainer.py 第 90 行](../WE-CA/WE-CA/MOCVRP/POMO/MOCVRPTrainer.py#L90)

```python
if epoch == self.start_epoch or epoch == 190 or all_done or (epoch % model_save_interval) == 0:
    self.logger.info("Saving trained_model")
    checkpoint_dict = {
        'epoch': epoch,
        'model_state_dict': self.model.state_dict(),
        'optimizer_state_dict': self.optimizer.state_dict(),
        'scheduler_state_dict': self.scheduler.state_dict(),
        'result_log': self.result_log.get_raw_data()
    }
    torch.save(checkpoint_dict, '{}/checkpoint_mocvrp-{}.pt'.format(self.result_folder, epoch))
```

**现代码**

前三个变体使用同一保存入口。另存变体名和 CPU/GPU 随机状态，并按变体保存 NumPy 随机状态或偏好采样器和发题随机流的状态。保存时先写 `.pt.tmp`，再替换最终路径。

[train.py 第 126 行](train.py#L126)

```python
def save(self, epoch):
    path = self.output / f'checkpoint_mocvrp-{epoch}.pt'
    keys, values = self.result_log.get_raw_data()
    state = dict(epoch=epoch, variant=self.variant, model_params=official.model_params,
                 model_state_dict=self.model.state_dict(), optimizer_state_dict=self.optimizer.state_dict(),
                 scheduler_state_dict=self.scheduler.state_dict(), result_log=(list(keys), values),
                 cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == 'cuda' else None)
    if self.variant == 'task':
        # Store NumPy's MT19937 keys as plain integers for weights_only loading.
        algorithm, keys, *position = np.random.get_state()
        state['numpy_rng'] = (algorithm, keys.tolist(), *position)
        state['task_endpoint_width'] = self.model.encoder.task_endpoint_width
    else:
        state.update(preference_sampler=self.sampler.state_dict(), graph_rng=self.graph_rng.get_state())
    torch.save(state, path.with_suffix('.pt.tmp'))
    path.with_suffix('.pt.tmp').replace(path)
```

恢复时从 checkpoint 的下一轮开始，加载调度器及对应的随机状态。缺少 NumPy 状态的旧 `task` 断点会在日志中标出此前的边界采样，续训批次按官方 Dirichlet 采样。每次运行在首轮、末轮和官方配置的保存间隔写 checkpoint。实验三在保存前先刷新下一轮的采样区域。

[train.py 第 155 行](train.py#L155)

```python
    self.optimizer.load_state_dict(state['optimizer_state_dict'])
    self.scheduler.load_state_dict(state['scheduler_state_dict'])
    keys, values = state['result_log']
    self.result_log.set_raw_data((set(keys), values))
    if self.variant != 'task':
        self.sampler.load_state_dict(state['preference_sampler'])
        self.graph_rng.set_state(state['graph_rng'])
    elif 'numpy_rng' in state:
        np.random.set_state(state['numpy_rng'])
    else:
        self.logger.warning('Epochs through %d in this task checkpoint used boundary sampling. '
                            'Resuming with official Dirichlet sampling.', state['epoch'])
    torch.set_rng_state(state['cpu_rng'])
    if self.device.type == 'cuda' and state['cuda_rng'] is not None:
        torch.cuda.set_rng_state(state['cuda_rng'], self.device)
    self.start_epoch = state['epoch'] + 1

def run(self):
    epochs = self.trainer_params['epochs']
    for epoch in range(self.start_epoch, epochs + 1):
        self.scheduler.step()  # Same epoch order as the WE-CA trainer.
        scores = self._train_one_epoch(epoch)
        for name, value in zip(('train_score_obj1', 'train_score_obj2', 'train_loss'), scores):
            self.result_log.append(name, epoch, value)
        if self.variant == 'po':
            self.refresh_sampler()
        if epoch in (self.start_epoch, epochs) or epoch % self.trainer_params['logging']['model_save_interval'] == 0:
            self.save(epoch)
```
