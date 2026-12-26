# Wave 4 代码审计｜失败轨迹何时进入 Ora，能证明什么

[返回综合诊断](ORA_PERSISTENT_EXPERIENCE_EVIDENCE_SYNTHESIS.md) · [运行快照与排队状态](ORA_EVIDENCE_RUN_SNAPSHOT.md) · [技术规格原文](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/WAVE4_TECH_SPEC.md#L1-L54)

## Material Passport

| 字段 | 记录 |
|---|---|
| Origin Skill / Mode | experiment-agent / validate |
| Origin Date / Version Label | 2026-12-26 / validation_v1 |
| Verification Status | ANALYZED |
| 核查范围 | [801b0773c1977ac0b162fdb2b4f3c03195647156](https://github.com/YuxuanGao0822/Ora/tree/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem) 的采集、三代训练路径、原生服务、站点、两种评测器与历史规格 |
| 统计解释 / 复现 | CAUTION。静态审阅与已有记录交叉核对。未执行代码或重跑，复现判定 CANNOT_VERIFY |
| 证据界线 | 函数和计分逻辑可由固定提交复核。服务器文件与时间点以[运行快照](ORA_EVIDENCE_RUN_SNAPSHOT.md)为准。本卷不把脚本入口、注释、排队计划或已有验收当成完整训练和闭环结果 |

## 1　直接影响研究判断的五项发现

| 判断 | 可以保留的结论 | 暂时不能成立的解释 |
|---|---|---|
| 动作与后果的时间对齐 | 同一决策索引下能找到送入策略的图像、状态及生成的 FSQ 命令。相邻帧确实可计算差分 | 当前差分显示该条命令**完成后**造成了什么。下一观测取自该动作块**开始**时，见[第 3 节](#timing) |
| 历史监督 | 训练用同一初始场景的一败一胜离线配对，拟合胜局中的文本和动作 | 机器人先经历失败，再根据失败自主产生那条训练胜局。两条轨迹由不同策略种子独立采集 |
| 表示对照 | 各臂有相同目标筛选规则与 LoRA 主干。可比较整套方案 | 单独辨识压缩的效果。视角、差分、文字、总参数、前缀长度和晚窗梯度路径均有差异 |
| 可微性与利用 | 当前版本有 6 组验收，运行快照查到通过记录。特定短样例的损失有可达编码器的梯度 | GDN 因果贡献为全注意力的 926 倍，或 Raw 的较高初始 NLL 由 GDN 覆写导致 |
| 重试 | Arena A 实现一次失败后的同权重复位和配对干预。若记录完整，能分离重复尝试与注入历史的差别 | 已有训练后恢复收益、能用失败内容修正动作、能跨多场景持续进步。缺少相应层级的实测证据 |

**优先保留两个独立问题。** 第一，读入上一局记录后，固定策略能否在同一场景多救回一些失败。第二，救回来自对失败动作后果的理解，还是一次改变轨迹的扰动。即使动作差分的时间含义有问题，第一个问题仍可用合格的配对闭环记录回答。第二个问题需要更严格的时序和内容对照。

## 2　先分开三个训练版本，再看样本分母

| 路径 | 实际选择的监督与记忆 | 不能混用的证据 |
|---|---|---|
| [train.py 51–106](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L51-L106)、[712–756](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L712-L756) | Pilot 只在全注意力层加 LoRA，使用无历史、较早胜局视频随机候选或视觉近邻。前缀处理后[清零递归状态](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L263-L292)。按有胜局的环境种子排序，末尾一段做验证 | 旧版按 seed 数值定义先后，验证可读更小编号的验证胜局。它不同于训练库冻结的验证。旧[闭环评测器](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_closed_loop.py#L70-L118)有 7 个干预名称，[检索全部可用胜局视频](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_closed_loop.py#L162-L187)，没有首败再复位流程 |
| [latent_mem.py 60–75](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/latent_mem.py#L60-L75)、[679–696](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/latent_mem.py#L679-L696)、[721–750](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/latent_mem.py#L721-L750)、[773–790](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/latent_mem.py#L773-L790) | 旧 Native Latent 与 All-Attention 无记忆臂按胜局种子分组。相关臂有同场失败时以 0.5 概率选择，否则取更早的胜局。验证读较早胜局。旧潜向量[预填后 turn 设为 1](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/latent_mem.py#L326-L330) | 旧 47 胜局训练与旧 7 项验收适用于这个版本。旧训练遇到的异常、队列与新的 25 对训练分别追踪 |
| [wave4_1_1.py 52–97](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L52-L97)、[914–941](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L914-L941) | 固定环境划分。只取同场另一个策略种子存在失败的胜局。无记忆、原始、潜向量、随机错配潜向量共用筛选器，另列可选低预算原始臂 | 只有这组接上 [Arena A 的模型表](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L48-L64)。模型表还支持冻结基座。注册名称不能证明相应 checkpoint 已落盘 |

### 采集、标签与筛选

[collect.py 38–57](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L38-L57)、[407–423](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L407-L423) 的 Pilot 只采 `sweep_away_paper_scraps_from_table`。60 个环境种子各配两个策略种子 0、1，设计量 120 局。采集时都写成 train，4.1.1 训练时才按环境编号分组。具体分布取自[技术规格 19–23 行](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/WAVE4_TECH_SPEC.md#L19-L23)，并非由此处执行排序或重算得出。

| 样本 | 数量与角色 | 解释限制 |
|---|---|---|
| 60 场景 | 15 双胜、27 一胜一败、18 双败，即 57 胜、63 败 | 规格汇报 60 对初图哈希、初态、提示词和 ABC 版本一致。训练函数没有逐项重新核对这些条件 |
| 1000–1049 | 50 个训练场景，47 胜、53 败。其中 25 个混合场景各贡献一条目标胜局。1000–1019 与早期支持集有重叠 | 监督集中于同一冻结策略换种子有可能成功的场景。双败没有正目标，双胜没有负条件。此筛选不估计全部失败上的可救比例 |
| 1050–1059 | 10 个验证场景，仅 2 个混合场景有同场失败可配对 | 验证的全部胜局数与同场配对数不同。运行快照核到 120 条的最小保存轮数为 174，均通过最少两轮的过滤 |
| 2200–2212、2214–2220 | Dev 20 个种子，与本轮训练分开 | [V2.1 原记录](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/ICL_V2_1_PILOT_RESULTS.md#L7-L16)已在同任务同种子上看到结果，[配对差](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/ICL_V2_1_PILOT_RESULTS.md#L65-L67)为 +25 个百分点、双侧 p=0.1797。可称训练外开发集，不宜称项目首次盲测 |
| 2400–2419 | 规格预留 Final Test 20 个种子 | [Arena 入口](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L409-L414)把任何不等于 `dev` 的字符串映射到 Test，包括拼错的输入。保留状态要看操作记录，无法从常量推出 |

终局标签来自[已完成动作的回调与最终判断](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L108-L170)。[completion](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/icl/lifelong_runner.py#L72-L80) 通常取末个已完成块的 ABC 成功且未耗尽上下文。零块直接结束有当前环境指标的特例。采集还可在连续成功并静止时提前收尾。`sustained_success_chunk` 另行记录，最终标签没有统一附加连续 30 块成功的要求。4.1.1 的 `abc_oracle_terminal` 是标签来源标识，没有使用 Wave 3 学得的验证器。

[轨迹保存](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L264-L285) 对胜局通常截到首次成功后 15 块，可能漏掉首次成功后再次失败再恢复的部分。失败通常只保存前 160 块，即便任务最终因更晚的动作失败。模型得到的是**带终局标签的轨迹片段**，未保证看到了失败瞬间。两条采集记录按成败重新定向，不要求失败的策略种子更早，也没有让生成胜局的基座实际读过该失败。训练这组离线条件模仿可以检验以后是否学会利用这类输入，无法从样本生产过程推出学习已经发生。

### 数据泄漏与可追溯性

- [4.1.1 训练取样](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L1031-L1066)按 task、环境种子和不同策略种子找失败。虽然失败字典容纳多个 split，训练的同场查询受目标种子限制，随机池也[显式限制训练种子](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L977-L987)。沿该路径，未发现把验证胜局或目标胜局未来动作当作自身记忆送入训练。对全局标签做离线筛选与推理时偷看未来结果是两个问题。
- [建库与断点续采](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L426-L479) 扫描所有已复位的元数据，按 seed 排序。索引没有保留整套哈希和软件版本，断点跳过不校验采集提交。[缓存](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L288-L298) 命中即加载，没有把原轨迹、模型、归一化表和提取器版本加入键。训练只打印样本数，没有强制 25 对、逐项比对四臂的样本身份或要求历史文件同版。这些是可追溯性缺口，不能据此断言已经污染。
- [预计算目标](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L295-L351)使用目标轨迹实际观测，拼接生成序列去掉末位后的前缀。[前向切片](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L363-L394)从观测最后一位开始预测下一个目标。已知正确的历史文字和先前动作是 teacher forcing 的定义，离线 NLL 不能代表策略分叉后自己能产生正确的后续观测或推理。

<a id="timing"></a>

## 3　相邻决策记录与动作后果之间有一个时序差

[技术规格 29–36 行](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/WAVE4_TECH_SPEC.md#L29-L36)把 `obs[c+1] − obs[c]` 解释成动作块 `a[c]` 的精确后果。站点采用流水控制。要先区分“模型决定第 c 块时使用的帧”与“第 c 块实际开始时采到的帧”。

```text
复位截图 o1 → 用 o1 生成 a1 → 提交 a1
                              ├─ started(1) → 复制快照 → o2 → 生成 a2
                              └─ done(1)    → 记录 ABC 指标
                                 started(2) → 复制快照 → o3 → 生成 a3
                                 done(2)    → 记录 ABC 指标
```

1. [站点选择](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/icl/lifelong_runner.py#L237-L250)明确指定 `DaAbcStation` 与 lockstep。Amax 运行快照核到站点源文件与本基线的 Git blob 同为 `11bb032a3dc671fa9669f549bffc6811c41f9b7a`。运行检出 [d7dce9e](https://github.com/YuxuanGao0822/Ora/commit/d7dce9ea1ff20a5f39cc650eee751d105288ad20) 与本基线的站点及 wave4_mem 目录经 Git 差异核查一致。
2. [站点 492–501 行](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/ora/playground/stations/abc_da.py#L492-L501) 在 `row == 0` 复制 `job.started`，到 `row == count` 才计算 `job.done`。对首块或晚到块，[544–548 行](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/ora/playground/stations/abc_da.py#L543-L549)甚至直接复制静止姿态。相机线程的 [capture_started](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/ora/playground/stations/abc_da.py#L646-L674) 渲染已复制的开始快照。等待渲染完成不改变快照的物理时间。
3. [采集站](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L116-L142) 与 [Arena](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L111-L131) 都在提交本块后把开始快照作为下一次请求的帧。[采集端](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L215-L255) 将请求按 1 起始编号保存，记录的是生成该块时的观测。[提取器](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L182-L233)检查索引 c、动作和 c+1 同时存在，然后用二者差分。它消除了找最近动作的回退，仍未检查物理执行边界。
4. 因而在连续流水下，`obs[c+1]` 对应 `a[c]` 的开始，`obs[c]` 通常对应 `a[c−1]` 的开始。相减主要跨过上一块，首块差分甚至可能近零。这影响 Latent 的视觉和本体差分、Raw 的位移摘要，以及把每幅图与 FSQ 命令解释成前后因果对的说法。终局成功判定来自另一条完成回调，不能据此否定 ABC 标签或全部闭环比较。

**可以保留的最强描述**是“历史含决策时可见的观测、有序 FSQ 命令、相邻观测差分和整局结局”。若要提升到动作后果层级，先用相同作业标识对照提交、起点、完成与图像复制时刻，检查首块、连续块和末块。对于没有完成帧的旧包，应标注可对齐范围。直接把全部索引平移一格不能补出缺失末帧，也无法自动处理停顿和首次混合动作。
## 4　四臂究竟控制了什么

[实验配置](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L68-L97)规定同一任务、同样本筛选规则、4 个 epoch、每 4 个生成轮次一个反传窗口、每 4 条轨迹一次梯度累积、随机种子 42。一个观测可能连续触发多个文字轮次才出现动作，4 轮不一定是 4 个动作块。[LoRA 装载器](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L192-L237)检查 8 层全注意力和 24 层 GDN，再按投影名加秩 16、alpha 32 的 LoRA。`all_lm` 实际只覆盖两类注意力的指定线性投影，没有改 MLP。共同的 18,112,512 个 LoRA 参数之外，两个潜向量臂还有整个可训练的编码器。

| 配置 | 送给策略的历史 | 关键差异 |
|---|---|---|
| `w411_memless_fail` | 无前缀。训练目标仍是混合场景中的胜局 | 提供“只做同一批成功模仿”的对照，缺少长前缀本身造成的影响 |
| `w411_raw_fail` | 顶视视频、指令、结果、开头和结尾文字、双臂位移长度及夹爪开闭、16 组 FSQ | 含视频抽样与缩放、文字截断和本体摘要。没有两个腕视角、逐维本体差分、独立视觉差分与中段推理 |
| `w411_latent_fail` | 顶视四区和两个腕视角、顶视均值差、5 个有序动作槽、20 维本体及差分、4 个元数据值、任务、三段文字 | 先做确定性特征提取和均值聚合，再学习如何映射为 32 个连续向量。视觉并未保留全分辨率，文字没有保留全部词序 |
| `w411_rand_latent_fail` | 同编码器结构，训练输入换作其他训练场景的一条失败 | 控制编码器容量和前缀长度。它是独立训练的模型，和给同一模型换一条失败历史是两种干预 |
| 可选 `w411_raw_matched_fail` | 视频预算降至 72，省略位移、开头和结尾文字，每隔 4 个采样位置保留一组 FSQ | 仅 4 组、20 个动作码。同时改变图像、动作和文字，无法单独估计上下文长度效应 |

[多相机编码](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L115-L158) 在网格不匹配时可以重复均值向量。[16 个位置](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L195-L214)来自等距取整，合法转移不足 16 条时可重复。[文字与本体处理](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L227-L285) 给 Latent 的开、中、结尾每段最多 96 个词元后求均值，缺中段用零向量，仅一段时首尾复用。Raw 首尾各最多 60 个词元并截到 220 字符。所有同场训练记忆都来自失败，不能单独识别“知道成败标签”带来的增益。

[潜向量编码器](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L323-L392)将 16 个步骤、任务和 3 段文字合成 20 个 384 维输入，32 个查询经过两层交叉注意力、自注意力和前馈，输出投到 4,096 维并缩放。[潜向量预填](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L397-L432)加边界文字，[原始前缀构造和预填](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L435-L518)经视频处理和追加 FSQ，两者均走完整语言模型并把 turn 设回 0。Raw 的 M-RoPE 后继位置由三轴最大值确定，Latent 按顺序位置确定。两个 arm 从相同推理轮次开始，不保证其输入表示、可用上下文或计算量相同。

[视频输入逻辑](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/icl/video_content.py#L21-L51)按 6 FPS 为采样帧构造时间戳，不能用它恢复原始轨迹经过的秒数。512 和 72 限制视频部分。技术规格对 Raw-Full 的约 590 个词元是估值，[旧路线图](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/STRATEGIC_ROADMAP_WAVE4_NEXT.md#L19-L21)引用样例为 966，Latent 为 49。总长度应按每条实际前缀统计。相同任务预算下，较长前缀仍可能更早触发[可用上下文限制](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/ora_sim/hf_session.py#L162-L176)。

### 随机负例与梯度预算有三处容易漏看的差异

1. **负例的来源。** [随机训练池](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L977-L987)包含所有合格训练失败轨迹。[训练时错配](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L1031-L1049)排除当前 seed，按轨迹抽签。按采集分布，双败场景可贡献两张票，混合场景仅一张。固定正对来自混合场景。对照不仅改变是否匹配，也改变了场景难度与策略失败类型分布。洗牌和负例抽样共用一个随机数生成器，错配臂从第二轮起不能保证与其他臂同序。种子相同不足以保证样本次序相同。
2. **前缀反传频率。** [缓存复制与截断](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L110-L171)、[重新挂接](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L523-L550)和[实际窗口判断](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L602-L658)显示，首窗从 GDN 和 KV 回传，窗尾 detach 后保留状态的前向数值。后续把新前缀 KV 与已截断的其余 KV 拼接。Latent 每个晚窗都重建前缀计算图，Raw 只在窗口编号被 4 整除时重建。以 16 轮、4 个窗口为例，Latent 在第 0、1、2、3 窗都能向前缀回传，Raw 只有第 0 窗。其他窗口仍能读取旧值和更新当前轮 LoRA。规格对所有晚窗的一般化描述超出了实现。
3. **优化步数。** [优化器与计划](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L943-L960)采用 AdamW，LoRA 学习率 1.5 × 10⁻⁵，编码器 10⁻⁴，权重衰减 0.01。[每轮末尾](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L1068-L1098)清空未满 4 条的累积梯度并按实际条数放大，裁剪范数 1。若恰为 25 条，计划分母 25 × 4 ÷ 4 = 25，代码走完应更新 4 × 7 = 28 次。后面的学习率在调度下限。四臂同样受此影响，日志中的分母 25 不能用作完成判据。最终次数要核 `opt_steps`。

另一个细节涉及 dropout。验收显式[传入 0](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L681-L692)，训练调用默认 LoRA dropout 0.05，但[模型装载即为 eval 模式](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L209-L237)，训练循环只把额外的编码器切换到 train，编码器[注意力 dropout 为 0](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L303-L320)。仅因配置值不同就认定训练中会随机丢弃前缀并不成立。eval 模式允许求梯度。

## 5　动作 NLL 和验证效用的确切含义

### 先确认被打分的词元

[训练损失](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L397-L461)把行动和路由合在一起。动作回合第 1 个词元用允许的**路由集合**归一化，其余 4 个按对应槽的合法词表归一化。动作强制结束后缀不计分。非动作回合若没有强制开头且第一个目标在路由集合，该路由的交叉熵也进入 `act_nll`。后续文本单独计分。

单条轨迹的分子为动作轮路由损失、其余四槽损失和被计分的非动作路由损失之和。分母为动作轮数的 5 倍加上被计分的非动作路由轮数，最小为 1。它能随“何时思考或结束”改善，并不要求后四个动作槽更准确。[实际训练反传](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L640-L668)按整条轨迹的行动与文字计数分别归一，行动权重 1，文本权重 0.25，再计梯度累积缩放。输出的 `total_nll` 是两类词元混合平均，和优化目标不是同一个量。

[在线抽样器](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/ora_sim/hf_session.py#L110-L160)会做贪心路由、温度与 top-k 选择，并在重复保护命中时排除特定动作码重选。[服务循环](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/serving/sglang/serve.py#L645-L688)还更新重复保护位置。离线交叉熵没有复刻受保护的重采样概率。它回答“给定真实前缀，模型给目标分了多少概率”，不能直接读作实际解码器产生该串动作的概率或控制成功率。

### 验证指标用的是哪个子集

[构造验证包](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L977-L994)与[汇总函数](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L996-L1024)对每条胜局先计算平均 NLL，然后对轨迹做等权平均。按[采集核对](ORA_EVIDENCE_RUN_SNAPSHOT.md)，Val 中 1050、1051、1053、1055 双胜，1058、1059 混合，1052、1054、1056、1057 双败。120 条记录的 `saved_turns` 最小为 174，过滤阈值是 2。验证共 10 条胜局、6 个胜局场景。同场条件仅 1058 和 1059 两条。**2 是由已核元数据与筛选代码推得的有效配对数**，汇总 JSON 没有单列这个数。该验证循环不会在提取失败时捕获异常继续，Arena 的在线分支则有跳过逻辑。

| 字段 | 目标子集与历史来源 |
|---|---|
| `empty_act` | 全部合格验证胜局，无记忆。双胜场景出现两次 |
| `static_win_act` | 同批目标中有可检索项的轨迹。以当前初图的视觉键检索训练库中的胜局，属于更换历史类型的探针 |
| `rand_fail_act` | 全部可配目标，按验证 seed 用 `17 × seed + 3` 固定抽取训练失败。双胜两条共享同一负例 |
| `same_scene_fail_act` | 仅同一验证场景、另一策略种子有合格失败的目标。使用验证时额外给出的历史，是离线配对条件，不能称纯训练库检索 |
| `u_fail_vs_empty` | 同场子集内逐条 Empty 减同场失败的 NLL 后取均值，与实现的同子集均值之差等价 |
| `u_fail_vs_rand_fail` | 同一子集内随机训练失败减同场失败的 NLL，正值表示同场预测损失更低 |

在[快照所列的 4.1.1 Latent 初始化记录](ORA_EVIDENCE_RUN_SNAPSHOT.md)中，全量 Empty 0.9735、随机失败 0.9778，同场子集 1.0011，两个配对差为 −0.0048、−0.0001。按显示精度反算，同场子集的 Empty 约 0.9963，随机失败约 1.0010。直接用 0.9735 减 1.0011 会错误地把难度差混进历史效应。截至 2026-12-26 21:45:26（UTC+8），该臂在 21:44:59 的日志为首轮 8/25 条、更新 2/25。这里只解读初始化记录，没有训练后效应估计。两个场景也无法支持稳定排序或记忆忽略的诊断。
## 6　验收过了哪几关

旧 [train.py 的验证逻辑](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L557-L563)注释宣称最大 logit 差小于 0.01，[实际通过条件](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/train.py#L647-L692)是平均差小于 0.05 等条件，前缀键的梯度来自首轮文本损失。旧 [latent_mem.py](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/latent_mem.py#L622-L664) 的确汇总 7 项。[d26ce40 保留的旧规格](https://github.com/YuxuanGao0822/Ora/blob/d26ce40ca83cf73a59d8024767521cb7c077b6e1/research/lifelong_memory/WAVE4_TECH_SPEC.md#L112-L122) 记有 7/7。旧验收通过与后续具体训练路径出现运行错误可以同时成立。

当前 [4.1.1 验收函数](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L671-L719)上方写 8 项，实际[只合取 G1–G6](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L889-L899)。[运行快照](ORA_EVIDENCE_RUN_SNAPSHOT.md)核到 6/6。取样为前两个至少有 16 轮的胜局和第一个至少 16 轮的败局，目标取第二个胜局前 16 轮。未强制这组验收样例同场，也没有按整个训练清单巡检。

| 项目 | 实际检查 | 依然未覆盖 |
|---|---|---|
| [G1 结构](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L697-L716) | LoRA 参数数、q01 长度、特征格式名、Raw-Full 计划 16 帧 | 码本 4,096 和槽数 5 在报告内直接赋值。未逐条检查动作属于合法槽、转移是否唯一、快照时序、原始与压缩信息相等 |
| [G2 确定性](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L721-L740) | 同一输入算两次编码，两个新会话分别无梯度预填，比较 Z、K、V 最大差是否为 0，查 turn | 没有在带梯度真实晚窗调用重新挂接后，与初始前缀逐项对读。也没有在此处覆盖 Raw |
| [G3 早晚梯度](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L742-L804) | 早段取第 2 轮动作损失，检查 Z、递归状态与键的梯度均值。晚段先无梯度推进 12 轮，截断、挂回 Latent 前缀，再取 12–15 号轮中的动作损失 | 早段读取 `recurrent_states[0]` 和 `keys`，不含卷积态与 values，平均时跳过无梯度项。晚段要求所有编码器参数对象的 grad 存在且平均范数正，未逐张量断言非零有限。没走完整多窗口训练、优化器、保存与再装载 |
| [G4 生命周期](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L806-L835) | 同一实例先带记忆，再连续两次空记忆，检查 fresh、released 与两次空输出相同 | 两次空输出都在带记忆之后，没有独立冷启动基线。没有测长回合、所有工作进程或异常中断后的恢复 |
| [G5 局部重放](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L837-L881) | Latent、Raw-Full、Raw-Matched 分别比较第 2 轮前 5 个位置的增量前向和整轮重放。最大 KL 小于 0.01 且 top-1 全同 | 第一位为路由支持集。只检查给定前缀的一轮，没有验证持续解码、重复保护、预算耗尽或不同策略权重下的端到端动作一致 |
| [G6 无梯度数值](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L883-L887) | 取目标前 8 轮，Latent 与 Raw-Full 的 `act_nll` 均为有限值 | 没有同样例 Empty 对照，没有比较门槛，未覆盖训练后泛化、任一闭环恢复或性能优越性 |

[原路线图 19–21 行](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/STRATEGIC_ROADMAP_WAVE4_NEXT.md#L19-L21)有两条值得降级的因果解释。第一，7.2927 对 0.00787 是不同形状、不同数值尺度的中间状态梯度范数。改变状态的单位并对下游读出反向缩放，可以保持同一函数而改变梯度范数。即使比值约 926，也没有测量阻断某条路径会损失多少成功率。第二，0.8435 对 1.2695 的差值 0.426 来自 G6 短前缀样例，混合了表示、长度、位置编码、内容和初始化。没有在同一原始前缀上只改变 GDN 状态，不能归因为 GDN 覆写。

## 7　Arena A 的处理、估计量与有效性

### 已经写入实现的控制

- [候选加载](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L295-L317)按名称取 `final` 目录，LoRA 与编码器切到 eval。每组的首轮都是该模型自己的 Empty。首轮失败才进入[依次复位的三个分支](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L144-L168)，先 Empty、再同场 FailMem、再 RandFail。基座和 Memless 只有 Empty 重试。四臂名称描述训练条件，三种重试描述同一检查点的推理干预。
- [场景检查](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L78-L108)复位到相同任务与种子，比较三张初图的 JPEG 散列和初始状态数值差为零。状态只做数值比较，未逐位哈希。代码没有断言隐藏物理状态、提示词与整条随机流完全一致。[策略打开](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/policy.py#L63-L92)检查 KV、GDN、前一动作和温度等初值，[关闭](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/policy.py#L168-L191)检查缓存引用释放。这是有效的隔离控制。
- [同次决策](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/policy.py#L111-L165)会在同一图像与测得状态上继续推理，直至生成动作或结束。因此各臂虽初始帧相同，注入记忆后可以改变首段文本、推理轮数和第一动作。若首动作变化，无法仅由此确定是动作分布直接改变，还是先改变了推理。默认[温度和 top-k 设为 0、1](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L190-L199)，关闭自适应动作温度，但[重复保护](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/icl/cot_injector.py#L68-L71)仍工作。固定贪心能抑制采样扰动，不能保证所有数值运算和环境完全确定。
- [首败留存](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L221-L290)使用实际首轮图像、测量状态与解码记录。复位后取出轨迹，按模型类型[编码成一次原始或潜向量前缀](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L200-L219)。同一轮组内未更新策略参数。该设计只测试一次重置后的外部经验使用，不测跨场景长期检索、连续写入或持续参数学习。

### 先审有效暴露，再解释恢复

| 风险 | 具体路径与可能影响 | 解释所需的最小证据 |
|---|---|---|
| 同场记忆未注入 | [200–219 行](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L200-L219)捕获实时提取的 ValueError，留下 `mem_info.skipped` 后仍继续。零有效相邻转移可以触发。汇总仍把它计在 FailMem 名下 | 报所有首败中的有效注入数、跳过原因和前缀长度。保留全部分配样本作主分析，把成功注入者单列为诊断，避免事后删难例 |
| 负例还改变来源和覆盖 | RandFail 从训练库失败中按 `97 × seed + 13` 选一条。真实失败来自当下模型，轨迹[不套采集时的 160 块上限](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L269-L279)。错配库来自早期 B0 的截断失败。实时编码与缓存开销也不一致 | 同一模型同一次评测中记录所选历史身份、生成策略、原始与保留块数、首末取样位置、注入耗时。当前结果只写入部分字段。需要辨识场景匹配时，最有信息量的对照是同策略、同截取规则的错配首败 |
| 复用旧记录或混合口径 | [文件路径](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L74-L75)只含模型名、split 和 seed。[续跑](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L409-L436)会跳过旧的 reset 真记录。结果中的 sha 是传入字段，未核实权重哈希与解码一致 | 对账期望的 20 个不同种子、实际任务、提交、权重和编码器哈希、解码、reset、首败完整三联及空记忆重试一致性。仅有 summary 或文件名不能确认 |
| 固定分支顺序 | 每次均先空后真后错配。首败发生在相同策略下，分支仍可能受顺序、进程或重置残余影响 | 比较首轮与第二次 Empty 的初态、首动作、终局及终止原因。若完全相同，其恢复率按设计接近 0，真历史超过 Empty 仍可能仅是扰动逃逸 |
| 动作与代价指标不完整 | [结果字段](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L281-L291)记录臂端累计路径与闭合次数。[运动函数](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/icl/lifelong_runner.py#L63-L69)只从采样状态数开合阈值越界，不知道是否接触或重抓成功。[汇总](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L462-L484)仅比较重试与首轮的首动作码 | 分开报告首动作变化、后续实际恢复、总尝试成本。不能把夹爪闭合次数称作成功重抓，也不能由 lockstep 下的整体 wall time 推出稳定 30 Hz |

### 在统一分母上读结果

对固定模型，只有场景和重试记录都完整时，才按下面两个分母比较。首败为零时，条件恢复率未定义。

- 条件恢复率等于特定重试方式救回的局数除以首败数。
- 两次机会的总成功率等于首轮胜局数加上该方式救回的局数，除以场景总数。

同一模型的总成功率差等于首败比例乘以条件恢复率差。每个方案最多用两次尝试，不能把对照实验中的三种重试成功取并集当成一个策略。不同训练臂可以先比较统一场景集上的首轮成绩与两次尝试总成功率。各臂首败集合往往不同，直接比较条件恢复率混合了首轮已解决哪些困难场景的差异。

[audit_arena](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L453-L493)按实际找到的文件数做分母，不核对恰好 20 个预定场景。部分行缺重试时分子只累加存在项，分母仍是全部首败。配对差的判断检查 Empty 与 FailMem，却没有同时保证 RandFail 完整。它对同一模型生成真历史相对 Empty、RandFail 的两个条件差与双侧 [sign-flip p 值](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/icl_v2/audit_v2.py#L38-L52)。没有输出配对置信区间、多重比较调整或跨模型等价检验。

对二值成对结果，设 d 为结局不一致的场景数。若所有不一致均向同一方向，双侧最小 p 值为 `2 / 2^d`（d ≥ 1）。即使全部单向，5 个不一致也只能到 0.0625，6 个才到 0.03125。这是检验分辨率，由枚举公式推出，并非本次运行结果。解释时应列出净多救回几局、救回与退化两种方向、样本数与不确定性。这个开发集上缺少显著性不足以证实策略忽略了记忆。

## 8　统计与因果解释核对

覆盖 11/11 类风险。以下为代码与现有观测能定位的风险，未把缺少逐场景结果的项目误判为已经出现统计异常。

| 检查项 | 级别 | 此处怎样处理 |
|---|---|---|
| 分组合并后的方向反转 | CAUTION | Dev 先看固定模型内的配对差。换模型后首败集合改变，未见逐场景结果前无法判断是否反转 |
| 生态谬误 | CAUTION | 汇总 NLL 的改善不能外推为每个动作位置或每个场景都改善 |
| 选择偏差 | CAUTION | 25 个一胜一败场景受条件筛选，不能替代全体失败，尤其双败 |
| 碰撞变量偏差 | CAUTION | 首败同时受模型与难度影响。跨模型按首败筛选会让两臂在难度上失配 |
| 忽略基率 | CAUTION | 同时报首轮成功、失败分母与全部种子的两次尝试总成功 |
| 均值回归 | CAUTION | 首败对比自身重试天然存在再试机会，必须保留配对 Empty 和错配历史 |
| 幸存者偏差 | CAUTION | 对账不完整、提取失败和提前停止。不能只报成功写入历史的子集 |
| 多重寻找 | CAUTION | 至少两种重试比较并可跨多个模型，默认输出为单项 p 值 |
| 分析路径选择 | CAUTION | Dev 重复用于开发，epoch、预算与模型选择需和保留集验证分开 |
| 相关误作因果 | RED_FLAG | 用梯度范数比解释通路贡献、从两种前缀 NLL 差定位 GDN 覆写，现有对照不能识别这些因果量 |
| 因果方向反转 | CAUTION | 终局成败用于离线构造正负对，胜局可能先采到。只有真实顺序重试才能回答上次失败是否影响下次尝试 |

**现阶段的证据上限。** 可以确认有从历史轨迹经原生双通路预填到动作与文本损失的实现，也可以确认部分短序列技术检查已有运行记录。下一项会改变研究判断的证据，是同一检查点、同一组真实首败上，核实注入与复位后的真历史、空历史及可比错配历史三者的成对终局结果。它能分别检验再试、一般扰动和场景相关信息三种解释。即使这一关为正，精确动作后果、Raw 与 Latent 的独立表示优势、多回合长期收益仍需各自的证据。
