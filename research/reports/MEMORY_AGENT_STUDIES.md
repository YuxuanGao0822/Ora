# Agent Memory 专题卷｜经验如何改变下一次决策

[返回总报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [RIME](#rime) · [MemCon](#memcon) · [MemP](#memp) · [SkillRise](#skillrise) · [相关工作](#context) · [阅读记录](#audit)

**判断的关键是把“过往经验”和“学习信号”分别沿时间轴追踪。** 一个系统可以跨任务保存记忆，却只把本次成功归功于本次检索。另一个系统可以在训练时使用未来任务的回报，部署时仅维护一页可改写的文字。二者都能改善任务流得分，其信用分配（credit assignment）的含义不同。

| 对象 | 随部署任务更新的量 | 哪个结果影响更新 | 能支持的主要判断 |
|---|---|---|---|
| RIME | 文本笔记 | **训练**时以未来窗口的相对改善奖励写入，以即时成功和笔记增量奖励行动 | 在给定任务流和模型下，带记忆运行相对同权重逐题重置的收益 |
| MemCon | 后端记忆、计划、访问动作的价值表与计数 | 主控制器用**当次**结束时的回报向本次访问倒序分配 | 相同存储后端上，访问决策和启发式辅助能否改善顺序任务表现 |
| MemP | 程序库、命中和成功计数 | 离线使用已有轨迹，在线由当前执行结果触发增删改 | 轨迹、脚本、检索键及更新规则各自的适用条件 |
| SkillRise | 单份技能文档 | 训练时按角色分开计分，**只给文档修订**分配后续任务的折扣回报 | 相关任务之间的迁移，以及这种能力能否推广至同题重试 |

下文 **文献** 指作者陈述，**源码** 指具名提交的静态控制流，**判断** 指本次分析。所有得分均为作者报告。没有运行第三方程序、复测延迟或复现排行榜。图中的箭头表示信息流，虚线表示训练信号。公式使用统一符号重写，未公开的超参数保留为空缺。

<a id="rime"></a>

## A1　RIME — 让写入接受后续任务的反馈

### 1　来源与版本

**Technical Report · Official Implementation Not Verified。** 技术文章以仓库快照为准，无 arXiv 初版与终版之分。公开页面与训练任务流均可查。训练框架和主表对应权重须另行区分。

Qixin Xu、Yuxiao Qu、Ian Wu、Aviral Kumar，Carnegie Mellon University，2026 年 11 月。[How to Train Memory Writing for Continual Learning](https://cmu-aire.github.io/RIME/) 由作者标为技术文章，文末给出 `misc` 引用。未核到同名正式出版物、arXiv 版本或作者发布的训练器。[CMU-AIRe/RIME](https://github.com/CMU-AIRe/RIME/tree/66874094b8a4b2ad944e64989c78aab0a263eb95) 的版本锚点是 `66874094b8a4b2ad944e64989c78aab0a263eb95`。[README L1–43](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/README.md#L1-L43) 描述静态网站和文章位置。另有公开的[训练任务流](https://huggingface.co/datasets/Racktic/memory-writing-train-tasks)与[评测基准](https://github.com/pgasawa/continual-learning-bench/tree/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26/src/tasks/codebase_adaptation)。三种资源承担不同功能，现有材料不足以重跑训练。

### 2　问题和假设

令任务流为 x₁,…,x_T，目标为最大化期望累计任务回报 E[Σₜ rₜ]。同一流的任务有可利用的共性，例如相同的项目测试规约或隐藏的物质转换规则。每一题换任务，上一题获得的知识需要经由记忆传递。**写入的价值取决于未来能否使用它，能否写出有用知识又取决于此前做过什么。** 学会解当下题目的 actor 有可能越来越少探索，这会使 writer 缺乏可提炼的经验。这个论点针对训练期间的相互依赖，无法单从摘要压缩率得出。[原文 Problem Statement、图 3–5](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L13-L67)

### 3　架构和接口

```mermaid
flowchart LR
    X["当前任务 xₜ"] --> A["共享 LLM θ · ACT"]
    M["文本 Mₜ₋₁"] --> A
    A --> E["工具或符号环境"]
    E --> A
    E --> T["交互轨迹 τₜ"]
    T --> W["共享 LLM θ · WRITE"]
    M --> W
    W --> N["替换后的 Mₜ"]
    N --> F["下一任务的 ACT"]
    N -.-> J["训练时的文本差异评审"]
    M -.-> J
    J -.-> R["ACT 优势"]
    E -.-> R
    F -.-> D["前后回报窗口差 → WRITE 优势"]
```

两个条件分布为 `τₜ ∼ πθ(· | xₜ, Mₜ₋₁, ACT)` 和 `Mₜ ∼ πθ(· | Mₜ₋₁, τₜ, WRITE)`。角色由提示区分。Codebase Adaptation 使用开启 thinking 的 Qwen3.5-4B，Symbolic Alchemy 的表 2 列出 Qwen3-4B。角色共享模型参数，推理分两次或多次模型调用。这里的 ACT 是整段工具交互，不能等同于同一解码序列中的电机控制 token。[原文模型角色](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L25-L37) · [评测说明](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L135-L149) · [表 2](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L207-L225)

### 4　表示

单份笔记可以表示为变长词元向量 `Mₜ ∈ V^{Lₜ}`，V 为词表，Lₜ 由输出决定。共享模型训练的是**生成、读取这份文本的策略**。持久对象为最新文本。轨迹中的尝试、观察、错误、工具结果可以被转述，原文未规定持久化逐步动作、原始状态转移或可回放证据。笔记有前后次序，未见独立时间或空间坐标张量。G 条等长任务流的任务回报和探索分数逻辑形状均为 `[G,T]`，有效 WRITE 差分位置至多 T−1。这是从接口推导的索引形状，不代表已知训练器的 padding 或 packed sequence 布局。

### 5　生命周期

每流从空笔记开始。给定当前笔记解题，收集轨迹后由 writer 决定保留、添加、改写或删除。新笔记整体替换旧笔记并进入下一题提示，无需向量索引、独立检索器或检索门。writer 生成时看不到未来任务。**未来任务只进入训练时的奖励计算**。不同化学规则之间重开任务流，同一代码任务流中可以穿过仓库切换点。[图 3、4 与写入定义](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L25-L59)

### 6　训练和数学目标

**采样与奖励。** 对同一有序任务流采 G 条独立展开，在同一位置 t 比较。设 `meanᵢ[a,b]` 是展开 i 在相应闭区间内的任务平均回报。省略 i 后，作者给出

```text
eₜ = Judge(Mₜ₋₁, Mₜ) ∈ [0,1]
R_ACT(t)   = rₜ + β eₜ
R_WRITE(t) = gₜ · (mean[t+1,t+K] − mean[t−K+1,t]),   t < T
```

格式门 gₜ 为 0 或 1。Judge 只看两份笔记，从发现、改正、未来线索和非冗余变化评估增量，探索分直接给 actor。它无权读取真实环境或验证一次行动是否造成了某项结果。前窗**含当前题**，后窗从下一题开始。短窗口可能漏掉迟到的好处，长窗口会混入后续多次重写的影响。相同组中各轨迹的前窗不同，减去它会改变排序。[写入奖励及其动机](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L45-L59) · [探索奖励](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L69-L85)

**组内优势。** 用 Zₜ 对同位置的 G 个同类量减组均值、除组标准差。训练批中混合 ACT 轨迹与 WRITE 更新，两个优势分别为

```text
A_ACT(i,t)   = Zₜ(r)ᵢ + β · Zₜ(e)ᵢ
A_WRITE(i,t) = Zₜ(R_WRITE)ᵢ
```

通常 `Z(r) + βZ(e) ≠ Z(r + βe)`。分别标准化使两条通道先消去自身的尺度差异。文章指定 GRPO、DAPO 式非对称裁剪和对初始模型的 KL 惩罚。按这一描述可把**单个有效生成位置**的策略项写成如下等价结构示意，ρ 为新旧策略对同一采样 token 的概率比，A 取该角色的优势。

```text
maximize  min(ρ A, clip(ρ, 1−ε_low, 1+ε_high) A) − λ · KL_penalty
```

此式只表达裁剪和惩罚的方向。作者未在[训练与优化段](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L87-L95)给出可执行 loss。不能据此确定 KL 估计器、分母按序列还是 token、环境输出掩码、终点 WRITE、越界窗口、零方差组或无效笔记的处理。特别是 `gₜ=0` 会让原始分变成 0，在其余样本分数负时标准化后的优势仍可能为正。是否另有丢弃或惩罚逻辑未核到。共享 θ 还意味着 ACT 更新可以间接改变 WRITE 输出。

**数据与预算。** [训练数据卡](https://huggingface.co/datasets/Racktic/memory-writing-train-tasks)和[任务构造说明](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L155-L167)给出以下划分。

| 域 | 训练流 | 测试边界 | 反馈 |
|---|---|---|---|
| Symbolic Alchemy | 950 流，按难度编排。每流 10 个 trial，每个至多 20 步，由 episode index 恢复 | 20 种留出的高难度化学规则 | 测试按各题 oracle 分归一化，比较后五题和前五题均值 |
| Codebase Adaptation | SWE-smith 53 个仓库，382 流，共 4,584 个不同问题。6+6 两个仓库段，每段按难度排序 | tablib 9 题再 tenacity 10 题，两库未用于该阶段训练，另有 26、27 题长流 | 测试隐藏用例通过且越快完成得分越高 |

数据卡中 `instance_ids`、`stage_labels`、`strategies` 定义任务顺序和来源，Alchemy 的 prompt 是占位符。训练流由数据预先排列，轨迹由当前策略交互采样。未核实独立验证集、全参或 LoRA、具体 G/K/β、优化器、学习率、总步数、算力与端到端成本。约第 300 次迭代是共享与分离训练的分叉点，不能用作总步数。

**相关 checkpoint。** [训练任务流发布账号](https://huggingface.co/Racktic)还列有 [swecl-qwen35-ckpt 模型卡](https://huggingface.co/Racktic/swecl-qwen35-ckpt)。该卡明写 Qwen3.5-4B、6+6、miles、GRPO，列出冻结 WRITE 的对照和共同训练的 `write-delta-6p6`，说明视觉与 MTP 张量从基础模型补回。卡中 WRITE 奖励简写为相邻 gain 差，所列迭代至 71 或 79，无法直接对上文章的窗口定义、约第 300 次分叉或主表 checkpoint。另见 [Alchemy 条目](https://huggingface.co/Racktic/alchemy-qwen3-ckpt)，未核到具体文件。两项均未下载，不能据此声称主结果权重及训练代码齐备。

### 7　推理与可核代码

部署时描述的可变对象是 M。额外工作包括每轮重写与下一轮笔记 prefill，未核实推理时参数更新、跨任务复用 KV/GDN 状态、并发实现或延迟。评测可以不计算训练用优势，原文没有给出服务进程代码。

**基准源码。** 核对 [pgasawa/continual-learning-bench](https://github.com/pgasawa/continual-learning-bench/tree/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26) 的 `5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26`。[`CodebaseAdaptationTask.step`](https://github.com/pgasawa/continual-learning-bench/blob/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26/src/tasks/codebase_adaptation/task.py#L385-L437) 管理单题步进，[`evaluate`](https://github.com/pgasawa/continual-learning-bench/blob/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26/src/tasks/codebase_adaptation/task.py#L438-L498) 区分未解与多用步数，[`_build_issue_instance_outcome`](https://github.com/pgasawa/continual-learning-bench/blob/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26/src/tasks/codebase_adaptation/task.py#L599-L615) 将成功题步数 s 裁到 [1,B] 后设 regret=s−1，失败设为 B，最后返回 `round(1−regret/B, 4)`。这是评测分，不能据此补写 RIME 的训练环境、Judge 或 GRPO 源码。文章未将原实验绑定到本次核读的基准 SHA。

### 8　结果与反例

[原文表 1、3、5](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L171-L300)中 Codebase Adaptation 的 19 题按仓库内洗牌运行 5 次，先对每题求均值再求和。Gain 在**各自相同 checkpoint** 下减逐题重置所得累计分，单位为积分。下表仅列 Qwen3.5-4B 在 ACT + WRITE 流程中的结果。

| 训练或对照条件 | 累计回报 | Gain | 能回答的问题 |
|---|---:|---:|---|
| 未训练 | 1.33 | +0.48 | 提示本身有多大收益 |
| CoD，按文章的重训设置 | 3.56 | −0.16 | 提高解题分仍可能从历史受损 |
| SkillRise，同上 | 7.25 | +0.60 | 其他跨任务目标的对照 |
| RIME，6+6 打乱训练次序 | 8.05 | +0.69 | 课程顺序影响学习信号 |
| RIME，分叉后冻结 writer | 8.80 | +0.02 | 已有 writer 是否足以支撑继续训练 |
| RIME，分叉后两套参数各训 | 10.07 | +1.07 | 相同分叉点、数据和步数，参数分离的结果 |
| RIME，6+6 课程并共享参数 | 10.55 | +2.27 | 同权重重置约为 8.28，按表内舍入值反推 |

表 2 的 Symbolic Alchemy 平均归一化表现由提示版 0.301 到共同训练 0.490，后半减前半由 +0.086 到 +0.213。**这个差值没有同题重置对照**。图 8 的格式奖励没有提高代码任务流的 Gain，图 9 中训练 writer 却移除 actor 探索奖励，代码 Gain 变负。表 4 在两个额外长流上的 Gain 分别为 +0.81、+1.64。未从这些表获得配对置信区间或训练种子间波动。

[图 8–10](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L231-L247) 有助解释上述反例。提示写手偏向复述最新经历，可能覆盖仍有效的规则。演员若只追求当前过关，能靠已有权重解决的题目就不必再收集跨题线索。写手无法从未发生的探索中总结经验。反过来，只鼓励笔记变化又会使遗忘后的重复发现获得高分。图 9 对照的是是否训练写手与是否奖励探索，不能视为严格冻结演员后单训写手的因果检验。两个环境都没有机器人操作。

### 9　独立判断

同权重 carry 与 reset 的对比支持**该系统在两库的特定顺序下利用历史**。10.55−1.33 含基础解题能力变化，不能全归给记忆。分离参数与共享参数从已共同训练的 checkpoint 出发，未隔离从零开始的共享效应。组内同一位置比较控制了共同题目难度，却未控制进入该处的历史质量、前窗偶然低分后的均值回归或后续笔记覆盖。训练奖励是可计算代理量，无法识别某句话或某次写入的因果价值。

可迁移的是角色分工、窗口回报和同权重重置评测。语义差异评审缺乏物理结果依据，不能单独验证抓取、滑落或安全性。作者在[结尾](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L302-L306)也将无清晰任务边界、写入与更新参数之间的取舍列为未决问题。

<a id="memcon"></a>

## A2　MemCon — 在线学习调用哪一种记忆操作

### 1　来源与版本

**Preprint · Code Partially Available。** [v1 §3](https://arxiv.org/html/2607.13591v1#S3) 与 [v4 §3](https://arxiv.org/html/2607.13591v4#S3) 的六种操作、终局奖励、UCB 和折扣更新式 3–7 延续。v4 增强了同库访问对照、长期维护及跨任务追溯分析，主控制器仍按回合反馈更新。[仓库依赖与数据说明](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/README.md#L37-L51)要求另取环境及 API。学习过程在在线控制器内，无需另训或下载 MemCon 神经网络权重。未核齐全部实验任务流与原始初始库。结论针对语言 Agent 的记忆操作。

[Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents](https://arxiv.org/abs/2607.13591)，Eric Hanchen Jiang、Zhi Zhang、Yuchen Wu、Levina Li、Dong Liu、Xiao Liang、Rui Sun、Yubei Li、Edward Sun、Haozheng Luo、Zhaolu Kang、Aylin Caliskan、Kai-Wei Chang、Ying Nian Wu，UCLA、University of Washington、Northwestern University。2026-07-15 首发，2026-12-07 [v4 正文](https://arxiv.org/html/2607.13591v4)为此处依据。预印本，未核到正式出版信息。元数据摘要中“最高提升”与 v4 正文摘要中同后端的跨任务均值不可互换。[作者仓库兼项目页](https://github.com/ericjiang18/MemCon/tree/aa15afc9406aab8854b957ebfea08816997de882) 的快照为 `aa15afc9406aab8854b957ebfea08816997de882`。可读控制器和评测路径，有下述差异。

### 2　问题和假设

同一库可选择不读取、小范围读取、换查询、插入计划或维护记忆。控制器目标是在环境反馈稀疏时，为某类任务和记忆状态选择适当操作。论文把它表述为记忆 MDP，实际在线算法采用有上下文的多臂老虎机近似。学习的是给定状态下操作的回报估计。写入内容主要沿用后端，actor 和控制器没有共享的可训练神经参数。[§3.1–3.3](https://arxiv.org/html/2607.13591v4#S3)

### 3　架构

```mermaid
flowchart LR
    X["任务与当前进度"] --> S["离散状态 φ"]
    B["G-Memory 任务图与规则"] --> S
    S --> P["MemoryPolicy · UCB"]
    P --> W["MemConWrapper"]
    W --> B
    B --> C["示例与规则"]
    W --> C
    C --> L["冻结 LLM → 工具动作"]
    L --> E["环境与反馈"]
    E --> B
    E --> H["成功动作模板"]
    H --> W
    E -.-> P
```

图示为模块能力。何时进入 φ、多少次调用策略，取决于调用方。这个差异直接影响能否在任务中途重检索。

### 4　表示

[附录 C，表 9–10](https://arxiv.org/html/2607.13591v4#A3)及[`MemoryState.to_key` 与 `MemoryActionSpace`](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/memory_mdp.py#L79-L126)给出八元键。任务类型、步数阶段、重复动作标志、持物数、访问地点数、记忆量、计划可用性、学习阶段组成离散状态。步数按 8、18 分隔，任务索引大于 15 进入 warm。Q 与访问次数 N 的逻辑形状为 `[已出现的状态键数,9]`，字典按需增长。九个动作是四种参数配置的检索、计划注入、改写查询再检索、整合、遗忘、跳过。存储成本随实际出现的状态增加，不能由固定九个动作推断整个系统为常量空间。

[`MemConMemory`](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/integrations/mas_memcon.py#L28-L52) 初始化 G-Memory。[`MemConWrapper`](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/wrapper.py#L101-L161) 记录非思考的动作和文本观察、访问过的位置，向内层传递动作反馈。持物数在该调用中写死为 0。成功时另存按目标类型索引的泛化计划，保留前 15 个动作，显示时最多取前 8 个。对象编号用词典和正则替换，无法由模板恢复原始物体编号和逐步结果。这里的空间是文本地点，时间是任务与步骤分桶。没有视觉坐标或显式连续状态差分。[计划实现](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/wrapper.py#L187-L283)

### 5　生命周期

初始化读入价值、计数和成功模板。新任务将任务索引加一，清空动作记录、访问位置、卡住计数和本题 MDP 决策序列。访问时选择一个操作，由后端返回成功轨迹、失败轨迹、规则三个列表。结束时以标签更新价值表并委托后端保存。[`MemoryPolicy._save/_load`](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/policy.py#L151-L177) 序列化 Q、计数、总选择数和统计量，每五次更新保存一次。[`wrapper.py` 初始化](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/wrapper.py#L56-L115)从独立 JSON 读取计划，任务索引初值仍是 0。因此重启后可存在旧价值配合 cold 键的情况。是否发生取决于持久化目录和重启方式。

### 6　学习目标与数据

[正文式 5–7](https://arxiv.org/html/2607.13591v4#S3)中，对于状态键 z 和操作 a，未访问者优先，已访问者按上置信界选择。设本题具有 m 次记忆决策，第 j 次从 0 计数。

```text
score_paper(z,a) = Q(z,a) + c √(ln N(z) / N(z,a))
Q(zⱼ,aⱼ) ← (1−α) Q(zⱼ,aⱼ) + α γ^(m−1−j) R
```

更新目标没有后继状态的最大 Q 值。GPT-4.1-mini 在表 9 的 α=0.15、γ=0.9、c=1.4。Sonnet-4 和 DeepSeek-V3.2 分别为 (0.12,0.92,1.2)、(0.18,0.88,1.6)。以 Lobster 和留出的 30 道 ALFWorld 任务网格选参，之后跨框架复用。评测包含 ALFWorld 134、PDDL 100、ScienceWorld 100、TriviaQA 200、WebWalkerQA 200、GAIA 165，按作者附录 A/C 的声明。主流程不预训练控制器，无 SFT、梯度优化器或神经 checkpoint 更新。推理 API 与后端运算仍有成本，未核实完整硬件或训练账单。[§4.1](https://arxiv.org/html/2607.13591v4#S4.SS1) · [附录 A](https://arxiv.org/html/2607.13591v4#A1)

**实现偏差会改变选择结果。**

| 位置 | 文献 | 所查实现及影响 |
|---|---|---|
| [`policy.py` L70–129](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/policy.py#L70-L129) | 式 6 取状态内 N(z)，未访问动作的并列由先验打破 | 对数项取全局 `_total_selections + 1`。未访问者为正无穷，只在严格大于时替换，故同为未访问时按列表先后选。先验仍进入首次 Q 更新。稀有状态上的探索项可比论文更大 |
| [`wrapper.py` L237–263](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/wrapper.py#L237-L263) | 式 5 所印效率项无成功条件 | 失败得 −0.5。仅成功且步数 n>0 时在 1 上加 `0.3 max(0,1−n/30)`，n 是记录的非思考动作数。提前失败在两种定义下信用可不同 |
| [包装器 L220–233](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/mcp_framework/wrapper.py#L220-L233)与[后端 L113–207](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/mas/memory/mas_memory/GMemory.py#L113-L207) | 检索深度 hop 随策略变化 | 包装器传 hop 和 `failed_topk=0`。GMemory 以 `**args` 接收 hop，却调用固定 `self._hop`。动作表中的深度差不能直接当作实际搜索深度差 |

### 7　推理入口和部署边界

[README](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/README.md#L37-L92)给出运行方式，[`run_full_experiment.py`](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/alfworld_runners/run_full_experiment.py#L58-L119)用 MiniLM 文本嵌入、按名称装配后端和可选调参配置。[主分发](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/alfworld_runners/run_full_experiment.py#L444-L491)在交互类调用 `run_interactive`，其三个环境标签最终都调用 `runner.run_alfworld`。[`base.py` L137–203](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/alfworld_runners/base.py#L137-L203) 明确加载 ALFWorld 配置、任务和提示，开局检索一次，最多拼入一条成功轨迹和五条规则。[步进循环及结束逻辑](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/hmf/alfworld_runners/base.py#L200-L271)中记录状态和反馈，未再次调用 `retrieve_memory`。因此这一路径无法展示当次卡住触发的重检索，m=1 时倒序折扣也不起区分作用。仅凭这里的入口无法复核三种交互环境全表。

策略选择扫描九个动作，无额外 LLM 调用。[`InsightsManager`](https://github.com/ericjiang18/MemCon/blob/aa15afc9406aab8854b957ebfea08816997de882/mas/memory/mas_memory/GMemory.py#L476-L554) 整合规则时可调用 LLM，遗忘仅保留得分为正的规则。维护接口缺失或异常被跳过后，包装器仍可检索。端到端延迟取决于这些操作及提示长度，文中 token 降幅不能换算成控制周期。未见此入口修改 Transformer KV 或循环神经状态。

### 8　结果

- [表 1、2](https://arxiv.org/html/2607.13591v4#S4)中 GPT-4.1-mini 配 Lobster 的六项等权均值为 42.6，固定 G-Memory 为 38.7。ALFWorld 从 59.7% 到仅加 UCB 的 64.9%，完整系统 67.9%。不能把 8.2 个百分点全部归于学习策略。LangGraph 上 WebWalkerQA 20.9% 降至 20.2%。
- [附录 D 表 12–13、22](https://arxiv.org/html/2607.13591v4#A4)的同库访问对照中，ALFWorld 不确定性扩展为 64.2%，完整系统 67.9%。400 任务流中禁用维护、完整、显式跨任务追溯三个版本总体成功率分别为 53.8%、56.8%、57.3%。最后两者相差 0.5 个百分点，跨任务延迟信用的额外收益证据有限。
- 主表每格是一次部署。表 22 另列改变顺序和采样的三次汇总，ALFWorld 的 MemCon 67.9±2.1 对 G-Memory 59.7±2.8，作者报告 paired bootstrap p=0.004。GAIA 22.4±1.2 对 21.2±1.4，p=0.087。显著性仅对应所列对照和统计过程，不能外推到其余表格。

### 9　独立判断

将选择策略从存储后端拆出来是明确的贡献。词表正则和双物体分解属于任务专用规则。作者在 §4.1 和附录 C 指出 QA 中部分状态恒定，且没有在多个调参子集上验证稳定性。另有两个解释限制。第一，表 1 的 PDDL 31.7% 和 WebWalkerQA 20.6% 若按附录 A 的 100、200 道各一次二元等权计分，无法对应整数答对数。实际有效分母、部分得分或聚合方式需原始输出核对。第二，采样顺序和已有磁盘状态会同时改变库与 Q。控制器对稀疏状态的偏好、失败后的恢复率、未来任务的维护收益是不同量。上述代码差异限制从快照复核作者的论证，不构成对原始实验实际运行路径的断言。

<a id="memp"></a>

## A3　MemP — 何时保留完整轨迹，何时抽象成程序

### 1　来源与版本

**Peer-reviewed / Published · Code Partially Available。** [v1](https://arxiv.org/html/2508.06433v1) 和 [v4](https://arxiv.org/html/2508.06433v4#S3) 的式 3–7 仍是按轨迹建库、相似度检索、增删与修订。v4 增加 §4.4 对 ReAct、ExpeL、AWM 的比较，未见核心算法更换。[作者说明](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/README.md#L27-L51)注明训练轨迹来自 [ETO](https://github.com/Yifan-Song793/ETO)，另需配置模型 API。无专门的神经写入器训练或独立 MemP 权重需求。未核齐两套实验的全部原始轨迹和数据库快照。

[Memp: Exploring Agent Procedural Memory](https://aclanthology.org/2026.findings-acl.866/)，Runnan Fang、Yuan Liang、Xiaobin Wang、Jialong Wu、Shuofei Qiao、Pengjun Xie、Fei Huang、Huajun Chen、Ningyu Zhang。浙江大学、阿里巴巴集团、南京大学。2025-08-08 [arXiv 首版](https://arxiv.org/abs/2508.06433v1)，2026-04-15 [v4](https://arxiv.org/html/2508.06433v4)，2026 年 7 月正式发表于 **Findings of ACL**，17490–17502 页。以下按[出版版 §3–5、表 1–2、附录 C](https://aclanthology.org/2026.findings-acl.866.pdf)及 v4 所对应内容，核心表项一致。作者[项目仓库 zjunlp/MemP](https://github.com/zjunlp/MemP/tree/3066a1b280a39c7433ae37d9a745861903a5d3c4) 的提交为 `3066a1b280a39c7433ae37d9a745861903a5d3c4`，下文检查 ALFWorld 路径。

### 2　问题和假设

携带过去的成功示例会保留任务执行顺序、动作格式和异常处理，也会带入过于具体的对象名。只抽象成脚本可以复用流程，却可能丢掉执行细节。MemP 在同一任务集内比较建库粒度、如何找相似任务、以及失败后如何更新。最重要的可分辨问题是**完整轨迹之外的脚本究竟多贡献了多少**。

### 3　架构

```mermaid
flowchart LR
    T["训练轨迹或已结束测试任务"] --> F["LLM 生成脚本或筛选事件"]
    F --> B["文档库及向量索引"]
    X["新任务"] --> K["查询或事实键"]
    K --> R["近邻检索"]
    B --> R
    R --> C["轨迹、脚本或二者"]
    C --> A["提示 → LLM → 文本动作"]
    A --> E["环境或任务评分"]
    E --> U["成功留存 / 失败修订 / 按统计淘汰"]
    U --> B
```

上图表示论文实验的选择空间。离线建库评测关闭反馈写入。所读仓库中 `workflow` 字段同论文中“轨迹+脚本”条件的差异见第 7 节。

### 4　表示

设第 i 条的任务、轨迹和奖励为 qᵢ、τᵢ、rᵢ。按[§3.1 式 3–7、§4.2](https://arxiv.org/html/2508.06433v4#S3.SS1)，建库由 `mᵢ=B(τᵢ,rᵢ)` 抽象，查询分数为 `cos(φ(q),φ(qᵢ))`。AveFact 对匹配的事实字段分别编码再平均余弦。在代码里两个任务无共同事实字段则该候选跳过。N 个查询对应逻辑矩阵 `[N,d]`，d 为嵌入宽度，事实模式每条有变长字段集。未见固定视觉 token 数或空间位置编码。

[`Memory.process_trajectory_item`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/memory.py#L97-L141) 构造 LangChain Document，以 query 作为 `page_content`，metadata 放 source、query、workflow、facts、build_policy 和命中/成功数。动作顺序可能以文字保留，结果进入计数或修订触发条件。这个文档结构没有单独保存完整原始轨迹、逐步动作结果或状态转移。[`build/retrieve`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/memory.py#L214-L275) 的 `round` 分两次提取事件和事件编号，再取相应 action 列表。`direct` 一次生成脚本文字。两种建库路径均未直接把原始 trajectory 作为检索返回字段。

### 5　生命周期与污染

[`_cold_start`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/memory.py#L143-L176) 可读已有文档和轨迹文件，按 query 与 build policy 排重。[存储](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/memory.py#L26-L96)包括 JSON、嵌入缓存和重建的 FAISS 索引。写库会重建索引，缓存减少重复嵌入，不意味着写入开销与 N 无关。

论文在线设置每 t 个测试任务更新。[代码 `update`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/memory.py#L276-L367) 先对被选条目更新 hit、success。命中至少三次且成功比例低于 0.5 的条目被删除，之后才按 `vanilla` 全收、`validation` 仅收成功、`reflect` 收成功并尝试修订失败所用脚本分流。因而代码里的 vanilla 也有老条目淘汰，不能机械对应文献描述的纯追加。[`adjust_memory`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/memory_adjust.py#L8-L62) 将旧脚本、回报和执行记录放入提示，含 ALFWorld 专用示例。失败并未被独立归因为“错误记忆”，有用脚本也可能因执行器失误而被改坏。

### 6　训练、数据与目标

文献使用 GPT-4o、Claude-3.5-Sonnet、Qwen2.5-72B-Instruct 做建库/检索比较。离线从训练集筛选成功轨迹，用 LLM 构造脚本，无神经参数微调。在线根据环境完成标签改库。没有面向未来回报的梯度 loss、策略优化器、LoRA 或训练学习率。Actor 与建库调用的模型可分别配置，不能由 API 调用认定共享参数。ALFWorld 由环境判 0/1，TravelPlanner 在测试集两阶段规划后由 GPT-4o 转为 JSON，再比对常识和硬约束。未核全每组在线更新间隔、训练轨迹构成、重复种子及成本。[§4 及附录 C](https://arxiv.org/html/2508.06433v4#S4)

### 7　推理与接口核查

| 入口 | 静态路径 | 关键边界 |
|---|---|---|
| [`llm_api.py`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/llm_api.py#L9-L48) | 生成工作流调用按环境变量选模型，温度 0.2，嵌入选 `text-embedding-3-small` | 未核实所有实验的实际 API 版本、输出向量维度和最终 prompt 长度 |
| [离线入口 `main`](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/run_memp_offline.py#L154-L229) | direct + query，轨迹文件输入上限 300，取 10 条，向观察拼接 task_name 和 guidelines | query 调用 `similarity_search_with_score`，在线按 `w[0].metadata` 解包，离线直接取 `w.metadata`。若返回有分数的二元组，则离线调用不匹配。没有从这里确认表 1 组合条件的原轨迹注入 |
| [在线入口](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/run_memp_online.py#L154-L285) | dev 映射分布内，其余映射分布外。默认 batch 10、30 步，按批产生动作序列和回报再写入。对控制器没有 KV 或递归状态操作 | 检索结果取首条给命中与反思计分，零命中时直接索引有风险。同批多次命中同一 query 时，`memory_list.index(memory)` 总取首次对应的奖励，可能误分信用 |

另有复现障碍。[README](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/README.md#L36-L79)的工作目录拼写与 `ProcedureMem` 不同。在线入口 L171 指定的 `ProcedureMem/config.yaml` 及对应子目录的 `Alfworld/base_config.yaml` 在所查提交按路径请求返回 404。L178–181 将无尾斜线的目录与文件名直接相加。[动作调用 L16–35、L113](https://github.com/zjunlp/MemP/blob/3066a1b280a39c7433ae37d9a745861903a5d3c4/ProcedureMem/run_memp_online.py#L16-L113) 使用占位配置和默认模型，未将命令行模型名传给该调用。代码适合研究局部机制，整套结果的可执行复现未证实。

### 8　实验和反例

[出版版表 1、2 与图 3–5](https://aclanthology.org/2026.findings-acl.866.pdf#page=6)。以下取 GPT-4o，同一行 Step 列为文献在相应任务集上报告的步数，越低越好。

| 建库方式 | ALFWorld Dev | ALFWorld Test | 步数 | TravelPlanner 常识 | 硬约束 | 步数 |
|---|---:|---:|---:|---:|---:|---:|
| 无记忆 | 39.28 | 42.14 | 23.76 | 71.93 | **12.88** | 17.84 |
| 脚本 | 66.67 | 56.43 | 18.52 | 72.08 | 5.50 | 15.79 |
| 完整轨迹 | 67.17 | 74.29 | 16.49 | 76.02 | 8.25 | 14.64 |
| 轨迹与脚本 | **87.14** | **77.86** | **15.01** | **79.94** | 9.76 | **14.62** |

ALFWorld Test 上组合比完整轨迹多 3.57 个百分点，比无记忆多 35.72 个百分点。两种差值对应不同问题。TravelPlanner 组合下常识分提高 8.01，硬约束反降 3.12，故表 1 不支持所有指标都受益。检索表 2 中 AveFact 对 GPT-4o 的常识为 76.02，高于 query 的 73.38，硬约束却是 8.25 对 8.95。没有适用于所有判分规则的单一排序。图 3 报告分组在线调整的进展，不能用表 1 的离线对照来量化在线写入收益。未见上述表项的组间显著性检验。

### 9　独立判断

这组消融表明具体动作示例在 ALFWorld 中已经解释了相当一部分相对无记忆的提升。组合条件还改变了输入信息量，表 1 没有给出等 token 预算下的净抽象价值。在线按批使用已结束测试任务的反馈属于明确的持续适应协议。若拿它与逐题重置、无法获得此前测试反馈的系统对比，差异也包括信息可用性。跨模型复用证明文本接口的可移植性，不保证轨迹可以跨机器人形态执行。作者 [Limitations](https://aclanthology.org/2026.findings-acl.866.pdf#page=9) 明确列出手工设计的向量检索键和对基准显式回报的依赖。

<a id="skillrise"></a>

## A4　SkillRise — 可追踪到训练代码的跨任务信用分配

**1　来源。** [SkillRise: Agentic Reinforcement Learning for Cross-Task Skill Evolution](https://arxiv.org/abs/2607.26784v1)，Zhiyuan Yao、Yuxin Chen、Zhengxi Lu、Zishan Xu、Yueqing Sun、Yifu Guo、Yuquan Lu、Zhengzhou Cai、Kangning Zhang、Zhuowen Han、Zihan Wang、Ziang Ye、Qi Gu、Xunliang Cai、Weiwen Liu、Yongliang Shen。浙江大学、新加坡国立大学、上海交通大学、美团。[2026-07-29 预印本 v1](https://arxiv.org/pdf/2607.26784v1)，未核到正式出版版本。[作者仓库兼项目页](https://github.com/Within-yao/SkillRise/tree/2b38da3ad7b64414305d39609484803b07d3b9b0)，`2b38da3ad7b64414305d39609484803b07d3b9b0`。可查训练配置、环境交互、奖励、优势、损失和 checkpoint 恢复。环境及模型另需准备，未运行。

**2　问题。** 同族的不同实例之间能否通过一份技能文档传递经验？如果修订发生在得分之后，就不能把已经实现的得分当作该修订的成果。与 RIME 的局部探索奖励和窗口差相比，SkillRise 给 solve 本题分，给 curate 此后各题的折扣和。[论文 §3](https://arxiv.org/html/2607.26784v1#S3)

**3　结构。** 两个阶段共享 Qwen3 策略权重，角色指令不同。

```mermaid
flowchart LR
    X["任务 xᵢ 与技能 Sᵢ₋₁"] --> P["πθ · play"]
    P --> E["环境 → 轨迹 τᵢ 和奖励 rᵢ"]
    E --> C["πθ · curate，末题跳过"]
    X --> C
    C --> S["整页更新 Sᵢ"]
    S --> A["下一题 play"]
    E -.-> U["本题 solve 优势"]
    A -.-> V["下游折扣和 → curate 优势"]
```

**4　表示。** 单个可变长 token 序列 Sᵢ 存放可复用流程和失败教训。动作、观察、结果进入写入上下文，下一题只收到文档。请求没有显式空间表示、逐步状态差或直达原轨迹的索引。训练组织可看作 `[序列数,独立展开数,K 个 play 和 K−1 个 curate]`，每个 play 内还有变长的交互轮次。不能将其等同于固定宽度的神经记忆层。

**5　生命周期。** 每条展开从空文档开始，`τᵢ ∼ πθ(· | xᵢ,Sᵢ₋₁)`。当 i<K 时，`Sᵢ ∼ πθ(· | Sᵢ₋₁,τᵢ,rᵢ)`。旧内容能否保留由整页重写决定，没有显式近邻检索或逐条 TTL。[`TrajectoryCollector` 调度](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/agent_system/multi_turn_rollout/skillrise_rollout_loop.py#L311-L383) 区分进入下一题的 `advance` 和重试本题的 `restart`，切换处可写技能、反思或不传递。

**6　训练。** [式 6–8](https://arxiv.org/html/2607.26784v1#S3.SS3)对同序列、同位置、同角色的 N 个样本计算优势。p 为任务位置，z 为角色，n 为独立展开编号。

```text
G(p,play)   = rₚ
G(p,curate) = Σ_{j=p+1}^K γ^(j−p) rⱼ
Aⁿ(p,z)     = Gⁿ(p,z) − meanₙ Gⁿ(p,z)
```

当 K=3，γ=0.6，首份文档的回报为 0.6r₂+0.36r₃，第二份仅为 0.6r₃。下列实现对应该文自己的训练过程。

| 实现位置 | 静态核读 |
|---|---|
| [`skillrise_credit_assignment` L641–684](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/agent_system/multi_turn_rollout/skillrise_rollout_loop.py#L641-L684) | 只累加 play 步的 reward 构造各题 r，再对严格后续位置求和，按角色给每步分派标量 |
| [`ray_trainer.compute_advantage`](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/trainer/ppo/ray_trainer.py#L359-L371) → [`compute_skillrise_outcome_advantage`](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/trainer/ppo/core_gigpo.py#L140-L201) | `[B,L]` token 奖励对响应求和为 `[B]`。按 uid、traj_idx、phase 分组，再按 traj_uid 去重，防止多轮解题在基线均值里重复贡献。mean_norm 只减均值，单例组基线为 0。将结果扩展回 `[B,L]` 并乘 response mask |
| [`dp_actor.py`](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/workers/actor/dp_actor.py#L392-L419) → [`compute_policy_loss`](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/trainer/ppo/core_algos.py#L475-L506) | 论文最大化裁剪重要性比与优势的乘积下界。实现的 token 分支对负优势另有 dual clip，并可加熵项。组内去重不意味着较长响应在 token-mean 损失中的总权重不变 |
| [ALFWorld 启动配置](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/examples/skillrise_alfworld/skillrise_alfworld_qwen3_4b.sh#L21-L102) · [默认配置](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/trainer/config/ppo_trainer.yaml#L36-L77) · [优化器](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/workers/fsdp_workers.py#L354-L378) | `verl.trainer.main_ppo` 接收分组文件，actor 学习率 10⁻⁶、最大输入 4096、响应 1024，跨题取 `traj_gamma=0.6`，非通用 `gamma=0.95`。默认 LoRA rank 0、FSDP actor 参数交给 AdamW、恒定调度、零比例预热。脚本启用无效动作惩罚系数 0.5，关闭 KL loss 与 KL 奖励 |

[实验设置](https://arxiv.org/html/2607.26784v1#S4.SS1)按环境提供的任务族分组、挑选不同实例并按难度排序。每更新 16 组 × 8 条展开 × 3 题，共 384 次解题，基线匹配解题次数，未必匹配生成 token 和写入成本。论文为最多 150 次更新、8 张 H800，脚本参数名为 `total_epochs=150`。无精确 GPU 小时。三个环境各留出 128 题，ALFWorld 启动配置使用 `eval_in_distribution`，未从该配置核准独立最终测试集与模型选择集的关系。

**7　推理。** [训练存取路径](https://github.com/Within-yao/SkillRise/blob/2b38da3ad7b64414305d39609484803b07d3b9b0/verl/trainer/ppo/ray_trainer.py#L952-L1016)管理 actor 权重和训练进度。推理跨任务传递的是文字，每组多出 K−1 个修订阶段，下一题还要读文档。未见部署时需反向更新或继承 KV 的要求。未核到控制周期延迟。

**8　结果。** [表 1、2、图 2–3](https://arxiv.org/html/2607.26784v1#S4)中 Qwen3-4B 的 ALFWorld、WebShop、ScienceWorld Pass@1 依次为 85.9%、84.4%、54.6%，GiGPO 为 83.6%、77.3%、46.1%。表 2 的 Pass@3 衡量**同题**重试。图 2 将 128 个 ALFWorld 留出任务按 K=2、4、6 分组，每题一次，首末设置 83.6% 和 87.5%。图 3 去掉修订后落后约 3 个百分点，纵轴为训练回报。以上均未核实多种子显著性。

**9　判断。** 与单纯的首试优势相比，图 2 更直接检验跨题历史。改变 K 同时改变了分组、可见实例和总修订调用数，不能据此量化某一次写入的独立贡献。论文 [§8](https://arxiv.org/html/2607.26784v1#S8) 明确依赖任务族元数据，最大测试规模为 4B。跨题信用分配可以独立于文字内容讨论，整页重写所需的清晰结束信号和可验证回报，在连续控制中没有天然对应物。

<a id="context"></a>

## A5　七项相邻工作及源码索引

以下各条只针对一个可比较的问题做原文和源码抽查。文件链接固定到审阅提交，未判定这些项目的整体可运行性。

### 同题重试、跨题复用与跨环境泛化

**Reflexion。** Shinn 等，[Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/html/2303.11366v4)，[NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)。§3、图 3 以 ReAct 为 actor，由环境标签与启发式或语言模型判断轨迹，反思模型将问题归纳为语言反馈。作者在 ALFWorld 134 题中报告启发式版本经多轮累计解决 130 题，ReAct-only 在第 6–7 轮间停滞。[`update_memory`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/generate_reflections.py#L29-L47)只对未解且未跳过的实例追加反思。[`alfworld_run`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/alfworld_trial.py#L46-L51) 读最近三条，[`run_trial`](https://github.com/noahshinn/reflexion/blob/218cf0ef1df84b05ce379dd4a8e47f17766733a0/alfworld_runs/alfworld_trial.py#L105-L132)保留已成功状态。**库可增长，读取窗口有界**。累计覆盖率不能当作新任务首试成功率，verbal RL 在这条路径上不更新权重。

**ExpeL。** Zhao 等，[ExpeL: LLM Agents Are Experiential Learners](https://arxiv.org/html/2308.10144v3)，[AAAI 2024 收录信息](https://arxiv.org/abs/2308.10144)。算法 1–3 将训练任务的成功示例及失败与成功对照转化为规则，再用当前任务向量找示例。[`ExpelAgent.update_dynamic_prompt_components`](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L498-L569) 过滤环境和文档类型，经 FAISS 检索并限制提示长度。[`update_rules`](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L696-L743) 新增规则计 2 分，赞成或编辑加 1，反对减 1，库满时减 3，非正删除。该分数是模型对规则的累计投票，未直接估计任务成功的边际变化。表 1 从 HotpotQA 迁移至 FEVER，ReAct 63±0.4，ExpeL 去目标示例 65±1.7，带示例 70±0.7，单位为成功率百分数，误差为四折标准误。目标示例本身解释部分差距，不能把全部提升归于源任务规则。

**AWM。** Wang 等，[Agent Workflow Memory](https://arxiv.org/html/2409.07429v1)，[ICML 2025](https://proceedings.mlr.press/v267/wang25bx.html)。§2 从经历中抽取可替换参数的子程序。离线版在测试前固定，在线版可采用自动评判的成功轨迹。[WebArena 流程](https://github.com/zorazrw/agent-workflow-memory/blob/8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1/webarena/pipeline.py#L6-L40)按网站逐题执行、评测、重新归纳。[归纳脚本](https://github.com/zorazrw/agent-workflow-memory/blob/8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1/webarena/induce_prompt.py#L112-L161)的 autoeval 分支从结果目录筛选，按 intent template 分组采样后重新写入工作流文件。该路径的可见历史受结果目录影响，重复运行需要注意陈旧样本。预印本表 1 的 WebArena GPT-4 成功率 AWM 为 35.5%，SteP 为 33.0%。§4.1 的规则归纳版本为 35.6%，语言模型归纳为 35.5%。该结果不足以支持复杂归纳器在这一指标上更优。

### 记住事实与改善操作的区别

**Generative Agents。** Park 等，[Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/html/2304.03442v2)，[UIST 2023](https://research.google/pubs/generative-agents-interactive-simulacra-of-human-behavior/)。§4 以事件与反思构成可检索记录。重要性累计越过阈值后归纳新想法，递归纳入检索。§6.5 的行为可信度 TrueSkill 均值为完整系统 29.89、无反思 26.88。此处人评的对象是行为可信度。[`run_reflect`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/reflect.py#L99-L132)生成三个关注点，检索后把 thought、embedding 与 evidence 写回。

论文按距上次访问的模拟小时数用 0.995 衰减，重要性、新近性、相关性归一化后等权。所查 [`new_retrieve`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L218-L269) 将 `last_accessed` 升序排列，按新近性、相关性、重要性的顺序额外乘 0.5、3、2。[`extract_recency`](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/cognitive_modules/retrieve.py#L132-L152) 按排序位置取幂，[默认衰减值](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/reverie/backend_server/persona/memory_structures/scratch.py#L57-L62) 为 0.99。由此在默认值下，较早访问的项在这一分量反会更高。该判断只限所读路径，存档可以覆盖默认配置。

**MemGPT / Letta。** Packer 等，[MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/html/2310.08560v2)，[项目页](https://research.memgpt.ai/)。§2 将指令、可写工作区与 FIFO 消息留在主上下文，recall 保留历史对话，archival 供长期插入和搜索。函数调用和 heartbeat 允许多次取回。表 2 在深层对话记忆检索上，GPT-4 的准确率从 32.1% 到 92.5%。前者只有五次对话的有损摘要，后者能分页搜索完整历史，信息可用性也改变了。

项目链接现跳转至 [Letta 说明页](https://github.com/letta-ai/letta/blob/8816d3a8516893bfdc0fa14bfb1235226012e295/README.md#L1-L38)。为核对早期结构，另读 tag `0.2.0` 的 [`Agent.summarize_messages_inplace`、`edit_memory_*` 和两类搜索](https://github.com/letta-ai/letta/blob/d6115d65d43aef592b9a7b755efbc771c5ecc494/memgpt/agent.py#L659-L789)。摘要压缩时保留 system，编辑后重建提示，recall 支持文本及日期检索，archival 通过 persistence manager 分页。此 tag 是可追溯的历史实现，无法确认与表 2 运行版本完全一致。

**Memory-R1。** Yan 等，[Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning](https://arxiv.org/html/2508.19828v5)，[ACL 2026 正式版](https://aclanthology.org/2026.acl-long.583/)。§3 中 manager 学 ADD、UPDATE、DELETE、NOOP，训练该角色时用冻结的 answer agent 回答更新后的问题。另训回答者从候选中提炼证据。两者有 PPO/GRPO 两种设置。表 1 在 LoCoMo 的 LLaMA-3.1-8B 上，Memory-SFT、PPO、GRPO 的总体 F1 为 42.81、41.05、45.02。额外 RL 没有在每种算法上都超过 SFT。

[`generation.py`](https://github.com/yansikuan/memory-r1/blob/f5ca10a45a08320b60575010c622fed6d3b3c686/memory_manager/memrl/generation.py#L414-L496)按对话双方各取至多 30 条。正式版[式 4](https://aclanthology.org/2026.acl-long.583.pdf#page=4)写作 exact match，公开训练入口[`main_ppo.py`](https://github.com/yansikuan/memory-r1/blob/f5ca10a45a08320b60575010c622fed6d3b3c686/memory_manager/verl/trainer/main_ppo.py#L150-L157)却实例化 [`RewardManagerBestMixed`](https://github.com/yansikuan/memory-r1/blob/f5ca10a45a08320b60575010c622fed6d3b3c686/memory_manager/memrl/reward_managers.py#L109-L155)，将 0.7×精确匹配 + 0.3×格式分放在 `[B,L]` 的最后有效 token，F1 仅记日志。这是**回答可用性**的监督，无法证明未来行动策略改善。

### 多任务训练中，谁应该为未来负责

**CoD。** Chen 等，[Connect the Dots: Training LLMs for Long-Lifecycle Agents with Cross-Domain Generalization Via Reinforcement Learning](https://arxiv.org/html/2606.20002v2)，2026-09-20 v2。§3.1 以提示中的 hint 串接任务。[Trinity-RFT 的 `CoDAdvantageFn.process_iterative_hint_e2e_causal`](https://github.com/agentscope-ai/Trinity-RFT/blob/66006a9626ea805095d423b5b4b6f7d77623e9ce/trinity/algorithm/advantage_fn/cod_advantage.py#L252-L332) 给 solve 从当前题至末题的回报序列，给 gen_hint 自身奖励和之后各题的回报。可取均值、窗口均值或折扣和，再按任务、角色、位置计算组基线。与 SkillRise 不同，solve 也被未来回报直接监督。与 RIME 不同，该支路不减历史窗口。§3.3 图 4 的 Qwen3-8B FrozenLake-Obscure 训练回报在位置 0 从 0.18 升至 0.45，位置 3 从 0.28 升至 0.76。同节 TerminalSimulator 的不同题序列没有明显后段优势，表明权重学习带来的整体提升可以和部署期跨题收益分离。

<a id="audit"></a>

## A6　检索、核读与证据边界

- **范围。** 截至 2026-12-26。以 `RIME ACT WRITE`、作者名和标题、`agent memory continual`、`procedural memory`、`MemCon`、`MemP` 检索，沿引用链补查 CoD、SkillRise、AWM 等。按题名、作者、arXiv ID 与正式版归并。优先纳入能定位写入者、读取者、反馈对象、对照和任务边界的工作。独立核对 arXiv、ACL Anthology、出版社或作者项目页、Hugging Face 数据卡及 GitHub。未使用二手文章中的结果，未取得可穷举的检索命中总数。
- **主体阅读。** RIME 站点与文章源码的公式、数据设置、表 1–5、问答分析、结尾及案例说明，任务数据卡和基准计分路径。MemCon v4 §§3–4 及附录 A、C、D 相应表格。MemP v4 和 Findings 版方法、结果、限制及评测说明。SkillRise v1 §§3–5、8 和公开的 ALFWorld 训练路径。具体文件与提交见各节链接。
- **比较性阅读。** A5 七篇仅核读条目所述章节、指标和代码分支。其余任务、依赖和版本未逐一审计。MemGPT 的早期 tag 和现有 Letta 指针分别核读。没有把后续仓库快照认定为论文实验运行时的准确源码。
- **未验证。** RIME 训练实现、各论文私有模型版本与实际运行日志、数据污染排查、统计检验复算、原始 checkpoint、墙钟成本、物理闭环外推均不在核实之列。库中存在的函数不一定在对应评测中被调用。文件级差异为静态发现，没有据此推断未公开代码或认定实验无效。
