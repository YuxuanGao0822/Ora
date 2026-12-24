# 2025–2026 具身 Lifelong / Experience Memory 与自进化深度调研报告（面向标准无魔改基准与 Ora/ROMA）

**日期**：2026-12-24  
**核心原则**：**不再魔改任何仿真物理参数去“造题”**；直接在社区/官方公认的**原生未改动标准基准**上，找出真正能把 Lifelong / Experience Memory 做出大幅可复现涨点（+15–30 pp）的机制、评测协议与 ROMA 专属创新点。

---

## 一、全领域文献全景（2025–2026）：哪些方法在标准基准上真正涨点？

截至 2026 年底，围绕 VLA / 具身基础模型的 Lifelong Learning、Experience Memory、Test-Time Adaptation 与 Self-Improvement 已形成 **4 条清晰技术路线**。按“是否在未魔改标准基准上产生大幅真实提分”横向对比如下：

| 路线家族 | 代表工作（2025–2026） | 核心机制 | 标准基准实测涨幅（零魔改物理） | 涨点本质原因 | 对 Ora（ROMA）的启发与硬边界 |
|---|---|---|---|---|---|
| **1. 无参数推理期引导**（Non-Parametric Steering） | **Retrieve-then-Steer** (2026.05, arXiv:2605.10094)<br>**PhysMem** (2026.02, arXiv:2602.20323) | 存成功段 → 检索相似观测-动作 → 在流匹配去噪采样中注入精英动作先验（`RtS`），或验证物理规则写回文本（`PhysMem`） | `RtS`：LIBERO-10 `+2.0~+2.8 pp`（`81.6→84.4%`, `92.4→94.4%`），SimplerEnv `+3.7 pp`；`PhysMem`：砖块插装规划 `23→76%` | 冻结策略不做权重学习时，仅靠引导只能在原分布支撑集内微调边缘样本，**上限极低（动作层仅 +2–4 pp）** | **已在我们昨夜 1,080 局实验上证伪**：Ora 是离散 5-token FSQ，不能像连续 Flow-Matching 平滑混合先验；`K=8` 重排慢 `+279 ms/块` 且仅 `1.14%` 块偏离 `max-logp` |
| **2. 经验回放 + 轻量在线/持续参数适配**（Experience-Augmented Continual Adaptation / TTT） | **ExpReS-VLA** (ICRA 2026)<br>**LifeLong-RFT** (RSS 2026, arXiv:2602.10503)<br>**EVOLVE-VLA** (2025.12)<br>**T²VLA** (2026.06, arXiv:2606.29892)<br>**Stellar VLA** (NeurIPS 2026)<br>**Dejavu** (2026.04)<br>**COMET** (2026.12) | 维护**成功 + 失败双经验库（$\mathcal{B}^+ / \mathcal{B}^-$）**（压缩冻结视觉特征省 97% 空间）→ 检索相关经验 → 用**对比损失 THCL / 过程奖励 RFT / 置信度自举 RL / 残差修正 / 轻量 LoRA** 真正改写策略分布，并用小比例回放防遗忘 | `ExpReS-VLA`：LIBERO-Spatial **`+10.5 pp`**（`82.6→93.1%`）、Long **`+11.3 pp`**（`61.0→72.3%`）；<br>`LifeLong-RFT`：LIBERO Continual **`+22%` 相对增益**（仅 20% 数据）；<br>`EVOLVE-VLA`：LIBERO-Long **`+8.6 pp`**、Object **`+29.9 pp`**、1-shot **`+22.0 pp`**、跨任务零样本 **`0→20.8%`** | **真正修改了困难状态下的策略分布**，并显式利用失败样本划清决策边界（而非只在冻结模型的坏样本里挑矮子） | **高涨幅主力机制**；且 2026 年多篇研究（如 Liu et al. 2026）证实：**大规模预训练 VLA 搭配轻量 Experience Replay 天生对遗忘具有强抵抗力**，但需防护 OOD 表征漂移 |
| **3. 可学习的原生上下文/前缀记忆条件化**（Trained In-Context / Inline Memory Conditioning） | **RICL** (CoRL 2025)<br>**Optimus-R** (2026.09)<br>**MemoryVLA** (ICLR 2026, arXiv:2508.19236)<br>**SimpleMemVLA** (2026.09)<br>**Mem4Act** (2026.10)<br>**MemER** (ICLR 2026, arXiv:2510.20328) | **核心区别**：通过专门的 **Retrieval-Conditioned Fine-Tuning（ICL SFT）** 或 **Memory-First 两阶段训练**，教会 Transformer Attention 真正读懂检索进来的跨局示例/技能前缀，在**单次前向中直接改变动作分布** | `RICL`：检索 10–20 条示例即可**零参数更新**泛化到全新任务；<br>`MemoryVLA / SimpleMemVLA / Optimus-R`：在 LIBERO-5、SimplerEnv 等长程任务显著提分 | **冻结基座天生不会用检索进来的外部历史**（解释了为何昨夜 `B2/B3` 打平 `B0`）；只有经过记忆条件化训练，Attention 才会把检索到的经验转化为动作修正 | **与 Ora 单流架构最契合**：Ora 是原生 1M-context 单流 VLM（24L GDN + 8L Full-Attention），把跨局经验作为前缀注入 Full-Attention，单次前向零额外采样延迟 |
| **4. 显式推理记忆 + 自进化飞轮**（Memory Reasoning + Self-Improving Flywheel） | **RMR-VLA** (2026.11, arXiv:2611.30145)<br>**PLD** (2025.11)<br>**Reflection-VLA** (2026.01)<br>**ESI** (2026.11)<br>**Practice** (2026.08)<br>**SC-VLA** (2026.02, arXiv:2602.21633) | 把事件/状态/子目标/失败归因显式写入**可微推理链（text trace）**，用 **GRPO / 失败反思 / 拒绝采样 SFT** 在自身探索的成败轨迹上迭代自举 | `RMR-VLA`：RoboMME **`66.46%` (SOTA)**、LIBERO-Mem **`90.08%`**；<br>`PLD`：LIBERO **`99%`** | 直接打击长程与推理任务的真正死穴（目标选错、子目标遗忘、误停、重复犯错），且对文本推理 token 做 GRPO/RFT 避开了高维动作噪声 | **直击 Ora 原生最大短板**：我们历史 2,080 局和 320 局审计已证明，Ora 在 `v1` 上 **84% 失败来自首轮规划错（47.4%）和误停（36.8%）**，底层 30 Hz 运动原语上限很高 |

---

## 二、文献空白与 Ora（ROMA）的独特研究切口

把上述 4 条路线横向一拉，**整个 2025–2026 文献存在一个非常清晰、且只属于 ROMA 范式的结构性空白**：

1. **现有 Lifelong / Continual VLA（`ExpReS-VLA`, `LifeLong-RFT`, `EVOLVE-VLA`, `T²VLA`, `Stellar VLA`）都是“无思考的反应式 VLA”**：
   - 它们只能做 `Image → Action` 映射，既没有统一流内的 `<think>` 规划与 `<done>` 终止决策，也没有混合循环-全注意力骨干（24L GDN + 8L Full-Attention）。
   - 因此它们只能把经验存成底层视觉特征或动作片段，**无法在认知规划层与底层 30 Hz 运动层之间建立统一的跨局经验闭环**。
2. **现有记忆 VLA（`MemoryVLA`, `SimpleMemVLA`, `RMR-VLA`, `Mem4Act`, `MemER`）几乎全是“单局内工作记忆（Intra-Episode Memory）”**：
   - 它们解决的是单局内“杯子藏球/遮挡计数”的局部可观测性问题，**一局结束记忆清空，不会跨 Episode 从自身成败中持续自我进化**。
3. **而 ROMA（Ora）有我们亲手证实的三条专属结构特征**：
   - **单流双通道**：`<think>`（稀疏认知规划）、`<done>`（终止）与 5-token `FSQ`（30 Hz 运动原语）在同一个自回归流里生成，但联合全 token RL 会引发动作/路由相对思考 **5.6–9.5× 的漂移失衡**（`followup-05-canary` 实测）。
   - **混合记忆双层解耦**：24 层 GDN 负责单局内高频 30 Hz 流体状态（但长时序会累积历史惯性压坏深层几何读出 `+26.75 mm`, $p=0.0020$，`followup-07` 实测），而 **8 层 Full-Attention 天然适合承接干净、跨局持久的经验上下文**。
   - **冻结基座无法零样本消费跨局经验**：昨夜 1,080 局实测证明，不经训练直接往冻结 Ora 塞历史（`B2`）、文本总结（`B3`）或做 `K=8` 启发式重排（`B4/B6`），收益为 **`0.0` 到 `−5.0 pp`**。

---

## 三、标准无魔改基准全景盘点（严禁再改物理环境）

按“社区认可度 × 与 Ora 本体兼容性 × Amax 现有工程成本 × 提分空间”系统盘点 4 个公认标准基准：

| 标准基准 | 是否原生零魔改 | Ora-BF16 当前真实基线 | 任务数与结构 | Amax 现状与吞吐 | 审稿人评价与定位 |
|---|---|---|---|---|---|
| **1. `ABC-Sim` 官方全套**（`abc_crank` + `v1` + `puzzles_v1`） | **100% 官方原生**（Amazon-FAR Ora 配套基准） | 总计 **45.6%**（2,080 局已测）：<br>• `abc_crank` 29 任务：**72.2%**（含 `40%/35%/15%/5%/0%` 困难接触操作）<br>• `v1` 62 任务：**35.3%**（6 大推理操作族 `a–f`，大量落在 `15%–55%` 黄金提分区）<br>• `puzzles_v1` 9 任务：**51.1%**（含遮挡记忆与多步推理） | **100+ 官方标准双臂任务**，天然覆盖接触操作、空间变换、排序计数、组合规划、遮挡记忆 | **现成零搭建成本**：5×A100 支持 **15 路并发、120–150 局/小时**，完整可微训练栈 `venv-native` 已验证 | **Ora/ROMA 论文必测主基准**：零本体错配、零造题嫌疑、失败率真实且有巨大提分空间 |
| **2. `LIBERO` 家族**（`LIBERO-Spatial/Object/Goal/10/90` + `LIBERO-Plus` + `LIBERO-MAX`） | **100% 社区头号标准** | 零样本 0%（7D 单臂跨本体）；社区 `lerobot/ora` 微调后标准 LIBERO **96.5%**，**`LIBERO-MAX Lite` 60.4% Base / 46.9% Dynamic** | 经典 **Lifelong Learning 评测协议**（序列任务流 + Forward/Backward Transfer + `LIBERO-MAX` 动态变化） | Amax 需新建 `LIBERO` 环境与 7D 适配层（约 1–2 天工程，但单局推理极快） | **顶会审稿人最认的横向基准**：可直接与 `ExpReS-VLA / EVOLVE-VLA / LifeLong-RFT / Stellar VLA / MemoryVLA / Retrieve-then-Steer` 同表对比 |
| **3. `RoboTwin 2.0` (`demo_randomized`) + `RMBench`** | **100% 社区标准双臂基准** | 零样本在 AgileX 上因腕相机 FOV 差与跨本体错配大多 `0/10`（`open_microwave 2/10`） | 50 项随机化双臂任务 + `RMBench` 9 项原生记忆任务 | Amax 已有 `robotwin2-zero-v1` 环境，但吞吐较慢（5 卡 ~50 局/小时），且需先用官方专家数据做一轮本体对齐 SFT 才能进入可爬坡区 | 适合做第二阶段泛化验证，**不适合当第一阶段高频迭代主战场** |
| **4. `RoboMME` (ICML 2026 Oral)** | 100% 社区新标准 | 未测（单臂/通用记忆基准） | 16 项时间/空间/物体/程序记忆任务（侧重单局内记忆，非跨局终身学习） | 需全新接入 | 更偏向单局内工作记忆（如 `RMR-VLA`），与“跨局终身经验学习”定位略有偏移 |

### 明确的基准选择策略（零魔改、高杠杆）

- **第一主战场（立刻零成本启动）**：**原生未改动 `ABC-Sim`（`abc_crank` + `v1` + `puzzles_v1`）**。无需改一行仿真代码，直接用官方原生任务构造标准 **Lifelong Benchmark Protocol**：
  1. **Continual Multi-Task Stream（顺序多任务流）**：依次经历多个原生任务族（接触操作 → 空间变换 → 排序/组合推理 → 遮挡记忆），评测 **平均成功率、前向迁移（Forward Transfer）与旧任务防遗忘（Backward Transfer / Retention）**；
  2. **Online Self-Improvement per Task（跨局自进化曲线）**：同一原生任务连续面对未见种子 Ep 1 → Ep 20，评测单次成功率随自身经验积累的上升斜率；
  3. **Held-Out Unseen Task Test-Time Adaptation（零梯度/快适应泛化）**：冻结主干与已训好的记忆适配模块，面对**从未参与训练的留出原生任务**，只靠跨局经验库增长（Ep 1 → Ep 10）评测泛化提分。
- **第二主战场（主方法在 `ABC-Sim` 跑出稳定 `+15–25 pp` 大幅提分后横向扩展）**：接入 **`LIBERO` Continual + `LIBERO-MAX`**（或 `RoboTwin 2.0`），形成“双基准（原生双臂 ROMA 基准 + 社区通用 Lifelong 基准）”顶会级实验矩阵。

---

## 四、真正能在标准基准大幅提分的核心方法设计：**Dual-Loop Experiential Lifelong ROMA**

直接吸取两方面的硬教训：
- **教训 A（来自昨晚 1,080 局）**：冻结基座不训练、只做外挂检索/启发式重排（`B2/B3/B4/B6`），提分 = `0.0 pp`。
- **教训 B（来自 2025–2026 SOTA：`ExpReS-VLA`、`RICL`、`LifeLong-RFT`、`EVOLVE-VLA`、`RMR-VLA`）**：真正能在标准基准涨 **+10–25 pp** 的方法，必须同时做到两件事——**(1) 显式维护成功 + 失败双经验库；(2) 让模型通过轻量参数训练真正学会消费并内化这些经验**。

针对 Ora（24L GDN + 8L Full-Attention + 统一 `<think>`/`<done>`/`FSQ` 流），提出 **快慢双环经验记忆自进化框架（Fast–Slow Experiential Lifelong ROMA）**：

### 1. 双粒度结构化经验库（Dual-Granularity Experience Bank $\mathcal{M} = \{\mathcal{M}^+, \mathcal{M}^-\}$）
每局结束清空 Ora 内部 24L GDN 与 8L KV，但向外部持久化经验库写入一条压缩后的跨局经验（**零仿真器特权信息**）：
- **检索键（Key）**：任务指令嵌入 + 首帧/关键帧冻结 ViT 特征（参考 `ExpReS-VLA`，省 97% 存储）+ 阶段特征。
- **经验值（Value）**：
  - **成功经验 $\mathcal{M}^+$**：被验证成功的核心认知规划摘要（来自本局真实成功的 `<think>` 关键决策/子目标顺序）+ 关键动作锚点特征 + 成功计数与置信度；
  - **对比失败经验 $\mathcal{M}^-$**：失败类型标签（规划/选物错、未达标早停 `<done>`、接触失稳/卡滞）+ 失败前关键状态与错误决策（用于构造“避坑边界”，而非盲目模仿失败）；
  - **原型合并与冲突降权（Consolidation & Revision）**：相似经验合并为原型并维护 `(n_succ, n_fail, recency)`；当某条曾成功的经验在后续局连续失效时自动降权，并用新的 `(旧失败 → 新成功)` 对比对覆写。

### 2. 快环：原生上下文经验条件化（Fast Non-Parametric Cross-Episode Adaptation，零重排延迟）
- **机制**：在新一局开始（及可选的卡滞复核节点），从 $\mathcal{M}$ 检索最相关的 $k$ 条**成功原型 + 对比失败警示**，格式化为结构化 **Experience Prefix** 注入 Ora 的 **8 层 Full-Attention 记忆通道**（此时 24L GDN 保持干净初始态，彻底避开 GDN 历史污染与 `+279 ms` 的 `K=8` 重排开销）。
- **关键升级（区别于昨晚失败的 `B2/B3`）**：通过 **Retrieval-Conditioned Training（参考 `RICL` + `RMR-VLA`）** 训练轻量 **Experience-Conditioned LoRA**，让 Ora 真正学会：
  - 看到检索到的成功策略模式时，直接把首轮 `<think>` 规划和后续单次前向 `FSQ` 动作分布对齐到高成功路径；
  - 看到检索到的高频失败警示（例如“某规则下易早停/易碰倒”）时，主动抑制错误 `<done>` 路由并触发修正路径。

### 3. 慢环：自生成对比经验巩固与防遗忘回放（Slow Parametric Consolidation via Contrastive RFT + Replay）
- **完全无需外部人类示教或特权专家**，直接从模型自身在标准基准上的交互流中自举提分：
  1. **探索与成败配对收集**：在当前任务流运行中，利用适度探索采样（`pass@K` 自探索——已在我们多个原生任务上验证存在真实高成功路径，如 `d_knapsack`、网格、抓放等）从 `Fresh Ora` 原本只有 `15%–50%` 的标准任务上自动收集真实成功轨迹 $\tau^+$ 与失败轨迹 $\tau^-$。
  2. **三项联合更新目标（只更新轻量 LoRA，冻结 Ora 主干视觉与 FSQ Codec）**：
     $$\mathcal{L} = \underbrace{\mathcal{L}_{\text{EC-SFT}}(\tau^+ \mid \mathcal{R}^+, \mathcal{R}^-)}_{\text{条件化正例巩固（含 think / action / done）}} + \lambda_{\text{con}} \underbrace{\mathcal{L}_{\text{Contrastive / DPO}}(\tau^+ \succ \tau^- \mid \mathcal{R}^+, \mathcal{R}^-)}_{\text{失败边界对比抑制（重点修规划错与误停）}} + \lambda_{\text{kl}} \mathcal{L}_{\text{KL}}(\pi_\theta \| \pi_{\text{base}})$$
     - **抗遗忘经验回放（Experience Replay）**：每轮巩固批次强制混入 `20%–30%` 历史任务的 $\mathcal{M}^+$ 成功轨迹（参考 `ExpReS-VLA` 与 Liu et al. 2026 的防遗忘实证），并配 KL 锚定，保证顺序学完多组新任务后旧高分任务不掉点；
     - **解决多时间尺度失衡**：针对我们 `followup-05-canary` 测出的 `action`/`done` 相对 `think` 漂移快 `5.6–9.5×` 的现象，对 `<think>`、`<done>` 与 `FSQ action` 施加**分通道加权与分层 KL 约束**（或分阶段先稳认知条件化再联调底层动作），避免底层 30 Hz 抓放能力漂坏。

---

## 五、审稿人攻防：最小可证伪实验与必做对照矩阵

### 1. 强审稿人最可能的 3 个攻击点与针对性防线
1. **“涨点到底是 Lifelong Memory 带来的，还是单纯在线 SFT/RFT 刷出来的？”**
   - **必做拆解对照**：在完全相同的总交互局数与计算预算下，同台对比：
     - `B0: Fresh Ora`（冻结基座）
     - `B1: Frozen + Textual Memory`（无训练检索提示，对应 `B3`）
     - `B2: Pure Online RFT + Replay（无推理期经验检索）`（**最强参数化基线**）
     - `B3: Ours w/o Contrastive Failure Memory`（仅用 $\mathcal{M}^+$，消融失败经验）
     - `B4: Ours Full（快环检索条件化 + 慢环对比巩固与回放）`
   - **胜出硬标准**：`B4` 不仅在已见任务流的**最终成功率与防遗忘（Backward Transfer）**上高于 `B2`，而且在**留出未见任务（冻结 LoRA 权重，只靠外部经验库从 Ep 1 涨到 Ep 10）**上打出显著的单调上升曲线（而 `B2` 在冻结权重下 Ep 1→Ep 10 恒定不变！）。
2. **“是不是在同一个固定种子上背答案？”**
   - **铁律**：流内每一局都是**严格互不重复的全新随机种子**；每轮汇报都单独区分 **Online Stream 实时成绩**、**Held-Out Unseen Seeds 独立测试成绩**、以及 **Held-Out Unseen Tasks 零梯度泛化成绩**。
3. **“有没有可能只在 `ABC-Sim` 有效？”**
   - 第一阶段先在零成本的官方 `ABC-Sim` 跑出硬核大涨点与完整消融；确立核心机制有效后，第二阶段直接横向拓展至 `LIBERO`（Continual + `LIBERO-MAX`）或 `RoboTwin 2.0`。

### 2. 第一阶段最小可证伪 Pilot（100% 原生无魔改 `ABC-Sim`，无需改一行仿真代码）

从官方 104 个原生任务中，直接按已测基线挑选 **10 个高提分空间任务 + 2 个高分防遗忘护栏任务**：

| 分组 | 官方原生任务名 | 历史 Fresh Ora 基线 | 任务类型 | 用途 |
|---|---|---:|---|---|
| **训练顺序流（6 任务）** | `load_plates_into_dish_rack` | 40% (8/20) | `abc_crank` 接触放置 | 物理操作自进化 |
| | `sweep_away_paper_scraps_from_table` | 35% (7/20) | `abc_crank` 双臂清扫 | 长程重复动作自进化 |
| | `reasoning_pnp_a_mirror_image` | 15% (3/20) | `v1` 空间镜像 | 规划+精确摆放 |
| | `reasoning_pnp_d_knapsack` | 25% (5/20) | `v1` 组合背包 | 算术规划+防早停 |
| | `reasoning_pnp_c_make_pairs` | 35% (7/20) | `v1` 配对计数 | 规则推理+防早停 |
| | `reasoning_pnp_b_sort_by_shape` | 35% (7/20) | `v1` 形状分类 | 多步分类+防遗忘 |
| **留出未见任务（4 任务，测试期冻结权重只涨经验库）** | `reasoning_pnp_a_half_turn` | 20% (4/20) | `v1` 空间 180° 变换 | 测快环同族跨任务泛化 |
| | `reasoning_pnp_b_correct_misclassified` | 45% (9/20) | `v1` 纠错分类 | 测快环经验迁移 |
| | `reasoning_pnp_e_fix_sequence_error` | 40% (8/20) | `v1` 序列纠错 | 测跨族未见任务快适应 |
| | `reasoning_pnp_occluded_color_recall` | 25% (5/20) | `puzzles_v1` 遮挡记忆 | 测记忆+推理跨任务泛化 |
| **旧任务防遗忘护栏（2 任务）** | `put_plastic_bottles_in_bin` | 100% (20/20) | `abc_crank` 高分基础 | 验证不发生灾难性遗忘 |
| | `pouring` | 80% (16/20) | `abc_crank` 高分灵巧 | 验证 30 Hz 运动原语零退化 |

**明确的 Go / No-Go 验证标准**：
1. **标准基准主涨点**：在 6 个顺序训练流任务的**独立未见测试种子**上，`Ours` 相比 `Fresh Ora`（平均 `30.8%`）提升 **`≥ +20 pp`**（冲向 `50%–65%+`），且 2 个高分护栏任务掉点 **`≤ 5 pp`**；
2. **Lifelong 记忆净贡献**：在 4 个**留出未见任务**上（LoRA 权重冻结，只积累外部经验库 Ep 1 → Ep 10），`Ours` 表现出清晰的跨局上升曲线并显著高于 `B0 Fresh Ora` 与 `B1 Frozen Textual Memory`，且在全部 12 项任务综合分与防遗忘上击败 `B2 Pure Online RFT`。
