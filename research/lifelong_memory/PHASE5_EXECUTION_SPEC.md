# Phase 5 工程实现规范：Fast–Slow Experiential Lifelong ROMA（零魔改 `ABC-Sim` 标准基准）

**研究主线**：Experience-driven Lifelong Memory for Omni-Action Models  
**核心原则**：**禁止修改任何仿真环境物理参数或任务逻辑**；全部在 Amazon-FAR 官方原生 `ABC-Sim`（`abc_crank` + `v1` + `puzzles_v1`）标准基准上执行，目标是产出可复现、统计扎实、显著击败 `Fresh Ora` 与 `Pure Online RFT + Replay` 的基准涨点与留出未见任务跨局自进化曲线。

---

## 一、运行底座与复用清单（直接复用 Amax 已有验证栈）

- **冻结基础模型**：`/data1/workspace/gaoyuxuan2/ora-runtime/models/bf16-88b95839`（`Amazon-FAR/Ora-BF16`）
- **训练与可微推理环境**：`/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native/venv-native`（PyTorch 2.14.1+cu126、Transformers 5.19.0、PEFT 0.22.0、FLA 0.6.2、causal-conv1d 1.7.0）
- **仿真站环境**：`/data1/workspace/gaoyuxuan2/ora-runtime/sim-v1/station/bin/python` + `/data1/workspace/gaoyuxuan2/ora-runtime/sim-v1/abc-rigor`（原生 104 任务全支持，无 TCP 锁步）
- **已有可复用代码模块**：
  - `research/ora_followup/rl_native/adapters.py`：Projection-only LoRA（`all_lm` r=16, α=32，18.1M 参数；或 `full_attn_only` 3.9M 参数），确定性反向零误差
  - `research/ora_followup/rl_native/replay.py` & `canary_train.py`：整轮前向 + 单行输出头可微回放（精确对齐 `think` / `action` / `done+route` 三信道）
  - `research/ora_followup/rl_native/canary_pool.py`：多卡并发 rollout 与 LoRA 热加载
  - `research/lifelong_memory/policy.py` & `stream_state.py`：逐局彻底复位 24L GDN + 8L Full-Attention KV、原子快照持久化
- **算力归属**：仅通过 `/data1/workspace/gaoyuxuan2/ora-runtime/followup-01/run_card.py` 使用授权卡 **GPU `1, 3, 4, 5, 6`**；绝不修改或停掉 `reserve_v2.py`；运行结束后自然释放锁由 `reserve_v2.py` 自动回收占卡。
- **新代码目录**：`research/lifelong_memory/exp_roma/`；Amax 运行产物目录：`/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-exp-roma/`。

---

## 二、零魔改标准基准与严格数据切分（12 个官方原生任务）

全部使用 `abc-rigor` 原生任务定义、原生视觉、原生物理、原生成功判据与默认最大动作块预算（不做任何物理参数改写）：

| 角色 | 官方原生任务名 | 套件 | 历史 `Fresh Ora` 基线 |
|---|---|---|---:|
| **顺序训练流 T1** | `load_plates_into_dish_rack` | `abc_crank` | 40% (8/20) |
| **顺序训练流 T2** | `sweep_away_paper_scraps_from_table` | `abc_crank` | 35% (7/20) |
| **顺序训练流 T3** | `reasoning_pnp_a_mirror_image` | `v1` | 15% (3/20) |
| **顺序训练流 T4** | `reasoning_pnp_d_knapsack` | `v1` | 25% (5/20) |
| **顺序训练流 T5** | `reasoning_pnp_c_make_pairs` | `v1` | 35% (7/20) |
| **顺序训练流 T6** | `reasoning_pnp_b_sort_by_shape` | `v1` | 35% (7/20) |
| **留出未见任务 U1** | `reasoning_pnp_a_half_turn` | `v1` | 20% (4/20) |
| **留出未见任务 U2** | `reasoning_pnp_b_correct_misclassified` | `v1` | 45% (9/20) |
| **留出未见任务 U3** | `reasoning_pnp_e_fix_sequence_error` | `v1` | 40% (8/20) |
| **留出未见任务 U4** | `reasoning_pnp_occluded_color_recall` | `puzzles_v1` | 25% (5/20) |
| **防遗忘护栏 G1** | `put_plastic_bottles_in_bin` | `abc_crank` | 100% (20/20) |
| **防遗忘护栏 G2** | `pouring` | `abc_crank` | 80% (16/20) |

### 严格种子隔离（绝不泄露测试种子）
- **在线探索与慢环训练种子池**：每个训练流任务 `T1–T6` 使用 `seed ∈ [1000, 1999]`（互不重复）。
- **独立主评测种子池**：`T1–T6` 与 `G1–G2` 各固定 `20` 个独立未见测试种子 `seed ∈ [2000, 2019]`（评测期全部确定性/原生推理配置）。
- **留出未见任务跨局自进化种子池**：`U1–U4` 每任务运行 **3 条独立 10 局连续流**（流 1：`[3000..3009]`、流 2：`[3010..3019]`、流 3：`[3020..3029]`，每臂 120 局），**测试期间 LoRA 权重完全冻结**，仅允许外部经验库 $\mathcal{M}$ 随局数 `Ep 1 → Ep 10` 演化。

---

## 三、核心算法架构：Fast–Slow Experiential Lifelong ROMA

### 1. 双粒度跨局经验库 $\mathcal{M} = (\mathcal{M}^+, \mathcal{M}^-)$（零仿真器特权信息）
每局结束强制彻底重置 Ora 24L GDN 与 8L Full-Attention KV，仅从本局**可观测轨迹**提取并写入 $\mathcal{M}$：
- **检索键（Key）**：
  - `k_task`：任务指令文本嵌入的均值归一化向量（直接取冻结模型 `embed_tokens` 均值，无外部依赖）；
  - `k_vis`：首帧三视角 RGB 经冻结 Ora ViT 池化后的均值归一化向量（压缩存储，不落盘原始大张量）；
  - 混合检索得分：$s(q, m) = 0.6 \cdot \langle k_{\text{task}}^q, k_{\text{task}}^m \rangle + 0.4 \cdot \langle k_{\text{vis}}^q, k_{\text{vis}}^m \rangle$。
- **经验记录内容（Entry）**：
  - `outcome`: `success`（入 $\mathcal{M}^+$）或 `failure`（入 $\mathcal{M}^-$）；
  - `failure_mode`（仅由可观测信号判定）：`premature_done`（主动发 `<done>` 且失败）、`budget_exhausted`（跑满动作块未完成）；
  - `plan_summary`：本局首轮 `<think>` 摘要（截断至 ≤ 60 token）+ 终局前最后一轮 `<think>` 摘要（≤ 40 token）；
  - `motor_summary`：纯可观测运动统计（总动作块数、左/右/双臂主导运动位移、夹爪闭合段数、末态进度自评）；
  - `prototype_stats`：合并相似条目（`cos > 0.90` 且同成败极性）为原型，记录 `(n_succ, n_fail, reliability=(n_succ+1)/(n_succ+n_fail+2), last_ep)`。
- **冲突修订（Outcome-Driven Revision）**：
  - 若某条被检索启用的 $\mathcal{M}^+$ 原型在当前局实际失败，立即令该原型 `n_fail += 1`（降低 `reliability`），并将本局失败记录写入 $\mathcal{M}^-$；
  - 若此前失败簇后续探索出成功轨迹，将其提升为高优先级 $\mathcal{M}^+$ 原型并绑定对应的失败反例标签。

### 2. 快环：原生 Full-Attention 跨局经验条件化（零每块重排延迟）
- 开局 `t = 0` 前从 $\mathcal{M}$ 检索：
  - 至多 **2 条高可靠成功原型**（按 `s(q, m) × reliability` 排序，阈值 `s ≥ 0.45`）；
  - 至多 **2 条对比失败警示**（按 `s(q, m)` 排序，阈值 `s ≥ 0.45`）。
- 组装为固定紧凑格式（`≤ 220 token`）的 **Cross-Episode Experience Prefix**，直接前置在任务指令上下文中（只在 `t = 0` 预填一次，自动常驻 Ora 8 层 Full-Attention KV，24 层 GDN 从零干净启动，后续 30 Hz 动作流**零额外采样/重排延迟**）。
- 前缀中显式标注匹配度档位（`high / medium`）与失败警示（如 `AVOID premature <done>`、`failed opening plan`），并在训练期加入 **15% 空经验 Dropout**，防止模型过度依赖或被低相关经验误导。

### 3. 慢环：自生成对比经验巩固 + 分通道防漂移 + 抗遗忘回放
- **在线探索收获（每个训练流任务 `T_i`）**：
  - 使用 5 卡 15 路并发对当前任务 `T_i` 采集探索轨迹（例如每个任务跑 **40 个互不重复训练种子 × 2 路探索** = 80 局，探索采样 `action_T=0.35, text_T=0.70`，同时记录完整可微训练所需的 `turn-*.pt` 或内存/临时缓冲区数据，训完即覆写清理以免堆盘）。
  - 实时将所有完成的成败局写入经验库 $\mathcal{M}$，使后半批探索就能直接受益于前半批积累的经验。
- **留一法动态构造条件化训练样本（关键防泄露）**：
  - 对每条收获的成功轨迹 $\tau^+$，检索**严格早于它/不含自身的** $(\mathcal{R}^+, \mathcal{R}^-)$ 拼成经验前缀（15% 概率置空）；
  - 仅用轻量 LoRA（`all_lm`, `r=16, α=32`，冻结 ViT 与 FSQ Action Codec）按整轮前向可微回放更新：
    $$\mathcal{L} = \underbrace{\sum_{c \in \{\text{think}, \text{done}, \text{action}\}} w_c \cdot \mathcal{L}_{\text{NLL}}^{(c)}(\tau^+ \mid \mathcal{R}^+, \mathcal{R}^-)}_{\text{分通道平衡的条件化正例巩固}} + \lambda_{\text{con}} \underbrace{\mathcal{L}_{\text{DPO/Contrast}}(\tau^+, \tau^- \mid \mathcal{R}^+, \mathcal{R}^-)}_{\text{针对失败首轮规划与误停的对比抑制}} + \sum_{c} \beta_c \cdot \mathcal{L}_{\text{KL}}^{(c)}(\pi_\theta \| \pi_{\text{base}})$$
  - **分通道平衡权重（解决 `followup-05-canary` 测出的 5.6–9.5× 漂移失衡）**：
    - 提高稀疏认知与终止通道相对权重（按每局 token 均值归一化，例如 `w_think = 1.0, w_done = 1.5, w_action = 0.5`），并对 `action` 与 `done` 施加更强 KL 锚定（`β_action = 0.05, β_done = 0.03, β_think = 0.01`），保护 30 Hz 运动原语不漂坏。
  - **失败对比项 $\mathcal{L}_{\text{con}}$（聚焦高信噪比决策点）**：
    - 重点作用于失败局的 **错误 `<done>` 路由决策** 与 **导致失败的首轮 `<think>` 规划**（配对同任务成功局 $\tau^+$，用隐式参考模型 $\pi_{\text{base}}$ 算标准 DPO 边界损失，避免暴力负梯度打崩语言分布）。
  - **抗遗忘经验回放（Replay）**：
    - 从第 2 个任务 `T2` 起，每个巩固批次强制混入 **25% 历史已学任务的 $\mathcal{M}^+$ 成功轨迹**（同样动态拼留一法经验前缀），维持旧任务与通用能力稳定。

---

## 四、5 臂严格对照实验矩阵（完全公平预算）

| 臂代号 | 推理期检索 $\mathcal{M}$ | 慢环 LoRA 巩固 | 失败库 $\mathcal{M}^-$ 与对比损失 | 历史任务回放 | 说明 |
|---|---|---|---|---|---|
| **`A0 FreshOra`** | ✗ | ✗ | ✗ | ✗ | 冻结原生基线 |
| **`A1 FrozenExp`** | ✓ ($\mathcal{M}^+,\mathcal{M}^-$) | ✗ | ✗ | ✗ | 无训练外挂经验前缀对照 |
| **`A2 OnlineRFT`** | ✗ | ✓ | ✗ | ✓ | **最强参数化基线**（同探索预算 + 回放，但无检索记忆） |
| **`A3 OursNoFail`** | ✓ ($\mathcal{M}^+$ only) | ✓ | ✗ | ✓ | 消融失败记忆与对比抑制 |
| **`A4 OursFull`** | ✓ ($\mathcal{M}^+,\mathcal{M}^-$) | ✓ | ✓ | ✓ | 完整 Fast–Slow Experiential Lifelong ROMA |

### 评测输出（全部自动汇总至 CSV + Markdown 报告）
1. **表 1（主表：顺序 6 任务流最终评测 + 护栏）**：5 臂在 `T1–T6`（各 20 未见种子 = 120 局）及 `G1–G2`（各 20 局 = 40 局）的最终成功率、相对 `A0` 增益、95% 配对区间与延迟开销。
2. **表 2（`6×6` Continual Learning 转移矩阵）**：`A2 / A3 / A4` 每学完一个任务 `T_k` 后在全部 `T1–T6` 上的成绩 → 严格计算 **Average Accuracy、Forward Transfer (FWT)、Backward Transfer (BWT / Forgetting)**。
3. **表 3（核心杀手锏：4 个留出未见任务的零梯度跨局曲线）**：冻结 `A2 / A3 / A4` 最终权重，在 `U1–U4` 上各自跑 3 条 10 局连续流（120 局/臂），汇报 `Ep 1`、`Ep 2–5`、`Ep 6–10` 曲线及 `A4 − A2`、`A4 − A1`、`A4 − A0` 配对差。
4. **表 4（机制与行为诊断）**：`v1` 早停误报率（`premature_done` 降幅）、平均单块推理延迟（验证零重排开销）、经验库原型数量/检索命中率/冲突修订次数与成功率相关性。

---

## 五、分阶段推进节奏（先快速跑通核心对比，再补齐完整消融）

1. **Stage 1（端到端闭环打通 + 核心三臂 `A0` vs `A2` vs `A4`）**：
   - 先完整实现 `exp_roma/` 架构、双粒度经验库、留一法条件化训练器与评测器，做单任务 2 步梯度/回放一致性快速自检后，直接全速跑完 `A0`、`A2 (OnlineRFT)`、`A4 (OursFull)` 在全部 12 个原生任务上的完整顺序流 + 留出未见任务评测。
   - **优先拿硬信号**：第一时间看清 `A4` 在标准基准上相对 `A0` 是否显著涨点（目标 ≥ +20 pp），以及在留出未见任务 `U1–U4` 上是否拉出超越 `A2` 的零梯度跨局爬坡曲线。
2. **Stage 2（补齐消融 `A1 FrozenExp` & `A3 OursNoFail` + 完整 5 臂统计报告）**：
   - 若 Stage 1 信号成立，立即补跑 `A1` 与 `A3` 形成完整 5 臂论文主表；若某机制未达预期（例如留出未见任务跨局斜率偏弱），直接基于 Stage 1 诊断日志定位改进点（如检索相似度、经验前缀格式、或引入快速轻量 Test-Time 步更新）再跑消融。
