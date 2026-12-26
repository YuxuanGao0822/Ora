# Wave 4+ 深度战略分析与下一阶段实验路线图（Persistent Experience Learning for ROMA）

- **日期**：2026-12-26（对应分支 `research/ora-bf16-baseline`，当前基线提交 `2a50bb5`）
- **最高准则**：全项目严格遵循 [PROJECT_RESEARCH_CHARTER.md](PROJECT_RESEARCH_CHARTER.md) —— **ROMA 范式优先的新颖性原则（凡未在 Real-Time Omni-Action Model 中落地验证的成熟方法，无论源自 LLM/VLM/VLA/WAM/RL，迁移至 ROMA 本身即具充分新颖性；绝不因狭隘 Novelty 要求否决有效方法，一切以闭环实证能力提升为准）**。
- **定位**：在 **Phase A（Arena A 同场景失败恢复 + H1 表征对决）** 正在 Amax 五卡全速运行的同时，从 2025–2026 前沿文献、已验证实证规律与潜在失败风险出发，预先锁定下一阶段（Phase A.2 / Phase B / Phase C）的**科学决策树、防坍缩算法预案与多任务/多局扩展路线**。

---

## 一、前沿定位：与 2025–2026 记忆 VLA / WAM / Agent 文献的本质边界

综合截至 2026 年底的代表性工作与我们迄今超过 3,090 局的实证结果，当前具身记忆研究明显分为三条线，而我们的核心护城河恰好位于三者的交叉空白处：

| 研究谱系 | 代表工作（2025–2026） | 核心解决的问题 | 尚未解决的缺口 |
|---|---|---|---|
| **单局记忆 VLA / WAM** | `LongContextVLA` (Qwen3.5-4B)、`SimpleMemVLA`、`MemoryVLA / ++`、`MemoryWAM`、`EvoMem-VLA`、`LaMem-VLA`、`MemBodied` | **Type 1 单局部分可观测**（杯下藏球、抽屉追踪、多阶段进度） | 几乎全部假设历史来自**同一局成功示范流**，未研究模型如何从**自身上一局的失败交互**中学习并在下一局修正底层动作 |
| **冻结推理期 ICL / 反思恢复** | `Zeva` (2608.30880)、`TouchICL` (2612.37035)、`ReCoVLA`、`FLARE` | 不改主干权重，通过外部经验检索、技能库或外部 VLM 指导恢复 | 我们 10 波冻结实验已证伪其在 30 Hz 自回归 FSQ ROMA 上的上限：文本 ICL（`-10.75 pp` / V2.1 `+5 pp, p=0.388` 不敌固定建议）、视频 KV-Only（`37.5% vs 37.5%`）、EMV-Fold 检出 `86.7%` 失败但冻结电机仅救回 `15.4%`。**消除跨局干扰 ≠ 学会利用跨局经验** |
| **混合线性-全注意力架构记忆机理** | `Gated DeltaNet`、`Gated DeltaNet-2` (2026)、`Kimi Linear / KDA`、`Qwen3-Next` | 解决纯线性/递归态“白板覆盖（latent memory interference）”与 KV 膨胀矛盾 | 尚未在 30 Hz 连续视觉-动作流中系统研究**跨局记忆如何穿过 24 GDN + 8 Full-Attn 混合层并驱动离散 FSQ 动作** |

### 我们已实测捕获的两条 ROMA 原生机理证据（`verify_w411_final.json`）
1. **926× 混合骨干梯度非对称性**：`K=32` 潜记忆经完整 32 层预填后，纯 FSQ 动作损失在开局窗口经 **24 层 GDN 递归态的梯度（`7.2927`）比经 8 层 Full-Attn KV（`0.00787`）强 926 倍**；而在晚段窗口（turns `12..15`），8 层 Full-Attn KV 作为无损检索锚点把非零梯度回传至全部 `78/78` 编码器参数（`0.3243`）。
2. **原始视频预填的 GDN 态冲击（Whiteboard Overwrite）**：未训练前，将 `16` 帧全保真原始视频 + `16` 组 FSQ 动作（`966` token）直接送过 24 层 GDN 会把 `act_nll` 从 `0.8435`（`Latent K=32`，49 tok）推高至 **`1.2695`（`+0.426` nats）**。

> **核心论文命题**：我们不是“又给 VLA 接了一个 Memory Bank”，而是在研究**混合递归-注意力全模态动作模型（ROMA）如何突破跨局记忆的“递归态冲击—策略利用”矛盾，实现可训练的跨局失败到动作修正（Cross-Episode Failure-to-Adaptation）**。

---

## 二、对当前 Phase A 的最严厉压力测试：最大隐患是什么？

站在严格审稿人立场，当前正在运行的 Phase A（`MC-FBC` 在 25 对 Train 同场景 `Fail → Win` 上做标准次词元交叉熵）面临**头号结构性风险——“记忆忽略 / 捷径坍缩（Memory Ignorance / Shortcut Collapse）”**：

- **机理（源自 `Causal Confusion` / `Copycat Problem` / `HAMLET` ICLR 2026）**：
  - 标准 `MC-FBC` 仅最小化 $-\log \pi_\theta(a^{\text{win}} \mid o, m_{\text{fail}})$；
  - `All-Attention LoRA` 拥有 `18.11M` 参数而训练集仅有 `25` 个场景，优化器最省力的路径是**忽略 $m_{\text{fail}}$**（把 `out_scale` 压小或淡化对记忆 KV 的注意力），仅靠当前画面 $o$ 拟合这 25 条 `sweep_scraps` 胜局的边际动作分布。
  - 一旦发生记忆忽略，就会出现典型假阳性：**Attempt 1 成功率因 BC 拟合而上升，但 Attempt 2 上 `FailMem ≈ Empty ≈ RandFail`（条件恢复增益 $\Delta SR_{\text{recovery}} \approx 0$）**。
- **提前预警探针（无需等到全部 Arena A 结束即可从训练日志捕获）**：
  - 紧盯每个 Epoch 的验证集配对指标 `u_fail_vs_empty` 与 `u_fail_vs_rand_fail`（已在 `2a50bb5` 修复为同子集严格配对）：
    - **健康利用信号**：`u_fail_vs_empty > 0` 且 `u_fail_vs_rand_fail > 0` 随 Epoch 稳步拉大；
    - **记忆忽略指纹**：`empty_act` 明显下降，但 `u_fail_vs_empty ≤ 0` 或 `u_fail_vs_rand_fail ≤ 0`。

---

## 三、Phase A 之后的四分支科学决策树（48–72 小时不间断执行预案）

严守原则：**Phase A 跑完 Arena A（未见 Dev 20 种子确定性闭环重测）前不扩 scope**；一旦 Arena A 出具 4 臂（`Memless-Fail / Raw-Fail / Latent-Fail / Rand-Latent-Fail` + `Base`）实测结果，严格按以下四个互斥分支执行下一步：

### 分支 1：Memory 成立且 `Latent-Fail > Raw-Fail > Memless-Fail`（且 `FailMem > Empty` & `RandFail`）
- **科学结论**：紧凑动作-结果潜表征（`49` tok）在混合 GDN+Attn 骨干上同时优于无记忆微调和原始多模态预填。
- **下一步（Phase B1：多任务横向扩展 + 多局容量标度律）**：
  1. **多任务未修改 `abc_crank` 扩展（全部原生 768 块预算，兼顾几何/工具/拓扑三类操作）**：
     - `sweep_away_paper_scraps_from_table`（工具扫除多体接触，基准 ~45–50%）
     - `load_plates_into_dish_rack`（刚体精确插槽与释放姿态，基准 ~40%）
     - `hang_mug_on_mug_rack`（低胜率杯柄-挂钩拓扑对准，基准 ~15–25%）
     - `pouring` 或 `grab_specific_object_from_clutter`（第 4 任务，同时用于**跨任务零样本迁移 Arena B**）
  2. **多局累积标度律（$M \in \{1, 2, 4, 8\}$ 条历史经验）**：
     - 对比 `Latent`（`32M` tok）与 `Raw-Full`（`966M` tok → $M=8$ 达 `7,728` tok）随经验条数增长的**成功率、GDN 态漂移与开局 Prefill 延迟（ms）**，把 H1 升级为可发表的 **Hybrid ROMA 记忆容量-效率帕累托前沿**。

### 分支 2：Memory 成立但 `Raw-Fail ≥ Latent-Fail > Memless-Fail`（$M=1$ 时原始流占优）
- **科学判断**：绝不为了“推销 Latent 压缩器”而掩盖结果；首先检验 $M=1$ 胜出是否来自空间细节分辨率，以及在 $M=2, 4, 8$ 多局累积时 `Raw-Full` 是否因 GDN 溢出或延迟失控而反转。
- **下一步（Phase B2）**：
  1. 运行 $M \in \{1, 2, 4\}$ 标度对照；
  2. 诊断 Latent 信息瓶颈（当前顶视仅 `2×2` 四格池化 → 消融升级为 `4×4` 空间网格或 `K=64`）；
  3. 若在多局与实时预算约束下 `Raw-Full` 依然全面领先，则坦然采纳该科学发现（呼应 `SimpleMemVLA`），把方法主贡献转向 **ROMA 原生流反事实经验学习 + 混合层选择性路由**。

### 分支 3：出现“记忆忽略”（Attempt 1 上升，但 Attempt 2 上 `FailMem ≈ Empty`）
- **科学诊断**：`MC-FBC` 纯正样本似然未惩罚复现失败动作 $a^{\text{fail}}$，导致策略无视 $m_{\text{fail}}$。
- **下一步（Phase A.2：零新增模块的反事实偏好训练 `CF-DPO` — 复用现有 25 对同场景数据，零额外采集成本！）**：
  1. **20 分钟零训练诊断（Counterfactual Memory Guidance / CFG）**：在现有 `w411_latent_fail` / `w411_raw_fail` 上对 Attempt 2 测试 `logits_guided = logits(m_fail) + α · (logits(m_fail) - logits(empty))`，直接判断表征中是否已存在被先验淹没的因果转向信号；
  2. **跨局反事实偏好目标（Cross-Episode CF-DPO + Memory-Contrastive Margin）**：
     $$\mathcal{L}_{\text{CF-Mem}} = \mathcal{L}_{\text{MC-FBC}}(\tau^+ \mid m_{\text{fail}}) + \lambda_{\text{dpo}}\,\mathcal{L}_{\text{DPO}}\!\left(\tau^+ \succ \tau^- \;\middle|\; o,\, m_{\text{fail}}\right) + \lambda_{\text{ct}}\,\max\!\Big(0,\; \gamma - \big[\log \pi_\theta(\tau^+ \mid m_{\text{fail}}) - \log \pi_\theta(\tau^+ \mid m_{\text{rand}})\big]\Big)$$
     - **核心原理**：在 bit-for-bit 完全相同的初始场景 $o_0$ 上，只有读懂 $m_{\text{fail}}$ 里“刚刚哪组动作 $\tau^-$ 失败了”，模型才可能把概率质量从 $\tau^-$ 推向 $\tau^+$，从而在数学上封死“忽略记忆”的捷径；配合 `20%` 空记忆 Dropout 保证 Attempt 1 零退化。

### 分支 4：训练后仍出现负迁移（Memory 臂 < `Memless-Fail`）
- **科学诊断**：排查两个根因——(a) 单任务 `25` 局严重过拟合；(b) 24 层 GDN 递归态持续受跨局记忆干扰（与 GPU 1/3/4 正在跑的 `KV-Only + GDN Reset` 对比即可立判）。
- **下一步（Phase A.2b）**：
  1. 扩充多任务训练对至 `150–200` 对（`sweep_scraps + load_plates + hang_mug + pouring`）消除小样本过拟合；
  2. 引入**零初始化残差记忆门控（Zero-Init Residual Memory Gate）**或验证 **8-Layer KV-Only + All-Attn/Full-Attn LoRA** 是否比全 32 层更稳定。

---

## 四、Phase C 终局防线（仅在 Phase A/B 验证跨局因果收益后启动）

当 Phase A/B 稳固拿到显著的闭环跨局增益后，补齐三组顶会级核心实验即可构成完整论文防线：
1. **真正终身在线流（Arena B — 20 局顺序在线积累）**：经验库从 `|B| = 0` 空库启动，逐局自动写入自身轨迹，绘制 **累计成功率 & 单位成功率成本 vs 交互局数 `t = 1..20`** 的持续上升曲线（对照平坦的 `Memless`）。
2. **去除 Oracle 标签依赖（与 Wave 3.1 闭环合龙）**：对比 `abc_oracle_terminal` 与已验证的 **`16 KB Layer-31 Outcome Verifier`（AUROC 0.9305）** 作为自主经验标注器，量化 100% 无外部裁判闭环下的收益留存率。
3. **混合 ROMA 机理消融总表**：
   - `24 GDN + 8 KV 全流` vs `8 KV-Only (GDN Reset)`；
   - `All-Attention LoRA (18.11M)` vs `Full-Attn LoRA (3.93M)`（复用当前 GPU 1/3/4 vs 5/6 数据）；
   - 经验模态消融：`完整 Action-Outcome (Vis+FSQ+Proprio+Delta+CoT)` vs `仅视频` vs `仅文本`。

---

## 五、Antigravity + Codex 协同与五卡不间断执行机制

1. **当前五卡值守（Antigravity 全自动 24h 整点巡检 `task-2402`）**：
   - GPU `1/3/4` 完成 Stage 4.1 KV-Only 基线、GPU `5` 完成 `pilot_memless_all_lm` 后，**零闲置立刻补齐** `w411_memless_fail`、`w411_rand_latent_fail`、`w411_raw_matched_fail`；
   - GPU `6` 已串联 `w411_latent_fail → w411_raw_fail`；
   - 全部 Phase A 模型落盘后自动切入 20 种子未见 Dev **Arena A 真实同场景重测闭环评测**并产出 `WAVE4_1_1_ARENA_A_RESULTS.md`。
2. **与 Codex（线程 `01a2a1fb-ff82-7240-87b5-eb111e7234b0`）的分工衔接**：
   - 当前尊重你正在进行的 GPT + Codex 广泛调研，不抢占本地 Codex 会话；
   - 一旦你的综合调研报告落地或 Phase A 首批闭环数据产出，即刻融合你的调研结论与上述四分支决策树，由 Antigravity 持续通过 `codex exec resume` 派发明确、高杠杆的 Phase A.2 / Phase B 实验开发与批跑任务，双线并行、全程保证 Amax 五卡零空转。
