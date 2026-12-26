> **[SUPERSEDED · 历史归档]** 本文件仅记录 2026-12-24 Wave 1 纯冻结推理期 ICL 阶段的早期宪章（已随 Wave 1–3 共 10 波 ~3,090 局实验收官）。
> **当前全项目最高准则与最新研究主线请一律以 [PROJECT_RESEARCH_CHARTER.md](PROJECT_RESEARCH_CHARTER.md) 为准**（明确确立“ROMA 范式优先的新颖性准则：不限制借鉴其他范式成熟方法，以实证闭环能力提升为核心，不设训练禁区”）。

# Research Direction: Experience-driven Lifelong Memory for Omni-Action Models (Historical Wave-1 Archive)

*(Canonical Charter locked by user on 2026-12-24 15:28 CST)*

## 1. 研究方向与核心定位

### 1.1 Research Topic
**Experience-driven Lifelong Memory for Omni-Action Models**

核心研究问题：
> Can a real-time Omni-Action Model continuously accumulate its own interaction experiences, retrieve relevant knowledge across independent episodes, and leverage these experiences through its native reasoning process to improve future physical actions?

### 1.2 核心方法
**Persistent Experience Bank + Experience Retrieval + CoT Injection + Native Ora Execution**

$$\text{Experience Bank} \rightarrow \text{Retrieval} \rightarrow \text{CoT Injection} \rightarrow \text{Native Motor Generation} \rightarrow \text{Experience Update}$$

---

## 2. 主要参考工作（借鉴思想，不照搬复杂组件）
- **Zeva** (`arXiv:2608.30880`): 借鉴 Action-Outcome 经验表示、相关经验检索、In-Context Policy Injection；**不照搬** CTE、GRU Memory、Dual-timescale Causal Memory、Causal Prompt Encoder。
- **TouchICL** (`arXiv:2612.37035v1`): 借鉴 Experience / Skill Library、Applicability、Experience Evolution（第一版先 Append-only）；**不照搬** 触觉分割、剪切力接触检测、高频触觉中断、触觉恢复控制器、Coarse/Fine Action Chunk Scheduling。

---

## 3. 四模块极简架构（Frozen Ora-BF16，零训练）
1. **Persistent Experience Bank**：结构化 Experience Card（`experience_id`, `task`, `stage`, `outcome_type`, `situation`, `action`, `observed_outcome`, `lesson`, `applicability`, `source_episode`），约 80–150 Tokens，每局 1–3 条，严禁编造结果或读取仿真器特权状态。
2. **Experience Writer**：Episode 结束总结可观测经验（Tier 1 仅失败 / Tier 2 正负混合 / Tier 3 仅成功），不训练 Writer。
3. **Experience Retriever**：Episode 开始时按 Task ID 过滤 + 文本/视觉嵌入相似度检索 Top-3，不训练 Retriever。
4. **CoT Experience Injector**：在 Ora 第一次 CoT 生成前注入经验，让 Ora 自主决定采纳、结合或忽略，再经原生 FSQ Motor Stream 执行；每局边界重置 24L GDN 与 8L Full-Attention KV。

---

## 4. 固定基准与三档 9 任务（原生 `abc_crank`，零改动）
- **Tier 1 (Learning from Failure, Failure-only)**: `set_up_chess_pieces_on_board` (0%), `hang_mug_on_mug_rack` (5%), `multi_drawer_search` (15%)
- **Tier 2 (Positive + Negative)**: `sweep_away_paper_scraps_from_table` (35%), `load_plates_into_dish_rack` (40%), `sort_nuts_and_bolts` (75%)
- **Tier 3 (Learning from Success, Efficiency + Non-inferiority)**: `turn_mug_right_side_up` (90%), `inhand_transfer_item_to_other_side` (95%), `put_plastic_bottles_in_bin` (100%)

---

## 5. 四臂对照与明确边界
- **四臂**：`B0 Original Ora`、`B1 Generic Advice`、`B2 Random Experience`、`B3 Retrieved Experience`（匹配 token budget、经验条数与结果类别）。
- **两阶段**：先 Frozen Support → Query（20+20 严格隔离种子），再 Online Lifelong Stream（独立未见种子，测 Performance vs. Episode Index）。
- **严格不做**：CTE、GRU、Dual-timescale Memory、Outcome Predictor、Action Chunk Critic、FSQ Reranking、Memory Adapter、LoRA/GRPO、RSI Improver、新仿真任务或外部 Benchmark 切换。
- **科研纪律**：不提前增加复杂模块，也不预设实验一定成功，如实报告全部正负结果。
