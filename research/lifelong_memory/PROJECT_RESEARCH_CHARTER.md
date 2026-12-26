# Project Research Charter — Persistent Experience Learning for Real-Time Omni-Action Models (ROMA)

*(Project-wide canonical guidelines locked by PI on 2026-12-26 CST, extending the repository-root [AGENTS.md](../../AGENTS.md). Supersedes the historical Wave-1 frozen-only `RESEARCH_DIRECTION_CHARTER.md`. Applies to all collaborators and coding/research agents including Antigravity, Codex, and GPT.)*

---

## 一、核心研究准则（贯穿整个项目与全部实验）

### 准则 1：ROMA 范式优先的新颖性原则（禁止被狭隘 Novelty 标准束缚）
- **核心规定**：只要某个方法、表示、架构组件、训练目标或记忆机制**尚未在 Real-Time Omni-Action Model（ROMA：单一自回归 Token Stream 交织视觉-文本推理与 30 Hz 离散动作流、混合递归-注意力连续状态）中被验证与落地**，即便它在 LLM、VLM、传统 VLA、World Action Model（WAM）或经典 RL/持续学习中已经出现过，**将其迁移、改造并验证于 ROMA 范式本身就具备充分的研究新颖性（Novelty）**。
- **反模式禁令**：
  - **严禁**因为“VLA / WAM / LLM 里已经有人做过类似思路”而否决、搁置或强行绕开已经被证明有效的方法；
  - **严禁**为了制造表面上“从零发明”的 Novelty 而堆砌脆弱、未经验证的复杂组件；
  - 传统范式中的成熟方法搬到 ROMA 上从来不是即插即用（涉及 24L GDN 递归态、8L Full-Attn KV、FSQ 离散动作流与 167 ms 实时约束的深度耦合）；**把有效方法成功适配到 ROMA 并揭示其特有的机理、失效模式与能力跃迁，就是高质量的研究贡献**。

### 准则 2：能力提升与闭环涨点优先（手段不设人为禁区）
- 项目的第一判据是：**能否在未修改官方基准上产生可复现、可测量的闭环操作能力提升**（如失败恢复率、任务成功率、多局持续学习曲线或操作效率）。
- 训练与架构手段一律由科学假设和实证结果决定，不设教条限制：
  - 允许并鼓励综合运用已验证机制：冻结推理 ICL、LoRA / 全参微调、Filtered BC (`MC-FBC`)、反事实偏好学习（`DPO` / 对比损失）、在线/离线 RL、Latent Memory Encoder（Q-Former/Perceiver 等）、原生多模态视频/文本预填、残差门控、混合层路由、自校验器（Verifier）、测试时引导（CFG / TTT）等；
  - 凡是被实证证明已触及天花板的旧路线（例如前 10 波 ~3,090 局已证伪的纯冻结推理期注入），果断封存并记录为对照基线，不再原地打转。

### 准则 3：放宽方法来源门槛，严守实验验证纪律
放宽对“组件必须原创”的限制，**绝不等于**放松实验科学性。任何迁移或组合方法进入主结果前必须满足：
1. **严格隔离与零泄漏**：环境种子严格按 `Train / Val / Dev / Final Test` 互斥划分，禁止同场景跨集合泄漏，禁止使用仿真器特权状态作为策略输入；
2. **严格对齐对照**：至少包含同数据、同参数量、同训练步数的 `Memless`（无记忆）与 `Random/Mismatched Memory`（错配记忆）对照；
3. **闭环物理验证为唯一金标准**：离线 Action NLL 仅作诊断探针，不作为涨点依据；最终结论必须由未见种子闭环仿真（如 Arena A 确定性同场景失败重测 / Arena B 在线持续流）决定；
4. **诚实记录全部正负结果**：真实报告负迁移、过拟合、记忆忽略（Memory Ignorance）与适配代价；发现“某成熟 VLA 方法直接搬到 ROMA 会因 GDN 递归态而失效以及如何修复”本身就是极具价值的研究发现。

---

## 二、当前研究主线与阶段边界

- **主线定位**：**Persistent Experience Learning for Real-Time Omni-Action Models**（基座 `Ora-BF16` / Qwen3.5-9B `24 GDN + 8 Full-Attn` / 原生未修改 `abc_crank` 基准）。
- **核心科学问题**：
  > Can an autoregressive Real-Time Omni-Action Model learn to exploit action-grounded experiences from previous episodes to improve its future manipulation performance?
- **阶段推进节奏（先立住核心闭环，再横向扩展）**：
  - **Phase A（当前运行中）**：`sweep_away_paper_scraps_from_table` 严格配对 4 臂（`Memless-Fail` / `Raw-Full-Fail` / `Latent-Fail` / `Rand-Latent-Fail` + `Raw-Matched-Fail`）训练 + **Arena A 真实同场景失败重测闭环评测**。
  - **Phase A.2 / Phase B / Phase C**：依据 Phase A 闭环实证沿 [STRATEGIC_ROADMAP_WAVE4_NEXT.md](STRATEGIC_ROADMAP_WAVE4_NEXT.md) 四分支决策树推进（优先考虑反事实偏好 `CF-DPO`、多任务 `abc_crank` 扩展、多局容量标度律 $M=1..8$、在线终身流与自校验闭环），随时吸纳外部广域调研中的一切高胜算成熟方法。

---

## 三、关联文档索引
- 技术规格与代码契约：[WAVE4_TECH_SPEC.md](WAVE4_TECH_SPEC.md)
- 战略分析与四分支实验路线图：[STRATEGIC_ROADMAP_WAVE4_NEXT.md](STRATEGIC_ROADMAP_WAVE4_NEXT.md)
- 实时五卡值守日志：[AUTONOMOUS_30H_LOG.md](AUTONOMOUS_30H_LOG.md)
- 历史 Wave 1 冻结基线宪章（已归档）：[RESEARCH_DIRECTION_CHARTER.md](RESEARCH_DIRECTION_CHARTER.md)
