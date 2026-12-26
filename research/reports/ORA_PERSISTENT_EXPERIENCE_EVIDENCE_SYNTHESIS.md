# Ora Persistent Experience Learning：现有实验、代码与外部证据综合诊断报告

- **编制日期**：2026-12-26 CST（对应仓库分支 `research/ora-bf16-baseline`）
- **合并基准**：
  - **外部调研冻结版**：提交 `801b077`（[主报告 16 章](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [技术迁移矩阵](MEMORY_TRANSFER_MATRIX.md) · [架构比较矩阵](MEMORY_ARCHITECTURE_MATRIX.md) · [调研审计记录](MEMORY_SURVEY_AUDIT.md)）
  - **全项目研究约定**：[AGENTS.md](../../AGENTS.md) · [PROJECT_RESEARCH_CHARTER.md](../lifelong_memory/PROJECT_RESEARCH_CHARTER.md)
  - **内部实验与代码状态**：Wave 1–3 全量封账审计报告（共 10 波、~3,090 次受控运行） + Wave 4.0/4.1/4.1.1 实现与 6 项强制验收门（[wave4_1_1.py](../lifelong_memory/wave4_mem/wave4_1_1.py) · [eval_arena_a.py](../lifelong_memory/wave4_mem/eval_arena_a.py) · [WAVE4_TECH_SPEC.md](../lifelong_memory/WAVE4_TECH_SPEC.md)）
- **写作纪律（三栏证据硬隔离）**：本报告严格区分 **(A) 已封账并完成内部审计的实测事实**、**(B) 当前 Amax 五卡运行中的 Pilot（未结案、不可当结论）** 与 **(C) 外部冻结调研（静态代码审阅 + 论文作者报告，无独立复现）**。在当前 Phase A 闭环验证结案前，**不新增记忆模块，不启动新的大规模架构扩张**。

---

## 一、核心科学问题总表（外部文献 × 内部实测 × 竞争性解释）

下表将合作者提出的 6 个核心问题及 1 项 ROMA 混合骨干机理问题放在同一张证据地图上，作为后续一切研究决策的唯一基准表。

| # | 科学问题 | 外部公开文献证据（冻结版 `801b077`） | 我们自己的实测与代码证据（明确区分封账 / 运行中） | 综合诊断 | 负责裁决的下一步单一实验 |
|---|---|---|---|---|---|
| **Q1** | **冻结模型能否稳定利用跨局经验？** | `IOM`（实机瓶盖 `0.90 vs 0.80`, `n=10`, 依赖实例识别）与 `Retrieve-then-Steer`（LIBERO-10 `94.4% vs 92.4%`, 连续采样器 + 成功筛选）在受限协议有正例；但 `Beyond Success Rate` (2026) 报告跨回合读库 `90.5% vs 90.5%` 零增益，且**无统一 AR 实时控制下稳定跨局改善的直接证据**（[主报告 §1 / §12.5](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#summary)） | **【已封账 · 10 波 ~3,090 次运行】**：<br>• `ICL V1`（93 配对）：`B3 26.9% vs B0 37.6%`（`−10.75 pp`, 95% CI `[−20.88, −1.03]`）<br>• `Step 2`（180 局）：`C2 41.7% vs C0 45.0%`（`−3.33 pp, p=.797`）<br>• `Step 4`（60 局原生视频）：`D2 20% vs D0 35%`（`−15.0 pp`）<br>• `ICL V2.1`（400 局）：`B3_always 60.0% vs B0 55.0%`（`+5.0 pp, p=.388`），不敌固定通用建议 `B1 61.25%`；仅 `sweep_scraps` 显露局部信号（`65% vs 40%`, `n=20, p=.180`）<br>• `Wave 2`（160 局 KV-Only）：`M2 37.5% vs M0 37.5%`（`n=40, p=1.000`）<br>• `Wave 3.2 EMV-Fold`（240 局）：`E1 65.0% / E2 66.7% vs E0 70.0%`；`hang_mug` 精准捕获 `13/15 (86.7%)` 失败，但冻结动作策略仅救回 `2/13 (15.4%)` | **已有定论（存在硬天花板）**：在冻结 `Ora-BF16` 上，修好文本呈现或解耦视频干扰可消除负迁移，但无法稳定跨越 `+0 ~ +5 pp` 上限；**冻结策略线正式封账，不再继续投入** | 无需再测冻结推理；保留 `Base` 作为可训练对比下界 |
| **Q2** | **混合 Backbone (`24 GDN + 8 Full-Attn`) 如何管理跨局历史与状态生命周期？** | [主报告 §11.3–11.5](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora) 静态审查 Ora 公开 TRT-LLM 代码指出：`evict=True` 仅撤去全注意力 KV，**24 层 GDN 递归与卷积态仍保留已处理输入的影响**；`LongContextVLA` 通过双状态回滚处理临时后缀，`SimpleMemVLA` 用时间戳前缀重建；[§7.2](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#neural) 从线性关联方程解释非正交键覆写（latent memory interference） | **【已封账实证 + 代码验收】**：<br>• `Wave 2` 在 Step 4 原种子 `2100..2109` 闭环复核：`evict=True` 仅留 GDN 的 `D2` 掉至 `20%`，清零 24 层 GDN 仅留 8 层 KV 的 `M2` 恢复至 `45%`（同种子 `+25.0 pp`），直接实证 GDN 跨局串扰；<br>• `verify_w411_final.json`（GPU 6 实测）发现训练态两项关键量化机理：(1) `K=32` 潜记忆经全 32 层时，纯 FSQ 动作损失在 Window 0 经 **24 GDN 态的梯度（`7.2927`）比经 8 Full-Attn KV（`0.00787`）强 926×**，晚窗（turns `12..15`）8-KV 将非零梯度传回全部 `78/78` 编码器参数（`0.3243`）；(2) 未训练前 16 帧原始视频+FSQ（`966` tok）过 24 GDN 使 `act_nll` 飙升至 **`1.2695`**（`Latent 49 tok` 为 `0.8435`，完整 10 局 Val `epoch0_init` 扰动仅 `+0.0043` vs KV-Only `+0.0321`） | **工程通路与静态机理已明晰；但“全 32 层 GDN+KV”vs“清 GDN 仅留 8 KV”在训练后的净效用尚未分出胜负** | 对比运行中的 GPU `1/3/4`（8-KV + GDN=0, `3.93M`）与 GPU `6`（全 32 层 GDN+KV, `18.11M`），并在 Phase A 闭环核验 |
| **Q3** | **如何表示有价值的机器人跨局动作-结果经验？** | `EvoMem-VLA`（条件视觉变化码）、`Mem4Act`（512 槽多粒度）、`SimpleMemVLA`（原生时间戳视频）、`CoMEM / VisMem`（连续潜向量）、`SKIM`（原图+文+动作反馈，实码 `ρ_M=1` 全取）各有支持条件；**不可预先断言 Latent 一定优于 Raw 或文本**（[主报告 §1 / §10.1 / §12.3](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#implications)） | **【代码与验收门已完成；训练进行中】**：<br>• `wave4_1_1.py` (`2a50bb5`) 实现严格信息等价的双候选：`Latent-Fail`（`RichLatentMemoryFormer 13.07M`, `16` 个精确单块转移 `[6视角ViT + 视觉差 + 5槽FSQ + 分位数本体及差 + 4D元信息] + 3段CoT + 任务嵌入 → K=32`, 总长 `49` tok）vs `Raw-Full-Fail`（同 16 帧 `(320,192)` 视频 `480` tok + 全部 16 组 FSQ `80` tok + 本体位移摘要 + 任务/CoT，总长 `966` tok）+ `Raw-Matched-Fail`（`6` 帧 / `144` tok）；<br>• 6/6 验收门全部 PASS（含 `.train()` 确定性重挂接 `L_inf = 0.0`、合法 4096-FSQ `top1 = 5/5, max_kl < 0.002`） | **核心未知（H1 表示竞争）**：压缩潜槽（低 GDN 冲击、易扩展多局）与原生多模态前缀（高空间保真、高初始冲击）在训练后的闭环表现尚未实测 | **Phase A 严格对齐 4 臂训练 + Arena A 闭环对决**：`Raw-Full` vs `Raw-Matched` vs `Latent K=32` vs `Rand-Latent` vs `Memless` |
| **Q4** | **如何训练模型真正学会利用记忆（而非忽略记忆走 BC 捷径）？** | `RIME`（ACT+WRITE 未来窗口回报，公开库为文章站、训练器未核实）、`Mem4Act`（先形成后控制两阶段）、`GMP`（留出动作误差比训读门，属同回合多次试探）、`VisMem`（增益+反事实项，公开链有代码缺口）；**在统一自回归 ROMA 中如何避免训练后的“记忆忽略 / Copycat 捷径”尚无成熟实证模板** | **【运行中 Pilot，尚无结论】**：<br>• 当前 GPU `1/3/4/5/6` 均采用 `MC-FBC`（基于官方终局成功标签的过滤行为克隆 + 确定性 Hybrid Truncated BPTT）；<br>• 已知头号风险：在仅 `25` 对 Train `Fail→Win` 轨迹上用 `18.11M` LoRA 做纯正样本 NLL，模型可能忽略 $m_{\text{fail}}$ 仅拟合当前画面 $o$（须通过每 Epoch Val 的严格配对 `u_fail_vs_empty` 与 `u_fail_vs_rand_fail` 监控） | **核心未知**：纯 `MC-FBC` 是否足以在 ROMA 产生强记忆利用，还是必须升级为反事实偏好目标（如 `CF-DPO + Memory-Contrastive Margin`） | 优先由当前 `w411_latent_fail / w411_raw_fail` 的 Epoch 1–4 Val 指标 + Arena A 判定；若出现记忆忽略，立刻切入 **Phase A.2 `CF-DPO`**（复用现有 25 对，零新架构） |
| **Q5** | **如何证明记忆真正改善了实际物理动作（区分敏感性、参数能力与外部记忆效用）？** | [主报告 §12.5](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#implications) 明确区分离线动作 NLL、策略参数提升（$J_{1,0}-J_{0,0}$）与外部记忆净效用（$J_{1,1}-J_{1,0}$），并用 `Beyond Success Rate` (2026) 的训练插件 `−8.2 pp` 反例警示不能以离线指标代证闭环效用 | **【评测代码已就绪并通过 `STATION` 导入验证；尚未执行闭环评测】**：<br>• `eval_arena_a.py` (`2a50bb5`) 在 `20` 个未见 Dev 种子（`2200..2212, 2214..2220`，另留存未动 Final Test `2400..2419`）上采用严格确定性解码（`temp=0.0, top_k=1, adaptive_action_temperature=False`），对每局 Attempt 1 失败强制校验 `initial_image_sha256` 与 `20D initial_state` 逐位一致后重测同权重 `Attempt 2-Empty` / `Attempt 2-FailMem` / `Attempt 2-RandFail`，完整拆出 $J_{0,0}, J_{1,0}, J_{1,1}, J_{1,\text{rand}}$ | **核心未知（最高优先级验收关）**：目前尚无任何一组经过严格同权重、同初态重置的闭环跨试次恢复实测数据 | 全部 Phase A 权重收敛后，立即在未见 Dev 20 种子上顺序跑完 `eval_arena_a.py`，作为唯一裁决证据 |
| **Q6** | **如何实现不依赖 Oracle 裁判的自主写入与跨局经验质量判定？** | `ReflexMem`（验证后提交）、`RIME / SkillRise`（未来回报信用分配）、`MemCon`（记忆管理动作）指出：若裁判与写者共享误判，错误记忆会自我强化（[主报告 §12.3](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#implications)） | **【已封账局部基础 + 明确失败边界】**：<br>• `Wave 3.1` 证明冻结第 31 层隐态的 `16 KB` 线性头在 9 任务末帧达到 **OOF AUROC `0.9305`**（`hang_mug 0.9780`、`sweep_scraps 1.0000`），证实表征—读出断层；<br>• 但 `Wave 3.2` 闭环暴露**末帧拟合判别器在中局静止态发生严重偏移**（`turn_mug` `19/19` 真胜局 100% 误报），且 `load_plates` 小样本仅 `0.40`；<br>• 因此 Phase A 明确标注 `outcome_source = "abc_oracle_terminal"`，严禁把 Verifier 混入离线训练标签 | **明确延后至 Phase C**：先用干净终局标签验证模型“能不能用好记忆”，再把自主 Verifier / Learned Writer 接回闭环做消融对照 | Phase A 确认闭环跨局增益后再启动（不与当前阶段混淆） |
| **Q7** | **如何实现多任务/多局持续策略演进与防遗忘？** | `PHASER`（重放 + LoRA）、`CLEAR / EWC / LwF`（参数持续学习）、`Titans / TTT`（快权重在线更新）均强调区分外部记忆增量、参数演进与旧技能遗忘（[迁移矩阵 §3](MEMORY_TRANSFER_MATRIX.md#continual)） | **【现阶段尚未实验】**：当前仅覆盖单任务 `sweep_scraps`（120 局采集、`25` 对 Train `Fail→Win`、`M=1` 条记忆） | **明确延后至 Phase B/C**：在单任务 $M=1$ 同场景恢复跑通之前，不提前上在线 RL、快权重或复杂记忆控制器 | Phase A 过关后，按 [战略路线图](../lifelong_memory/STRATEGIC_ROADMAP_WAVE4_NEXT.md) 扩展至 4 任务 `abc_crank` + $M \in \{1,2,4,8\}$ 标度与 20 局在线流 |

---

## 二、已封账实测档案全览（Wave 1–3 + Wave 4.0，已审计，不再重复）

全部 10 轮冻结策略实验与 Wave 4.0 数据采集已完整归档，原始数据、代码提交 SHA 与统计明细均可追溯：

| 阶段 / 波次 | 代码 SHA / 报告 | 任务与规模 | 核心实测结果（主口径：官方终局成功率） | 封账结论 |
|---|---|---|---|---|
| **Wave 1 · ICL V1** | `8e7c035` / [ICL_V1_RESULTS.md](../lifelong_memory/ICL_V1_RESULTS.md) | 5 任务 93 组四臂配对（374 局 Query + 180 Support） | `B0 37.6%`, `B1 30.1%`, `B2 33.3%`, `B3 26.9%`；`B3−B0 = −10.75 pp`（95% CI `[−20.88, −1.03]`） | **NO-GO**：过度抽干的通用建议卡片 + `<think>` 续写严重扰乱规划（螺母标框 `0.05 → 20.65`） |
| **Wave 1 · Step 1–2** | `ed7a370` / `08907ed` / [ICL_CEILING_TEST.md](../lifelong_memory/ICL_CEILING_TEST.md) | Step 1 开局探针 600 局；Step 2 闭环 Ceiling 180 局 | Step 1 定位 User 后缀显著优于 `<think>` 前缀；Step 2 `C2 41.7% vs C0 45.0%`（`−3.33 pp, p=.797`） | **NO-GO**：即便绕开检索，固定 35-tok 静态文本后缀仍无净增益 |
| **Wave 1 · Step 3A & 4** | `57f10b3` / [ICL_VIDEO_PILOT.md](../lifelong_memory/ICL_VIDEO_PILOT.md) | Step 3A 文本 VQA 540 次；Step 4 原生视频 ICL 60 局 | VQA 误报率 `52–88%`；原生 `evict=True` 视频 `D2 20% vs D0 35%`（`−15.0 pp`） | **NO-GO**：定位出原生视频驱逐 KV 留 GDN 引发跨局物体幻觉 |
| **Wave 1 · ICL V2.1** | `ddd3e4b` / [ICL_V2_1_PILOT_RESULTS.md](../lifelong_memory/ICL_V2_1_PILOT_RESULTS.md) | 4 任务 × 5 臂 × 20 种子 = **400 局**（100% 干净开局） | `B0 55.0%`, `B1 61.3%`, `B2 57.5%`, `B3 56.3%`, `B3_always 60.0%`（`+5.0 pp, p=.388`）；`sweep_scraps` 局部 `+25 pp`（`65% vs 40%`, `p=.180`） | **封账**：消除负迁移，但具象检索仍未胜过通用建议 `B1`，且 Tier 3 装瓶无提速 |
| **Wave 2 · KV-Only 解耦** | `b74efa0` / [WAVE2_KV_VIDEO_RESULTS.md](../lifelong_memory/WAVE2_KV_VIDEO_RESULTS.md) | 2 任务 × 4 臂 × 20 种子 = **160 局** | `2100..2109` (`n=20`): `M2 45% vs D2 20% (+25 pp)`；全量 `n=40`: `M0 37.5% / M1 40.0% / M2 37.5% / M3 37.5%` | **封账**：证明清零 24L GDN 消除跨局视频干扰，但同时证明**去干扰 ≠ 冻结模型会用记忆** |
| **Wave 3.1 · Verifier** | `ced197f` / [WAVE3_VERIFIER_REPORT.md](../lifelong_memory/WAVE3_VERIFIER_REPORT.md) | 9 任务 180 局 Support 末帧 5-Fold OOF CV | 冻结 Layer-31 `16 KB` 线性头 OOF **AUROC `0.9305`**（`hang_mug 0.9780`、`sweep_scraps 1.0000`），vs 生成式 `YES/NO` `0.470` | **保留机理资产**：证实冻结 ROMA 存在表征—读出断层；`load_plates`（5 败样本）`0.40` 暂不足用 |
| **Wave 3.2 · EMV-Fold** | `b04735f` / [WAVE3_EMV_FOLD_RESULTS.md](../lifelong_memory/WAVE3_EMV_FOLD_RESULTS.md) | 3 任务 × 4 臂 × 20 种子 = **240 局** | `put_bottles 95% (+5/+10 pp)`；`hang_mug 30%`（捕获 `13/15` 败但仅救 `2/13`）；`turn_mug 70% (−25 pp)`；汇总 `65.0–66.7% vs E0 70.0%` | **NO-GO（冻结期收官）**：证实末帧判别器在中局严重漂移，且冻结底层动作策略自身无法修正重复失败 |
| **Wave 4.0 · 轨迹采集** | `da1653c` / `bank_index.json` | `sweep_scraps` 60 环境种子 (`1000..1059`) × 2 策略种子 = **120 局** | `57` 胜（42 场景）/ `63` 败；**60/60 同场景初帧 `sha256` 与 `20D` 初态 `max_diff=0.0`**；精确划分 `15` 双胜 / **`27` 混合（Train `1000..1049` 含 25 对，Val `1050..1059` 含 2 对）** / `18` 双败 | **PASS**：构成零泄漏离线反事实训练集（注：`1000..1019` 与早先 V1 Support 种子重叠，独立评估严格使用未见 `2200+ / 2400+`） |

---

## 三、结合外部调研（§11–12）对当前 Wave 4.1.1 代码的深度交叉审计

将 Codex 外部调研 [主报告 §11–12](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora) 的理论分析逐条对照我们当前已部署到 Amax 的 `2a50bb5` 实现（[wave4_1_1.py](../lifelong_memory/wave4_mem/wave4_1_1.py) 与 [eval_arena_a.py](../lifelong_memory/wave4_mem/eval_arena_a.py)），得到 **四项通过核验** 与 **三项须诚实留档的已知局限**：

### 3.1 已严格核验并通过强制门控的项目（`verify_w411_final.json`，峰值 `18.36 GiB`）
1. **Tokenizer 与归一化契约精确核对**：从 `models/bf16-88b95839` 磁盘实读核实为 `FSQActionTokenizerCfg`（`horizon=5, 5 tok, vocab=4096 [248077..252172]`, `quantile_regularize`）与 `20D quantile q01/q99` 本体归一化；`All-Attention LoRA = 18,112,512`（不含 MLP）、`RichLatentMemoryFormer = 13,066,881`。
2. **确定性 Hybrid Truncated BPTT 无前向漂移**：`dropout=0.0` 下 `.train()` 模式实测 `z_reattach_linf_diff = 0.0`、`kv_reattach_linf_diff = 0.0`、`turn_after = 0`；Window 0 获 `24 GDN + 8 KV` 双通路梯度（GDN 强 **926×**），晚窗（turns `12..15`）全部 `78/78` 编码器参数获非零 FSQ 动作梯度（`0.3243`）。
3. **Train / Serve 合法词表逐槽一致 + 单实例隔离**：`latent / raw_full (16帧, 966 tok) / raw_matched (6帧, 144 tok)` 三路合法 4096-FSQ `top1 = 5/5`、`max_kl ≤ 0.00181`；单 `FrozenOra` 实例 `A+Mem → close → B+Empty` 与冷启 `B+Empty` 逐 token、逐动作完全一致。
4. **Arena A 闭环评测完整落实调研 §12.5–12.6 的反事实标准**：`eval_arena_a.py` 已在 `STATION` 环境无 `torch` 干净导入；默认确定性解码（`temp=0.0, top_k=1, adaptive_action_temperature=False`）杜绝 CoT 长度变化引起 RNG 偏移；Attempt 2 强制断言初帧 `sha256` 与 `20D` 初态 `max_diff = 0.0`；同时拆出 $J_{0,0}$、`w411_memless_fail` 独立无记忆基线、同权重 `Empty`、`FailMem` 与 `RandFail`。

### 3.2 对照调研 §11.4 / §12.3 审出的三项已知局限（透明记账，不中途篡改在跑实验）
1. **动作执行相位滞后与 6D 旋转差近似（对照调研 §11.4 & §12.3）**：
   - `rich_exp_v3` 已修复跨块错位并严格提取单块对齐 `(obs_c, state_c, a_c, obs_{c+1}, state_{c+1})`；
   - 但如调研 §11.4 所指，Ora 官方契约 `action_start_offset_steps = 5` 意味着 `c` 块下发的目标在 `[t+5, t+10)` 执行，因此 `obs_{c+1}` 捕获的是该命令的**起效中段**，完全落定要到 `obs_{c+2}`；同时 `state_delta = sn_next - sn_c` 对 6D 旋转分量做的是坐标差而非 $SO(3)$ 相对旋转矩阵合成。这两项记为已知建模近似，若 Phase A 显示状态变化编码受限，在 Phase B 升级特征提取即可。
2. **两批在跑实验的训练目标集不同（不可混表直比！）**：
   - **GPU `1 / 3 / 4` (`pilot_memless / pilot_rand_mem / pilot_roma_mem`) 与 GPU `5` (`pilot_memless_all_lm`)**：属于早先启动的 Stage 4.1 历史对照，训练在全部 **`47` 条 Train 胜局**（含 15 双胜场景 + 25 混合场景，其中 GPU 1/3/4 为 `3.93M Full-Attn LoRA` + `KV-Only GDN=0`，GPU 5 为 `18.11M All-Attn LoRA` 无记忆）；
   - **GPU `6` 及后续补齐的 Phase A 4 臂（`w411_memless_fail / w411_raw_fail / w411_latent_fail / w411_rand_latent_fail` + `w411_raw_matched_fail`）**：全部严格对齐至完全相同的 **`25` 对 Train `Fail→Win` 场景**与 `18.11M All-Attn LoRA`。
   - **汇报纪律**：两者**分开建表**——GPU `1/3/4/5` 用于诊断 `3.93M KV-Only` vs `18.11M All-Attn` 与全量 BC 上界；Phase A 核心因果裁决仅在严格对齐的 `25`-pair 四臂矩阵内部进行！
3. **当前 25 对训练规模较小，存在过拟合与“记忆忽略”风险**：
   - Val 集（`1050..1059`）仅有 `2` 个同场景 `Fail+Win` 配对（`1058, 1059`），离线 `u_fail_vs_empty` / `u_fail_vs_rand_fail` 仅作过拟合与记忆坍缩预警，**绝不作为主胜负依据**；真正统计检验由未见 Dev 20 种子闭环 Arena A 承担。

---

## 四、当前 Amax 五卡运行快照（截至 2026-12-26 21:45 CST，均未结案）

| GPU | 运行作业 | 所属批次 | 参数与记忆设定 | 当前实时状态 | 预计完成 |
|---|---|---|---|---|---|
| **GPU 1** | `pilot_memless` | Stage 4.1 历史对照 (`47` 胜局) | `3.93M Full-Attn`, 无记忆 | `ep=1/3 (40/47) step=10/36, gnorm=0.180, peak=42.5G` | ~`05:00` |
| **GPU 3** | `pilot_rand_mem` | Stage 4.1 历史对照 (`47` 胜局) | `3.93M Full-Attn`, `859 tok` 随机 KV (`GDN=0`) | `ep=1/3 (40/47) step=10/36, gnorm=0.195, peak=42.8G` | ~`06:00` |
| **GPU 4** | `pilot_roma_mem` | Stage 4.1 历史对照 (`47` 胜局) | `3.93M Full-Attn`, `859 tok` Top-1 KV (`GDN=0`) | `ep=1/3 (40/47) step=10/36, gnorm=0.195, peak=42.8G` | ~`06:00` |
| **GPU 5** | `pilot_memless_all_lm` | Stage 4.1 强基线 (`47` 胜局) | `18.11M All-Attn`, 无记忆 | `ep=1/3 (24/47) step=6/36, gnorm=0.247, peak=45.0G` | ~`07:00` |
| **GPU 6** | **`w411_latent_fail` → `w411_raw_fail`** | **Phase A 核心矩阵 (`25` 对 `Fail→Win`)** | `18.11M All-Attn` + `13.07M` Latent (`49 tok`) / Raw (`966 tok`) | `epoch0_init` 完成（`u_fail_vs_empty=-0.0048, u_fail_vs_rand=-0.0001`），`ep=1/4 (4/25) step=1/25, gnorm=0.278, peak=38.6G` | Latent ~`04:30`, Raw ~`09:30` |

> **注**：`/data1` 剩余 `556 GiB`，五卡利用率 `94–100%`，24 小时整点自动巡检 `task-2402` 运行中。

---

## 五、收敛收口方案（严格遵循“冻结调研、不扩架构、先解核心未知”）

在收到下一轮外部证据或引入任何新机制之前，严格锁定以下三步闭环：

1. **步骤 1（补齐 Phase A 严格四臂，不改一行架构代码）**：
   - 待 GPU `1/3/4/5` 完成当前历史基线并回落 `79,872 MiB` 后，立刻在释放的卡上并行补跑已写好并过检的 **`w411_memless_fail`**、**`w411_rand_latent_fail`**、**`w411_raw_matched_fail`**（同时 GPU 6 串联完成 `w411_latent_fail → w411_raw_fail`），形成 **5 臂 100% 同数据、同种子、同参数量的干净 Phase A 模型集**。
2. **步骤 2（执行 Arena A 决定性闭环评测，填平核心未知 Q3 / Q4 / Q5）**：
   - 使用已验收的 `eval_arena_a.py` 在未见 Dev 20 种子（`2200..2212, 2214..2220`）上按严格确定性协议跑完 `Base` + 全部 Phase A 模型（五卡 15 路并发，每模型 ~30–40 分钟），一次性产出：
     - **参数学习收益**（`w411_memless_fail` vs `Base`）；
     - **同权重外部记忆净效用**（`Attempt 2-FailMem` vs `Attempt 2-Empty` 与 `Attempt 2-RandFail`）；
     - **H1 表示竞争实证**（`Latent K=32` vs `Raw-Full 966 tok` vs `Raw-Matched 144 tok`）；
     - **无条件 20 种子总胜率**与首动作改变统计，写入 `WAVE4_1_1_ARENA_A_RESULTS.md`。
3. **步骤 3（依据 Arena A 硬数据走四分支决策树，绝不盲目堆模块）**：
   - 依据 [STRATEGIC_ROADMAP_WAVE4_NEXT.md](../lifelong_memory/STRATEGIC_ROADMAP_WAVE4_NEXT.md) 的互斥四分支，只在有明确反证指向时引入单一针对性改动：
     - **若出现记忆忽略（`FailMem ≈ Empty`）** → 不增模块，先跑 20 分钟零训练 CFG 探针，再改损失为跨局反事实偏好 **`CF-DPO + Memory-Contrastive Margin`**（零新架构、复用现有 25 对）；
     - **若任一记忆表征取得显著闭环恢复增益** → 扩充至 4 个未修改 `abc_crank` 任务并测 **$M \in \{1, 2, 4, 8\}$ 多局标度律与延迟边界**，再在 Phase C 接回自主 Verifier 与在线终身流；
     - **若训练后仍负迁移** → 对照 GPU `1/3/4`（`KV-Only`）与 GPU `6`（`Full 32L`）判定是 25 对过拟合还是 GDN 干扰，针对性扩充多任务训练对或引入零初始化残差门控。
