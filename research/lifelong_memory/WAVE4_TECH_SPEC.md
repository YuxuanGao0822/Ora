# Wave 4 Technical Specification (Finalized Wave 4.1.1): Persistent Experience Learning for Omni-Action Models

- **全项目最高准则**: [PROJECT_RESEARCH_CHARTER.md](PROJECT_RESEARCH_CHARTER.md)（**ROMA 范式优先的新颖性原则**：凡未在 Real-Time Omni-Action Model 中落地验证的成熟方法，迁移至 ROMA 本身即具充分新颖性；以闭环实证能力提升为准，不设训练或来源禁区，严守对照与零泄漏纪律）
- **固定研究总主线**: **Persistent Experience Learning for Omni-Action Models**
- **第一篇论文核心问题**: *Can an autoregressive Omni-Action Model learn to exploit action-grounded experiences from previous episodes to improve its future manipulation performance?*
- **Phase A 唯一主攻目标**: **Causal Cross-Episode Same-Scene Failure Recovery（Arena A）** 与 **H1 经验表示竞争（`Raw-Fail` vs `Latent-Fail` vs `Memless-Fail` vs `Random-Latent-Fail`）**；第一阶段不做 Learned Writer、不做 Online RL、不做复杂 Memory Controller。
- **核心代码**: [wave4_1_1.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/wave4_mem/wave4_1_1.py) · [eval_arena_a.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/wave4_mem/eval_arena_a.py) · [collect.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/wave4_mem/collect.py)

---

## 一、已核实的 Checkpoint、Action Tokenizer 与同场景配对完整性契约

### 1.1 BF16 Checkpoint 契约（实测读取自 `models/bf16-88b95839/{config,action_config,ora_config,norm_stats}.json`）
- **Backbone**: `Qwen3_5` 9B（`hidden_size=4096`，`32` 层 = **`24` GDN (`linear_attention`) + `8` `full_attention`**）
- **Action Tokenizer**: **`ora.models.tokenizers.fsq_action:FSQActionTokenizerCfg`**（非 FAST），`action_horizon=5`，**5 FSQ Tokens/Chunk**，`vocab=4096`（`[248077..252172]`），`action_norm=quantile_regularize (mu_law=30.0)`
- **State Normalization**: `state_norm_type=quantile`（加载 `norm_stats.json` 精确 20D `q01/q99`）
- **All-Attention LoRA（准确命名，不含 MLP）**: `r=16`，覆盖 8 层 `self_attn.{q,k,v,o}_proj` + 24 层 `linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}`（共 `152` 模块，精确 **`18,112,512` 参数**；`full_attn_only` 为 `3,932,160` 参数）

### 1.2 `sweep_away_paper_scraps_from_table` 120 局数据与同场景配对核验（已完成）
- **固定 Environment-Seed Manifest**：`Train = 1000..1049`（50 场景，显式注明 `1000..1019` 与早期 V1 Support 重叠）、`Val = 1050..1059`（10 场景），Dev `2200..2212, 2214..2220`，未触碰 Final Test `2400..2419`；
- **60/60 同场景配对逐位核验全通**：`initial_image_sha256` 60/60 完全一致、`initial_state` 60/60 `max_diff == 0.0`、`prompt` 60/60 一致、`abc` 版本 60/60 一致；
- **成败分布**：`15` 双胜、`27` 混合（**`25` 组在 `Train 1000..1049`**、`2` 组在 `Val 1050..1059`）、`18` 双败；
- **标签来源声明**：所有训练与筛选均标注 `outcome_source = "abc_oracle_terminal"`（官方终局稳定成功），严格与 Wave 3.1 Verifier 分离。

---

## 二、精确 1-Chunk 动作对齐经验表示与 H1 公平竞争

### 2.1 `extract_rich_experience`（`rich_exp_v3.pt`，零 Nearest Fallback）
- 仅在同时具备 `(obs_c, 真实执行 a_c [5 FSQ], obs_{c+1})` 的合法 1-chunk 状态转移中均匀采样 `M = 16` 个转换，直接编码精确的 1-chunk 动作后果：`vis_delta = base_mean(c+1) - base_mean(c)`、`state_delta = state_norm(c+1) - state_norm(c)`；
- 信息内容对齐：`3` 路相机 + 顶视 `2×2` 空间网格（6 视图）、`16` 组有序 5-slot FSQ 动作、分位数归一 20D 本体及 1-chunk 本体变化、4D 成败/阶段、3 段 CoT（`Opening/Mid/Final`）与 **Task Instruction**。

### 2.2 H1 双表示候选（同 18.11M `All-Attention LoRA`、同 32 层 GDN+KV Prefill、同 `cursor.turn=0` RNG）
1. **`Raw-Fail`（无压缩原生多模态，`raw_full` ~590 tok / `raw_matched` ~120 tok）**：直接用同一 16 个 1-chunk 转移的顶视视频 + 全部 16 组 5-token FSQ 原始动作码（80 FSQ Token）+ 本体位移摘要 + 任务指令 + 成败 + CoT，无压缩直过完整 32 层 Qwen3.5（24 GDN + 8 Full-Attn）；
2. **`Latent-Fail`（`RichLatentMemoryFormer`, `K=32`, `L_mem=49`, `dropout=0.0`）**：确定性 2 层 Perceiver Cross-Attention（`d_mem=384, n_heads=6`）将上述 20 个多模态输入 Token（Task + 16 转移 + 3 CoT）压缩为 `K=32` 个连续向量，直过完整 32 层 Qwen3.5；
3. **Hybrid Truncated BPTT（明确界定）**：Window 0 经 **24 层 GDN + 8 层 Full-Attn KV 双通路**反传；Window `k>=1` 通过 `dropout=0.0` 确定性重算严格满足 `‖Z^(0) - Z^(k)‖_∞ == 0.0` 与 `‖KV^(0) - KV^(k)‖_∞ == 0.0`，将带梯度 `K_mem/V_mem` 重挂接至 8 层 KV 前缀（GDN 前向延续、梯度截断）。

---

## 三、Phase A 严格四臂矩阵与真正闭环 Arena A 协议

| 实验组 | 训练目标轨迹 | LoRA (`18.11M`) | 记忆输入 | 科学作用 |
|---|---|---|---|---|
| **`w411_memless_fail`** | 同一 25 局目标胜局 | All-Attention | None | **严格匹配无记忆强基线** |
| **`w411_raw_fail`** | 同一 25 局目标胜局 | All-Attention | 同场景失败（无压缩全 32 层） | **H1 原生多模态候选** |
| **`w411_latent_fail`** | 同一 25 局目标胜局 | All-Attention + Enc | 同场景失败（`K=32` 全 32 层） | **H1 学习压缩候选** |
| **`w411_rand_latent_fail`** | 同一 25 局目标胜局 | All-Attention + Enc | 错配随机失败（`K=32`） | **排除参数与长度混杂的负对照** |

*(GPU 1/3/4 的 Full-Attn KV-Only 对照与 GPU 5 的 47-win `Memless-All-Attention` 作为历史对照完整封账。)*

### Arena A 真实同场景闭环恢复协议（[eval_arena_a.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/wave4_mem/eval_arena_a.py)）
- 默认采用**确定性解码（`temp=0.0, top_k=1`）**以杜绝变长推理导致的 RNG 偏移；
- 对每个未见种子 `S`：先跑 **Attempt 1（Empty）** → 若失败则复位到完全相同初始场景（代码硬断言 `initial_image_sha256` 与 `initial_state` 逐位一致）并同 Checkpoint 运行 **Attempt 2-Empty / Attempt 2-FailMem / Attempt 2-RandFail**；
- 同时报告**失败子集条件恢复率**（$\Delta SR_{\text{recovery}} = SR_{\text{FailMem}} - SR_{\text{Empty}}$）、**动作修正遥测**，以及**全 20 预注册未见种子的无条件总体成功率**。
