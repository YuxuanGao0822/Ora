# Wave 4 Technical Specification: `Native-Latent-Mem` for Hybrid Recurrent-Attention ROMA (`Ora-BF16`)

- **研究定位**: **Experience-Conditioned Policy Learning in Hybrid Recurrent-Attention VLA Architectures**
- **核心问题**: 在相同模型、数据与算力预算下，可训练的跨 Episode 情景记忆表示（`Experience Encoder → K Latent Memory Tokens → Full 32-Layer Qwen3.5 [24 GDN + 8 Full-Attn] Prefill`）能否让实时双臂 Omni-Action 模型比同配置无记忆后训练（`Memless-AllLM`）及原始 KV 注入（`KV-Mem-LoRA`）学得更有效、失败恢复更快、且更强地迁移到未见任务？
- **当前运行中对照（GPU `1 / 3 / 4`，不中断）**: `pilot_memless`（Full-Attn LoRA 3.93M）、`pilot_rand_mem`（Full-Attn LoRA + 随机 KV）、`pilot_roma_mem`（Full-Attn LoRA + 时间序 Top-1 原始视频 KV，`GDN=0`）作为原始 KV-Only 架构对照保留完整日志与 Checkpoint。

---

## 一、已核实的 Checkpoint 与 Action Tokenizer 契约（Mandatory Gate #7）

直接读取自 Amax 部署权重 `/data1/workspace/gaoyuxuan2/ora-runtime/models/bf16-88b95839/{config,action_config,ora_config}.json`（非凭记忆假设）：

| 契约项 | 实测精确配置 |
|---|---|
| **Schema / Protocol** | `ora.qwen3_5_action` v6 · `action_protocol = direct_action_v1` |
| **Backbone** | `Qwen3_5` 9B (`hidden_size = 4096`, `32` 层 = **`24` `linear_attention` (GDN)** + **`8` `full_attention`**, `full_attention_interval = 4`) |
| **Action Tokenizer** | **`ora.models.tokenizers.fsq_action:FSQActionTokenizerCfg`**（**非 FAST**；`action_tokenizer.pt` sha256 `200caf41...`） |
| **Action Chunk 与 Token 数** | `action_horizon = 5`，`emitted_action_horizon = 5`，`trained_replan_stride = 5`，**每块 `5` 个离散 FSQ Token** |
| **Action Vocabulary 与 Token 布局** | `base_token_count = 248077`；FSQ 动作词表 `4096`（IDs `248077..252172`，5 个 slot 共享 `offset=0, size=4096`）；控制符 `<\|robot_task_done\|> = 252173`、`<\|action_mask\|> = 252174`；总协议词表 `252175`；首步路由合法集合 `4098`（`4096` 首动作码 + `<think> 248068` + `<done> 252173`） |
| **Normalization** | 本体 `state_norm_type = quantile`（`BinningStateTokenizerCfg`, `num_bins=256`）；动作 `action_norm_type = quantile_regularize`（`mu_law = 30.0`，`norm_stats.json` sha256 `be94ec38...`） |
| **Train–Serve Parity** | 训练损失严格在 `HFSession._sample()` 完全一致的合法支撑集上计算：`slot 0 ∈ route(4098)`，`slots 1..4 ∈ FSQ(4096)`，文本 token 仅在 `[0, 248077) \ {terminal_b} ∪ {done}` 上计算，直接对齐 `Qwen35AdapterActionDecoder` |
| **LoRA 参数量（精确核定）** | `full_attn_only` (`r=16`, 8 层 `q/k/v/o_proj`, 32 模块) = **`3,932,160`**；`all_lm` (`r=16`, 8 Full-Attn + 24 GDN 全部投影, 152 模块) = **`18,112,512`** |

---

## 二、`Native-Latent-Mem` 架构设计（[latent_mem.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/wave4_mem/latent_mem.py)）

### 2.1 Experience Bank 原始存储与防陈旧策略
- **Experience Bank 永远保存原始交互数据**（`turns.pt` + `meta.json` + 冻结 ViT 提取的 16 关键步特征），**Latent Memory Tokens 仅作为可按当前 Experience Encoder 随时重算的缓存**，避免 Encoder 更新导致历史记忆陈旧漂移。
- 每条经验在 `M = 16` 个均匀采样的有效操作关键步（胜局截断于 `first_success_chunk + 10`，败局截断于前 `160` 块）上提取四类原始物理与认知特征（全部来自冻结骨干，零特权状态）：
  1. **视觉关键帧表征** $V \in \mathbb{R}^{16 \times 4096}$：冻结 Ora ViT 顶视 RGB 池化特征；
  2. **实际执行动作表征** $A \in \mathbb{R}^{16 \times 4096}$：该步实际执行的 5 个 FSQ Token 在 Ora 冻结词表嵌入中的均值向量；
  3. **本体状态** $S \in \mathbb{R}^{16 \times 20}$：20D 双臂关节/末端与夹爪状态；
  4. **结果与时序元信息** $O \in \mathbb{R}^{16 \times 4}$：`[is_success, is_failure, t/T, has_think]`；
  5. **认知摘要 Token** $C \in \mathbb{R}^{1 \times 4096}$：该局开场与末次 `<think>` 文本的冻结词嵌入均值，拼接为第 17 个输入步（共 `17` 个多模态经验 Token）。

### 2.2 可训练 `Experience Encoder`（`LatentMemoryFormer`）
- 结构：轻量 Q-Former / Perceiver Cross-Attention（`d_mem = 384`, `n_heads = 6`, `2` 层 Cross-Attn + Self-Attn + FFN），可配置压缩长度 **$K \in \{8, 16, 32, 64\}$（默认 Pilot $K = 32$）**；
- 输入融合：分别对 $V, A, C$ 做 `RMSNorm + Linear(4096→384)`，对 $S, O$ 做轻量 MLP 融合并叠加学习步位置编码；
- 输出投影：`Linear(384→4096) + RMSNorm`，乘以可学习门控缩放 `tanh(alpha)`（初始化 `0.15`，确保第 1 步即有干净非零梯度且不破坏冻结骨干初始分布），输出连续记忆序列 $Z_{\text{mem}} \in \mathbb{R}^{K \times 4096}$；
- 参数量单独报告（实测精确值）：`d_mem=384, K=32` 精确为 **`11,233,025`（11.23M）**（与 `all_lm` LoRA **`18,112,512`（18.11M）** 分开统计，总可训练 `29,345,537`；由同架构的 `Random-Latent-Mem` 控制总参数量与序列长度混杂）。

### 2.3 Qwen3.5 原生混合骨干 Prefill 与 M-RoPE 契约（24 GDN + 8 Full-Attn 双路径初始化）
每次新 Episode 开始执行严格四步（**训练与闭环推理调用完全相同的 `prefill_latent_memory()` 函数**）：
1. **Episode 边界硬隔离**：创建全新 `DynamicCache`（24 层 GDN 状态清空、8 层 Full-Attn KV 长度为 0、`resident_tokens = 0`、`next_position = 0`）。
2. **明确 M-RoPE 位置契约（禁止拼接异局时间戳）**：
   - 将 `Z_mem` 嵌入原生文本分隔框架：`"<|im_start|>user\nPrior episode experience memory:\n"` + **`Z_mem` ($K=32$)** + `"\nEnd of experience memory.<|im_end|>\n"`，总长 $L_{\text{mem}} = T_{\text{hdr}} + K + T_{\text{ftr}} \approx 48$；
   - 位置编码统一赋值为干净的 1D 连续区间 `[0, 1, ..., L_mem - 1]` 并沿 M-RoPE 三轴复制，**完全剥离历史 Episode 的原始视频时间戳与空间网格坐标**；
   - 当前 Episode 的 `t=0` 观测位置从 `next_position = L_mem` 起算，物理与时序位置清晰分离。
3. **完整 32 层骨干 Prefill（同时写入 24 层 GDN 与 8 层 Full-Attn KV）**：
   - 执行 `language_model(inputs_embeds=mem_embeds, position_ids=mem_pos, past_key_values=cache, use_cache=True)`；
   - **保留 24 层 GDN 状态（不清零！）与 8 层 Full-Attn KV**，两者在 Window 0 均保留完整 autograd 计算图，使当前局的 `<think>` 与 FSQ 动作 Loss 梯度**经由 24 层 GDN 递归状态与 8 层 Full-Attn KV 双通路同时回传至 `LatentMemoryFormer` 与全层 LoRA**；
   - 当 `Z_mem = None`（`Empty` 模式）时完全跳过 Prefill，`resident_tokens = 0, next_position = 0`，100% 还原无记忆状态。
4. **Episode-Level Gate（第二阶段，非第一轮联合端到端）**：
   - 遵循 `GMP` 离线校准思路：先分别训好 `Always-Off`（`Memless-AllLM`）与 `Always-On`（`Native-Latent-Mem`），在独立验证集上按当前可见图像 + 本体状态（**推理期绝不依赖动作真值**）离线拟合轻量 Episode-Level Gate MLP，决定是否注入检索记忆。

---

## 三、训练目标、数据划分与离线/闭环效用定义

### 3.1 第一轮训练算法：纯 `MC-FBC`（`Memory-Conditioned Filtered Behavior Cloning`）
- 损失函数仅包含通道均衡的动作与推理监督（以动作预测为主，降低未筛选自生成 CoT 噪声权重）：
  $$\mathcal{L} = \lambda_{\text{motor}} \mathcal{L}_{\text{motor}} + \lambda_{\text{think}} \mathcal{L}_{\text{think}}, \qquad \lambda_{\text{motor}} = 1.0,\ \lambda_{\text{think}} = 0.25$$
- 离线监督标签严格采用 **ABC 官方终局稳定成功（`final_success == True`）**，不使用 `ever_success`，也不混入未审计的 Wave 3.1 判别器。
- **严格按 Environment Seed 分组切分（零场景泄漏）**：
  - 当前 `sweep_away_paper_scraps_from_table` 120 局（`60` 环境种子 `1000..1059` × `2` 策略种子 `{0, 1}`，注：`1000..1019` 与早期 V1 Support 重叠，已显式标注）：实测 **`15` 双胜、`27` 同场景 `Fail+Win` 混合、`18` 双败**（共 `57` 胜、`63` 败）；
  - 切分严格按 `env_seed`：`1000..1049` 为训练场景（含 `24` 组同场景 `Fail→Win` 反事实配对，共 `47` 条胜局），`1050..1059` 为内部验证场景（含 `3` 组同场景配对，共 `10` 条胜局），**绝不将同一 `env_seed` 的 `p0/p1` 拆入不同集合**。
- **训练期记忆构造（明确区分“离线反事实监督”与“闭环跨试次验证”）**：
  - 对训练胜局 $\tau^+$：若同场景另一策略种子为失败轨迹 $\tau^-$，以 50% 概率将 $\tau^-$（`outcome=FAIL`）编码为记忆（**离线反事实纠错监督**，绝不宣称其为在线适应成功案例）；其余情况按**严格因果时间序（`d_seed < cur_seed`）**检索最相关历史成功轨迹 $\tau_{\text{prior}}^+$（`outcome=WIN`）编码为记忆。

### 3.2 离线反事实效用定义（明确区分离线指标与闭环收益）
$$U_{\mathrm{offline}}(m, \tau_j^+) = \frac{1}{|\tau_j|} \sum_t \left[\log \pi_\theta(a_t^j \mid o_t^j, m) - \log \pi_\theta(a_t^j \mid o_t^j, \emptyset)\right]$$
- 严格要求 $m$ 来自另一独立已完成 Episode、按 `env_seed` 分组留出、按动作 Token 归一化；
- 仅作为辅助离线诊断与后续 Writer 候选信号，**绝不当作最终记忆有效性的证明**，必须检验 $\operatorname{Corr}(U_{\mathrm{offline}}, \Delta \text{SuccessRate}_{\text{closed-loop}}) > 0$。

---

## 四、公平对照矩阵与三大原生 `abc_crank` 考场

### 4.1 严格公平对照矩阵（全部同数据、同训练步数、同优化器、同 FSQ Codec）

| 实验组 | Backbone LoRA | 记忆表示 | 训练记忆来源 | 科学作用 |
|---|---|---|---|---|
| `Base` | 无（冻结） | None | — | 原生基线 |
| `Memless-FullAttn` | Full-Attn (`3.93M`, GPU 1 运行中) | None | — | Full-Attn 无记忆对照 |
| `KV-Mem-LoRA` | Full-Attn (`3.93M`, GPU 4 运行中) | 859-tok 原始视频 KV (`GDN=0`) | 因果 Top-1 | 原始 KV 架构历史对照 |
| `RandKV-LoRA` | Full-Attn (`3.93M`, GPU 3 运行中) | 859-tok 错配视频 KV (`GDN=0`) | 错配/随机 | 原始 KV 长度混杂对照 |
| **`Memless-AllLM`** | **AllLM (`18.11M`)** | **None** | — | **`Native-Latent-Mem` 严格同骨干强基线** |
| **`Random-Latent-Mem`** | **AllLM (`18.11M`) + Enc (`11.23M`)** | **`K=32` 错配 Latent Prefix** | 随机/错配 | **排除序列长度与额外 Encoder 参数混杂** |
| **`Native-Latent-Mem`** | **AllLM (`18.11M`) + Enc (`11.23M`)** | **`K=32` 相关 Latent Prefix (GDN+KV)** | 离线反事实 + 因果 Top-1 | **核心方法** |
| `Native-Latent-Empty` / `Shuffle` | **同上 Checkpoint（免重训）** | Empty / 错配打乱 Latent | 推理期消融 | **直测模型是否真正依赖相关记忆内容** |

### 4.2 三大独立考场（100% 原生官方 `abc_crank` 任务，Extended Seed Evaluation）
- **Arena A（同场景 Cross-Trial Adaptation，高优先级）**：在未参与训练的环境种子（Dev `2200..2212, 2214..2220`；最终盲测 `2400..2419`）上真实闭环运行：Attempt 1 无记忆执行 → 保存失败轨迹与结果 → **重置到完全相同的初始场景** → Attempt 2 注入 Attempt 1 编码后的 Latent Memory，对比同策略同初态的无记忆重试（指标：Attempt 2 净胜率增益、失败恢复率、平均尝试次数）。
- **Arena B（跨任务迁移，严格盲测任务）**：在 `sweep_scraps` / `hang_mug` / `load_plates` 上训练后冻结全部权重，迁移至**从未参与架构选择的原生 `abc_crank` 任务**（从 `abc_crank.json` 29 任务中挑选未触碰任务，如 `grab_specific_object_from_clutter`、`put_relative`、`pouring`，**不再把已用于 Wave 3.2 的 `turn_mug` 当完全盲测任务**）。
- **Arena C（Lifelong 记忆增长与抗污染，与 Arena A 严格分列报告）**：冻结参数对比 `Empty` / `Relevant` / `Random` / `Mixed` / `Mixed + Episode-Level Gate`，验证有效经验提升表现且无关经验不污染策略。

---

## 五、七项强制验收门（进入完整训练前的 Hard Gate）

由 `python -m research.lifelong_memory.wave4_mem.latent_mem verify` 在单卡上自动逐项断言并落盘 `verify_latent_gate.json`：

1. **Tokenizer Contract**：核验 `FSQActionTokenizerCfg`、5 slots `[248077..252172]`、`action_horizon=5`、`quantile_regularize`、`24 GDN + 8 Full-Attn`。
2. **GDN Prefill**：确认 24/24 层 GDN 状态被 `Z_mem` 有效写入（非零有限），且不同经验 $Z_A \neq Z_B$ 产生不同 GDN 状态。
3. **Full KV Prefill**：确认 8/8 层 Full-Attn KV 长度精确等于 $L_{\text{mem}}$、带梯度、且 $KV_A \neq KV_B$。
4. **Memory Gradient**：真实多轮 BPTT 反传后，`Experience Encoder`、**24 层 GDN LoRA**、**8 层 Full-Attn LoRA** 三路梯度均严格非零且有限；同时单独检验 `GDN 状态` 与 `Full KV` 均向 `Z_mem` 传递非零梯度。
5. **State Isolation**：Episode A（带记忆）关闭后开 Episode B（Empty），与独立冷启 Episode B（Empty）逐元素 logit 差 `== 0.0`。
6. **Train/Serve Parity**：`HFSession` 实际推理路径（含 `prefill_latent_memory`）与训练重放 `_forward_turn` 逐 token 对比 `mean_logit_diff < 0.05`。
7. **Memory Sensitivity**：同一当前帧下，$Z_A$ / $Z_B$ / `Empty` 产生非零策略输出差异，训练期每 Epoch 记录 `Relevant` vs `Empty` vs `Shuffle` 验证 NLL。

### 实测 7/7 验收门全通记录（GPU 5，`c630a4e`，`verify_latent_gate.json`，峰值显存 `30.74 GiB`）

| 验收项 | 实测关键指标 | 结果 |
|---|---|---|
| **1. Tokenizer Contract** | `FSQActionTokenizerCfg`，`horizon=5`，`5` tokens/chunk，`vocab=4096`，`quantile_regularize` / `quantile`，`24 GDN + 8 Full` | **PASS** |
| **2. GDN Prefill** | `24/24` 层初始化，`min_recurrent_norm = 2.7176`，`min_conv_norm = 63.5446`，`requires_grad = True`，`gdn_ab_mean_diff = 0.001274` | **PASS** |
| **3. Full KV Prefill** | `8/8` 层 `len = [49, 49]`（`K=32` + 17 界定符），`requires_grad = True`，`kv_ab_mean_diff = 0.640974` | **PASS** |
| **4. Memory Gradient** | Encoder **`63/63`** 参数全有非零有限梯度（`mean=0.0906`）；Full-Attn LoRA `0.0435`、GDN LoRA `0.0339`；**`z_mem_grad = 1.0090`**，**`gdn_state_grad = 0.3236`** vs **`kv_state_grad = 0.000485`**（GDN 状态通道梯度比单靠 KV 通道强 **667×**！） | **PASS** |
| **5. State Isolation** | Episode A（带记忆）关闭后切 Episode B（Empty）vs 冷启 Empty：**`isolation_max_diff = 0.0`** | **PASS** |
| **6. Train/Serve Parity** | 带 Latent Memory 的 `HFSession` 逐 token 推理 vs 训练重放：**`mean_logit_diff = 0.01968`**（`max = 0.375`） | **PASS** |
| **7. Memory Sensitivity** | `diff(MemA, Empty) = 0.170933`，`diff(MemA [Win], MemB [Fail]) = 0.060581` | **PASS** |
