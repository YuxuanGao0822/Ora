# Wave 3.1 Report: The Representation–Readout Gap in Frozen ROMA & Experience-Memory Outcome Verification (5-Fold Parallel CV)

- **代码提交**: `ced197f`（[wave3_verifier.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/wave3_verifier.py)）
- **Amax 原始目录**: `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-wave3-verifier/`
- **评估纪律（零泄漏、不灌水）**：全部 180 局 Support（9 任务 × 种子 `1000..1019`）严格按种子 5 折交叉验证；**验证指标仅在困难 `final` 末帧（`78` 失败 / `102` 成功）上计算**，严禁混入简单 `initial` 帧虚高 AUROC。

---

## 一、核心科学发现：冻结 ROMA 中的「表征—读出断层」（Representation–Readout Gap）

在完全相同的四图输入（`initial-0` 起始顶视图 + `final-0,1,2` 末态三视角 + 任务指令）与 **100% 冻结的 `Ora-BF16` 骨干** 上：

| 方法 | 骨干参数 | 全 9 任务 OOF AUROC (`n=180`) | 全任务 TPR @ FPR ≤ 5% | `hang_mug` OOF AUROC | **`hang_mug` TPR @ 0% FPR** | `turn_mug` OOF AUROC | `sweep_scraps` OOF AUROC | `load_plates` OOF AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Step 3A Zero-Shot VQA (`VERDICT:`) | 100% 冻结 | ~0.58 | ~0% (FPR 52–88%) | — | — | — | — | — |
| Probe 1 Fresh-GDN Motor `<fold>` | 100% 冻结 | 0.500 | 0% (FPR 100%) | 0.500 | 0% | 0.500 | 0.500 | 0.500 |
| **Zero-Shot Before+After `YES/NO` Logit** | 100% 冻结 | **0.4701** | **1.3%** (FPR 99% @0) | — | — | — | — | — |
| Probe 3 粗 2×2 末帧视觉原型 | 100% 冻结 | 0.6430 | ~25% | 0.6593 | ~20% | 0.5417 | 1.0000 | 0.2933 |
| Wave 3.1b Full-Attn Verifier LoRA (`r=16`, ep=4) | 8 层 LoRA (~12M) | 0.9281 | 75.6% @ 3.9% | 0.9231 | 53.8% | — | 1.0000 | 0.3467 |
| **Wave 3.1a Layer-31 Linear Head (`reg=50`, 无 task ID)** | **100% 冻结 + 16 KB 线性头** | **0.9305** | **80.8% @ 4.9%** (`89.7% @ 9.8%`) | **0.9780** | **92.3% (12/13)** | **0.9167** (`50% @ 0% FPR`) | **1.0000** (`10/10`) | 0.4000 (`5` 败样本不足) |

### 关键机理与混杂因子核查（严格自检）
1. **表征—读出断层**：`Ora-BF16` 冻结第 31 层最后 token 的隐态 `h ∈ R^4096` 已经以 **`AUROC = 0.9305`**（9 任务共享单一线性向量、不给任何任务 ID！）高度线性可分地编码了任务是否完成；但其自带生成词表读出（`YES/NO` 首 token logit `AUROC = 0.470`、VQA `FPR 52–88%`、原生 `<fold>` `FPR 100%`）几乎完全无法读出该信号。
2. **严格排除“机械臂悬空”混杂因子**：逐局核对 `hang_mug` 与 `turn_mug` 的 OOF 分数，证实该线性读出**并非依赖“机械臂还在动/没归位”的捷径**：
   - 在 `hang_mug` 全部 **9 局双臂已完全归位且模型虚假宣称 `"All/Both mugs are hanging"` 的静默空转失败局**中，OOF 线性头在 `thr = +0.75` 下精准捕获 **`8 / 9 (88.9%)`**（分数 `+0.78` 至 `+5.82`），同时对全部 **`7 / 7` 真成功局保持 `0.0%` 误报**（最高分仅 `+0.44`）；
   - 在 `turn_mug` 几乎所有局双臂均已归位的条件下，仍达成 **`AUROC = 0.9167`**，10/11 真成功静默局为负分（`-1.09` 至 `-7.46`），4/7 静默失败局高达 `+1.79` 至 `+4.28`。
3. **诚实记录当前短板（`load_plates` 与 `multi_drawer`）**：`load_plates`（Support 仅 5 局失败）与 `multi_drawer`（2 局成功）在 20 局样本量下线性头与 LoRA 均仅 `AUROC 0.35–0.40`，说明样本极少或细微倾角/抽屉内部状态尚不足以靠 5 局失败拟合，暂不强行投入闭环。

---

## 二、立即进入 Wave 3.2：闭环 `EMV-Fold`（Experience-Memory Verifier + 安全中期 `<fold>` 主动恢复）

- **单模型零漂移设计**：底层 `Ora-BF16` 权重与 FSQ 100% 冻结，仅将 Support `1000..1019` 上拟合的 **16 KB 通用线性头（`reg=50`，OOF 校准 5% FPR 阈值 `τ = +0.821`）** 挂载在推理静默检测器上；
- **零 `t=0` 扰动税**：开局 100% 保持原生 `B0`；仅当本体连续 20 块静止（或提前 `<done>`）时做一次 40 ms 冻结前向校验 `score = w^T h_31 + b`；仅当 `score >= τ` 时清零 24 层 GDN + KV 触发 `<fold>` 恢复（最多 2 次，严格在官方 768 块预算内）；
- **三任务四臂严密闭环对照（`240` 局，Seeds `2200..2212, 2214..2220`，覆盖 Tier 1 挂杯 + Tier 2/3 翻杯 + Tier 3 装瓶防退化压力测试）**：
  - `E0`：原生 `B0`；
  - `E_blind`：无判别器盲静默 `<fold>`（闭环实证 `GDN=0` 先验偏置毁掉真成功）；
  - **`E1` (`EMV-Fold`)**：16 KB 经验记忆判别器门控 `<fold>` 裸恢复；
  - **`E2` (`EMV-Fold + Active Exp`)**：16 KB 判别器门控 `<fold>` + 基于当前中局画面主动检索 V2.1 失败经验卡！
