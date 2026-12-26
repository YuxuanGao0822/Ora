# Wave 3.2 Report: Closed-Loop `EMV-Fold` Benchmark (240 Episodes, Frozen `Ora-BF16`)

- **代码提交**: `b04735f`（[wave3_emv_fold_eval.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/wave3_emv_fold_eval.py)）
- **Amax 原始目录**: `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-wave3-emv-fold/`
- **证据文件**: [summary.csv](file:///Users/ethangao/Code/ora/research/lifelong_memory/evidence/wave3_emv_fold/summary.csv) · [contrasts.csv](file:///Users/ethangao/Code/ora/research/lifelong_memory/evidence/wave3_emv_fold/contrasts.csv) · [audit.json](file:///Users/ethangao/Code/ora/research/lifelong_memory/evidence/wave3_emv_fold/audit.json)
- **验收状态**: `240 / 240` 局完成，`240 / 240` 复位通过（`reset=True`），`5/5` 进程退出码 `[0,0,0,0,0]`，GPU `1, 3, 4, 5, 6` 全部回落 `79,872 MiB`。
- **核心裁决**: **NO-GO（冻结策略期中期 `<fold>` 恢复路线正式封账，全面转入 Wave 4 可训练 `ROMA-Mem`）**。

---

## 一、全量配对结果（3 任务 × 20 未见种子 `2200..2212, 2214..2220` × 4 臂 = 240 局）

| 任务 | `E0` 原生 | `E_blind` 盲 `<fold>` | `E1` EMV-Fold (16 KB 门控裸 `<fold>`) | `E2` EMV-Fold + 实时经验卡 | `E1 - E0` | `E2 - E0` | `E1 - E_blind` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`put_plastic_bottles_in_bin`** | `18/20` (**90.0%**) | `17/20` (85.0%) | **`19/20` (95.0%)** | **`19/20` (95.0%)** | `+5.0 pp` (`+1/-0`) | `+5.0 pp` (`+1/-0`) | **`+10.0 pp`** (`+2/-0`) |
| **`hang_mug_on_mug_rack`** | `5/20` (25.0%) | `5/20` (25.0%) | `6/20` (**30.0%**) | `6/20` (**30.0%**, ever 35%) | `+5.0 pp` (`+2/-1`) | `+5.0 pp` (`+2/-1`) | `+5.0 pp` (`+1/-0`) |
| **`turn_mug_right_side_up`** | **`19/20` (95.0%)** | `14/20` (70.0%) | `14/20` (70.0%) | `15/20` (75.0%) | **`-25.0 pp`** (`+0/-5`) | **`-20.0 pp`** (`+0/-4`) | `0.0 pp` |
| **汇总 (`ALL`, `n=60` 场景)** | **`42/60` (70.0%)** | `36/60` (60.0%) | `39/60` (65.0%) | `40/60` (66.7%) | `-5.00 pp` (`p=.508`) | `-3.33 pp` (`p=.750`) | `+5.00 pp` (`+3/-0`, `p=.250`) |

---

## 二、逐任务机理拆解（三条硬实证发现）

| 任务 | 在 `E0` 真胜局上的误折叠率（保持胜率） | 在 `E0` 真败局上的捕获折叠率（实际救回率） | `E1` 在线判别分分布 (`E0` 胜 vs `E0` 败) |
|---|---|---|---|
| **`put_plastic_bottles_in_bin`** | `E_blind`: `18/18` (`16/18` 幸存)<br>**`E1/E2`: `2/18` (`18/18` 全保！)** | `E1/E2`: `1/2` 捕获 → `1/2` 救回 | 胜局 `med = -3.25` (`min -8.74`)；败局峰值 `+6.03` |
| **`hang_mug_on_mug_rack`** | `E_blind`: `5/5` (`3/5` 幸存)<br>`E1/E2`: `3/5` (`4/5` 幸存) | `E1/E2`: **`13/15 (86.7%)`** 捕获 → 仅 **`2/13 (15.4%)`** 救回 | 胜局 `med = -0.58`；败局 `min +1.86 / med +4.32` |
| **`turn_mug_right_side_up`** | `E_blind`: `19/19` (`14/19` 幸存)<br>**`E1/E2`: `19/19` (`14–15/19` 幸存)** | `E1/E2`: `1/1` 捕获 → `0/1` 救回 | **胜局 `min +1.43 / med +4.03 / max +6.10`（100% 误报！）** |

### 三个直接决定后续研究路线的关键结论

1. **闭环实证盲 `<fold>` 破坏真成功（`E_blind - E0 = -10.0 pp, +3/-9`）**：
   - 在 `put_bottles` 毁掉 2 局真胜、在 `hang_mug` 毁掉 2 局真胜、在 `turn_mug` 毁掉 5 局真胜，闭环复现了 Wave 2 Probe 1 揭示的 `GDN=0` 起始态先验偏置。
   - 门控机制在未发生分布偏移的任务上确实有效：`E1` 相对 `E_blind` 在全 60 场景达成 **`+3/-0`（零逆向退化）**，在 `put_bottles` 更是从 `E_blind` 的 `18/18` 误折降到 `2/18`，达成 `95%`（`+5 pp` vs `E0`，`+10 pp` vs `E_blind`）。
2. **冻结底层动作策略的恢复天花板仅 `+5 pp`（`hang_mug` 精准捕获 `13/15` 失败，仅救回 `2/13`）**：
   - 即使 16 KB 线性头准确识别出 86.7% 的静默空转失败并清零 GDN 重开，冻结权重中的底层抓取/挂放策略在第二次尝试里依然以 ~85% 概率重蹈覆辙；且中局再注文本经验卡（`E2`）未能突破 `E1` 的 `30%` 封顶。
3. **末帧训练判别器在中局状态发生严重分布偏移（`turn_mug` `19/19` 真胜局 100% 误报）**：
   - 同一 16 KB 线性头在 Support `1000..1019` 的 `chunk=768` 末帧上 `turn_mug` 全部 12 胜局得分 `-5.29` 至 `-1.32`（OOF `AUROC = 0.9167`），但在闭环中局静止点（`chunk=94..228`）上 `19/19` 真胜局得分全部飘至 `+1.43` 至 `+6.10`，直接导致 `E1` 退化 `-25.0 pp`。这直接印证了**不应将仅在末帧拟合的判别器用于中局闭环触发或离线训练标签**。

---

## 三、阶段收官与 Wave 4 启动

至此，全部 10 轮纯冻结动作策略实验（~3,090 次受控运行：V1 / Step 1–4 / V2.1 / Wave 2 / Wave 3.1–3.2）全部完成并彻底钉死纯冻结推理上限（`0 ~ +5 pp`）。

现已立即转入 **Wave 4 可训练 `ROMA-Mem`（`MC-FBC`：`Memory-Conditioned Filtered Behavior Cloning`）**：
- **Wave 4.0（已启动）**：在 `sweep_away_paper_scraps_from_table` 上采集 `60` 环境种子（`1000..1059`）× `2` 策略种子（`{0, 1}`）= `120` 局完整轨迹（严格使用 ABC 官方终局成功判据，不含 Verifier 标签），随后先跑 `train.py verify` 严格验收多模态重放对齐、24 层 GDN 归零隔离与 8 层 KV 记忆梯度反传；
- **Wave 4.1**：通过验收后 3 卡并行训练匹配对照臂（`pilot_memless` / `pilot_rand_mem` / `pilot_roma_mem`，均为 3.93M `full_attn_only` 参数），在闭环 7 臂 Dev 集上验证是否打破冻结上限。
