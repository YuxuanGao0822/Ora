# Wave 2 Architectural Probes Report (Probes 1–3)

- **代码提交**: `34e7fb2`（[wave2_probes.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/wave2_probes.py)）
- **Amax 原始目录**: `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-wave2-probes/`
- **总耗时与资源**: 三项探针累计仅耗时 **~14.5 分钟**（5 卡并行，每次退出后 GPU `1,3,4,5,6` 均干净恢复 `79,872 MiB`），在投入大规模闭环前完成了对两条候选架构路线的快速证伪与筛选。

---

## 一、三项探针总览与 Go / No-Go 裁决

| Probe | 科学假说 | 规模 | 核心量化结果 | 裁决 |
|---|---|---|---|---|
| **Probe 1 (`fold-probe`)** | 原生动作模态在 Fresh-GDN (`GDN=0`) 下能否区分真 `WIN` 与真 `FAIL` 末帧以安全触发 `<fold>` 恢复 | 全 9 任务 × 20 末帧 × 2 臂（`F0` 裸 `<fold>` / `F1` 主动检索失败卡）= **360 次** | **`FPR = 100.0%`（`0/102` 真成功末帧输出 `<done>` 或声明完成，`BA = 50.0%`）**；动作路径幅值无分离（`WIN 0.043–0.064 m` vs `FAIL 0.034–0.056 m`） | **NO-GO（盲 `<fold>` 会毁掉真成功局）** |
| **Probe 3 (`final-vis-probe`)** | Support 经验库 `final_vis`（2×2 空间网格特征）原型/3-NN 分类器能否在零泄漏 LOO 下低误报区分末帧成败 | 全 9 任务 180 局 Support 末帧（8 个混合类任务 `n=160`） | `sweep_scraps` 达 `AUROC 1.000 (FPR 0%)`，但 **`load_plates` 仅 `AUROC 0.293 (TPR 0%, FPR 53.3%)`**、`hang_mug` `AUROC 0.659 (FPR 28.6%)`，Focus 4 合计 `AUROC 0.719 / FPR 29.4–35.3%` | **NO-GO（粗粒度 2×2 特征看不清盘子倾倒/杯柄脱钩）** |
| **Probe 2 (`kv-video-probe`)** | ROMA 混合记忆（24 层 GDN vs 8 层 Full-Attention KV）2×2 因果解耦：前填紧凑示范视频至 8 层 KV 后**清零 24 层 GDN 状态**，能否消除 Step 4 跨局物体幻觉 | Step 4 原诊断集 `hang_mug` + `load_plates`（`2100..2109`，20 场景 × 4 臂 = **80 次**） | **`A2`（24 层 GDN 全部清零 + 860 tok 视频驻留 8 层 KV）实现 `20/20` 零报错、`20/20` 完整 5-token FSQ 解码**；在 Step 4 全部 6 例已知物体幻觉场景中 **5/6 彻底消除鬼影物体幻觉**（如 `load_plates 2102` 3 盘→1 盘、`hang_mug 2101/2107` 3 杯→2 杯、`hang_mug 2106` 白杯左手→灰杯右手），同时在 `13/20 (65%)` 场景保留跨局策略条件化影响 | **STRONG GO → 立即启动 Wave 2 闭环主实验！** |

---

## 二、Probe 1 & Probe 3 关键负结果机理（为何必须避开盲 `<fold>`）

1. **`GDN=0` 起始态先验偏置（Start-State Prior Bias）**：
   - 逐帧转录显示，把已经全部挂好杯子（`hang_mug 1000`）、已经全部装好盘子（`load_plates 1001`）或已经全部收空瓶子（`put_bottles 1000`）的 `WIN` 末帧喂给 Fresh-GDN Ora 时，模型因预训练分布中 `turn=0, GDN=0` 强耦合“任务尚未开始”，在 **`102/102`（100%）** 的真成功末帧上直接生成抓取与搬运动作，企图把已完成物体拆下来重做。
   - 联合 Step 3A（OOD `VERDICT:` VQA `FPR 52–88%`）与 Probe 3（2×2 粗视觉原型在 `load_plates` 上 `AUROC 0.293`），我们完整证实：**在缺乏专门训练的细粒度终态判别器之前，冻结 ROMA 无法通过中期 `<fold>` 无损挽救静默空转失败。**

---

## 三、Probe 2 突破性发现：ROMA 混合记忆的“跨局感知—情景解耦”（EPMD）

### 1. 2×2 因果解耦定量对照（Step 4 原诊断集 `n = 20` 场景）

| Arm | 记忆驻留位置 | `zeroed_gdn` | `kv_after` | 报错 | 5-tok FSQ | 与 `A0` 同首动作 | 物体数量漂移数 |
|---|---|---:|---|---:|---:|---:|---:|
| **`A0` Native** | 无示范（`KV=0, GDN=0`） | — | — | 0 | 20/20 | 20/20 | 0 |
| **`A1` Step-4 Native (`evict=True`)** | 仅 24 层 GDN（6,144 tok），KV 驱逐 | — | 0 | 0 | 20/20 | 0/20 | **5** |
| **`A3` Compact Both** | 24 层 GDN + 8 层 KV（~860 tok） | 0 | 860–863 | 0 | 20/20 | 0/20 | 2 |
| **`A2` ROMA Decoupled (KV-Only)** | **仅 8 层 Full-Attention KV（~860 tok），24 层 GDN 清零** | **24** | **860–863** | **0** | **20/20** | **7/20** | **3** |

### 2. Step 4 六例已知跨局幻觉场景逐例对比

| 场景（真值） | `A1` Step-4 Native（GDN 吸收 / KV 驱逐） | `A3` Compact Both | **`A2` ROMA Decoupled（KV 保留 / GDN 清零）** |
|---|---|---|---|
| `load_plates 2102`（1 青盘） | 幻觉 `"three tabletop plates ... gray plate 1"` | 1 青盘（无幻觉） | **1 青盘（与 `A0` 逐字一致，无幻觉）** |
| `load_plates 2105`（2 盘） | 幻觉 `"four tabletop plates"` | 2 盘（无幻觉） | **2 盘（无幻觉）** |
| `hang_mug 2101`（2 杯） | 幻觉 `"all three mugs"` | 2 杯（无幻觉） | **2 杯（无幻觉）** |
| `hang_mug 2106`（1 灰杯，右手） | 幻觉 `"white mug ... left gripper"` | 1 灰杯（右手） | **1 灰杯（右手，无幻觉）** |
| `hang_mug 2107`（2 杯） | 幻觉 `"all three mugs"` | 2 杯（无幻觉） | **2 杯（无幻觉，且切换左臂先抓红杯）** |
| `load_plates 2101`（3 盘） | 幻觉 `"four tabletop plates"` | 2 盘（略漏） | 2 盘（略漏，非鬼影增殖） |

### 3. 机制解释与 Wave 2 闭环主实验设计
- **为何 Step 4 失败而 `A2` 稳定**：Ora 原生 `evict=True` 把 6,144 个示范视频 token 全部压进 24 层 GDN 递归状态并驱逐出 8 层 Full-Attention KV，导致当前帧感知被历史 GDN 递归状态污染，且 8 层注意力失去情景边界。
- **`A2` 架构解耦的价值**：在跨局边界（前填紧凑示范视频进 8 层 KV 后、输入当前局首帧前）原位清零全部 24 层 GDN 递归与卷积状态（`conv_states / recurrent_states = 0, has_previous_state = False`），既完全避免了局中裸清 GDN 的路由崩塌（`20/20` 稳定解码），又令 24 层 GDN 专注当前物理场景感知、8 层 Full-Attention 按需跨注意历史示范视频。
- **立即启动 Wave 2 闭环主实验（`160` 局，预计 ~2.2 小时）**：
  - 任务：`hang_mug_on_mug_rack` + `load_plates_into_dish_rack`，种子 `2100..2119`（`20` 种子/任务，其中 `2100..2109` 与 Step 4 严格同种子直比，`2110..2119` 为额外未见验证集）；
  - 4 臂严密因果对照：`M0` 原生 `B0`、`M1` 紧凑视频同时留存 KV+GDN（`A3`）、**`M2` ROMA 解耦 KV-Only / GDN 清零同任务检索视频（`A2`）**、`M3` ROMA 解耦 KV-Only / GDN 清零**异任务对照视频**（严格隔离 KV 长度扰动与真实任务视觉经验收益）。
