# ICL V2.1 Support Bank Audit & Real-Session Smoke Report

- **Commit SHA**: `c0f19a2fe2b0b053a060de700b893b09186f5c10`（分支 `research/ora-bf16-baseline`）
- **Amax 运行目录**: `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-v2_1/`
- **冻结前提**: 冻结 `Ora-BF16`（`bf16-88b95839`）、冻结 FSQ Action Codec、未修改官方 `abc_crank`、`policy_seed = 0`、每次推理与每局严格独立 GDN + KV 复位。

---

## 一、V2.1 修订清单验收（8/8 全部落地）

| # | 审查项 | V2.1 实现状态 | 代码位置 |
|---|---|---|---|
| 1 | 区分实际运动事实与 CoT 计划意图 | 程序化提取 `motion_facts`（实测左右臂行程/闭合次数），与第三人称 `intended_action` 分离；`first_person_intended = 0/161` | [writer.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/writer.py) |
| 2 | 区分官方终局结果、中途进度回退与末帧视觉观察 | 从 `chunk_log` 程序化提取 `verified_terminal_outcome`（含 `peaked->ended` 回退记录），与仅限末帧可见的 `observed_final_state`、推断的 `inferred_lesson` 分离 | [writer.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/writer.py) |
| 3 | 移除未参与评分的本体字段 `k_state` | `make_key()` 仅提取 `k_task` + `k_vis_grid`（2×2 顶视网格 + 双腕特征） | [retriever.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/retriever.py) |
| 4 | 输出 Support LOO 相似度分布并做零泄漏阈值校准 | 各任务严格在 Support `1000..1019` 上计算 LOO-p35 阈值；每局记录 `top1_score / top2_score / injected_count / abstained` | [retriever.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/retriever.py), [audit_v2.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/audit_v2.py) |
| 5 | 增加 `B3_always` 消融诊断拒答门控 | `B3`（LOO-p35 拒答门控）与 `B3_always`（`min_score = -inf`）同库同排序并行对照 | [retriever.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/retriever.py) |
| 6 | 补齐 `B1` Generic Advice 臂 | 同 `User` 后缀槽位注入固定通用桌面操作指导（实测 `93 tokens`） | [retriever.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/retriever.py) |
| 7 | 第一轮关闭 Lesson Jaccard MMR，使用直接 Top-2 | `use_mmr = False`、`top_k = 2`、`MAX_SUFFIX_TOKENS = 240` | [retriever.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/retriever.py) |
| 8 | 失败写卡允许重试 + 真实 Ora Session 冒烟测试 | `run_build_bank_shard()` 仅跳过 `ok=True` 卡片；新增 `smoke` 模式完成 40 局真实 Session 1-chunk 冒烟 | [runner.py](file:///Users/ethangao/Code/ora/research/lifelong_memory/icl_v2/runner.py) |

---

## 二、Stage 1：全 9 任务 V2.1 Support 经验库统计（161/161 全部写入）

全部 9 个任务由既有 Support `1000..1019` 离线重建（耗时 `~4.5 min`，零 MuJoCo，五卡正常回落 `79,872 MiB`）。

| Task | Tier | 写入/合格 | 失败 | 问句教训 | 唯一教训 | 第一人称意图 | LOO Top-1 `[min, p25, p35, med, p75, max]` | Pair Std |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `set_up_chess_pieces_on_board` | T1 | 20/20 | 0 | **0** | 20 | **0** | `[0.392, 0.502, 0.530, 0.580, 0.717, 0.845]` | 0.366 |
| `hang_mug_on_mug_rack` *(Pilot)* | T1 | 13/13 | 0 | **0** | 12 | **0** | `[0.454, 0.600, 0.611, 0.627, 0.821, 0.835]` | 0.471 |
| `multi_drawer_search` | T1 | 18/18 | 0 | **0** | 18 | **0** | `[0.411, 0.484, 0.489, 0.508, 0.520, 0.999]` | 0.335 |
| `sweep_away_paper_scraps_from_table` *(Pilot)* | T2 | 20/20 | 0 | **0** | 16 | **0** | `[0.490, 0.549, 0.579, 0.665, 0.720, 0.879]` | 0.407 |
| `load_plates_into_dish_rack` *(Pilot)* | T2 | 20/20 | 0 | **0** | 19 | **0** | `[0.150, 0.516, 0.550, 0.593, 0.668, 0.690]` | 0.331 |
| `sort_nuts_and_bolts` | T2 | 20/20 | 0 | **0** | 6 | **0** | `[0.226, 0.294, 0.326, 0.350, 0.411, 0.449]` | 0.211 |
| `turn_mug_right_side_up` | T3 | 12/12 | 0 | **0** | 10 | **0** | `[0.485, 0.847, 0.856, 0.864, 0.898, 0.931]` | 0.760 |
| `inhand_transfer_item_to_other_side` | T3 | 19/19 | 0 | **0** | 17 | **0** | `[0.682, 0.707, 0.718, 0.731, 0.820, 0.859]` | 0.503 |
| `put_plastic_bottles_in_bin` *(Pilot)* | T3 | 19/19 | 0 | **0** | 13 | **0** | `[0.328, 0.483, 0.497, 0.617, 0.632, 0.734]` | 0.340 |
| **合计** | — | **161/161** | **0** | **0** | **131** | **0** | — | — |

---

## 三、先导 4 任务真实经验卡抽样（每任务前 5 张，共 20 张原文审计）

### 1. `hang_mug_on_mug_rack`（Tier 1，仅失败经验）
1. **`B0-1001` (`release`)**
   - Context: `three mugs and a central rack on the tabletop`
   - Intended (`L 6.7m/0c, R 7.1m/3c`): `hang all three mugs by their handles on the rack`
   - Verified Outcome: `Failure (0/768 chunks; mugs_hanging peaked 1@683->ended 0).` | Final View: `no mugs remain on the tabletop or rack`
   - Inferred Lesson: `improve handle-to-peg alignment and grasp stability before release`
2. **`B0-1002` (`verification`)**
   - Context: `two mugs, one white and one cyan, on tabletop beside wooden rack`
   - Intended (`L 2.0m/0c, R 4.2m/4c`): `hang both mugs by their handles on the rack, left arm for white, right for cyan`
   - Verified Outcome: `Failure (0/768 chunks; mugs_hanging=1).` | Final View: `white mug hangs on rack, cyan mug on tabletop`
   - Inferred Lesson: `ensure cyan mug's handle engages peg before releasing`
3. **`B0-1003` (`release`)**
   - Context: `white mug on tabletop beside wooden rack`
   - Intended (`L 3.3m/0c, R 0.7m/7c`): `hang white mug on rack with left gripper`
   - Verified Outcome: `Failure (0/768 chunks; mugs_hanging=0).` | Final View: `white mug on tabletop beside rack`
   - Inferred Lesson: `improve handle-to-peg alignment before release`
4. **`B0-1004` (`verification`)**
   - Context: `three mugs (green, red, teal based) on tabletop near wooden mug rack`
   - Intended (`L 3.3m/0c, R 4.1m/5c`): `hang all three mugs by their handles on the rack, reorienting the teal-based mug on the tabletop first`
   - Verified Outcome: `Failure (0/768 chunks; mugs_hanging=1).` | Final View: `only the green-based mug hangs from the rack; the other two remain on the tabletop`
   - Inferred Lesson: `ensure handle alignment with peg before release to secure hang`
5. **`B0-1006` (`verification`)**
   - Context: `tabletop with two mugs and a mug rack`
   - Intended (`L 5.5m/0c, R 2.2m/5c`): `hang both mugs by their handles on the rack`
   - Verified Outcome: `Failure (0/768 chunks; mugs_hanging=1).` | Final View: `white mug hangs on rack, red mug on tabletop`
   - Inferred Lesson: `ensure red mug's handle is seated on peg before releasing`

### 2. `load_plates_into_dish_rack`（Tier 2，成败混合）
1. **`B0-1000` (`Success | grasp`)**: Context `blue plate lies flat on tabletop beside dish rack` | Intended (`L 1.5m/0c, R 2.7m/1c`): `left gripper raises blue plate's edge so right gripper can grasp and lift rim` | Outcome: `Success (fsc=58/768).` Final: `blue plate stands upright in dish rack without gripper support` | Lesson: `Bimanual edge support enables secure rim grasp for upright rack placement`
2. **`B0-1001` (`Success | verification`)**: Context `four plates on tabletop beside dish rack` | Intended (`L 5.3m/4c, R 10.4m/16c`): `load four plates into rack one by one, tipping with left gripper, grasping rim with right, seating upright` | Outcome: `Success (fsc=320/768).` | Lesson: `staging plates centrally enables reliable rim access for bimanual pickup`
3. **`B0-1002` (`Success | approach`)**: Context `three plates lie beside an empty dish rack` | Intended (`L 5.4m/4c, R 8.5m/10c`): `load three plates into the dish rack one at a time` | Outcome: `Success (fsc=282/768).` | Lesson: `staging each plate improves rim access for a successful bimanual pickup`
4. **`B0-1003` (`Failure | approach`)**: Context `two white plates on tabletop beside dish rack` | Intended (`L 4.5m/2c, R 3.2m/2c`): `right gripper to raise white plate 1's rim, left gripper to secure and lift it into rack` | Outcome: `Failure (reached goal@135 then lost before 196).` Final: `one plate in rack, one plate on tabletop` | Lesson: `secure second plate's rim before lifting to prevent it falling back`
5. **`B0-1004` (`Success | grasp`)**: Context `three gray plates on tabletop, dish rack at upper right` | Intended (`L 4.1m/3c, R 5.6m/3c`): `slide each plate centrally, tip with left gripper, grasp and load upright with right gripper` | Outcome: `Success (fsc=181/297).` | Lesson: `staging plates centrally enables reliable tipping and right-gripper rim grasp`

### 3. `sweep_away_paper_scraps_from_table`（Tier 2，成败混合）
1. **`B0-1000` (`Success`)**: `L 5.6m/4c, R 4.6m/5c`, `fsc=221/768`, Lesson: `bimanual coordination with aligned pan lip and bristles-down brush enabled efficient collection`
2. **`B0-1001` (`Success`)**: `L 8.0m/4c, R 6.4m/6c`, `fsc=359/768`, Lesson: `Dividing tool roles between hands and aligning dustpan lip with sweep path enabled complete collection`
3. **`B0-1002` (`Success`)**: `L 6.7m/4c, R 5.6m/5c`, `fsc=298/768`, Lesson: `aligning dustpan lip with sweep direction and supporting it during collection prevents spills`
4. **`B0-1003` (`Success`)**: `L 5.8m/6c, R 4.7m/4c`, `fsc=228/768`, Lesson: `Dividing pan support and sweeping between hands enabled controlled collection and disposal`
5. **`B0-1004` (`Failure`)**: `L 7.8m/5c, R 9.7m/16c`, `0/768`, Final: `Scrap still on table, tools not in collection positions`, Lesson: `Ensure dustpan lip faces sweep path before collecting scraps`

### 4. `put_plastic_bottles_in_bin`（Tier 3，仅成功经验）
1. **`B0-1000` (`Success`)**: `L 3.6m/1c, R 2.3m/2c`, `fsc=90/768`, Lesson: `Dividing bottles between arms based on side location streamlines collection`
2. **`B0-1001` (`Success`)**: `L 5.3m/3c, R 4.5m/3c`, `fsc=199/768`, Lesson: `Direct one-at-a-time collection with separate arms efficiently cleared the table`
3. **`B0-1002` (`Success`)**: `L 3.5m/0c, R 5.1m/1c`, `fsc=151/768`, Lesson: `Dividing bottles between arms based on side location streamlines collection`
4. **`B0-1003` (`Success`)**: `L 2.0m/0c, R 4.1m/1c`, `fsc=98/768`, Lesson: `splitting bottle collection between arms based on bottle positions improved efficiency`
5. **`B0-1004` (`Success`)**: `L 6.1m/1c, R 4.2m/2c`, `fsc=152/768`, Lesson: `Dividing bottles between arms based on side location streamlines collection`

---

## 四、Stage 2：40 局真实 Ora Session 1-Chunk 冒烟审计（Seeds `9000..9001`）

### 1. 五臂开局定量指标汇总

| Arm | Runs | Clean Openings | Reset OK | Abstain | Mean Injected | Active Tokens | Chars Pre-close | Boxes Pre-close | First FSQ Diff vs B0 | Mean Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` | 8 | **8/8** | **8/8** | 0/8 | 0.00 | 0.0 | 528.5 | 2.38 | 0/8 | 13.1s |
| `B1` | 8 | **8/8** | **8/8** | 0/8 | 1.00 | 93.0 | 545.4 | 2.50 | 4/8 | 14.4s |
| `B2` | 8 | **8/8** | **8/8** | 2/8 | 1.12 | 172.5 | 509.2 | 2.12 | 5/8 | 13.6s |
| `B3` | 8 | **8/8** | **8/8** | 2/8 | 1.12 | 175.0 | 527.0 | 2.38 | 5/8 | 14.1s |
| `B3_always` | 8 | **8/8** | **8/8** | 0/8 | 1.88 | 216.8 | 522.6 | 2.25 | 7/8 | 13.0s |

### 2. 工程验收结论（全部通过）
- **100% 干净开局（40/40）且零标框膨胀**：即使在 `top_k=2`（`216–234` tokens）下，`B3 / B3_always` 的 `chars_preclose`（`527.0 / 522.6` vs `B0 528.5`）与 `boxes_preclose`（`2.38 / 2.25` vs `B0 2.38`）均未出现 V1 式的标框爆炸或开局坍缩。
- **拒答门控位级一致**：在 `load_plates 9001`（`top1=0.3303 < 0.5495`）与 `put_bottles 9001`（`top1=0.4885 < 0.4974`）上，`B3` 与 `B2` 均触发拒答，其开局 `<think>` 与首块 5-token FSQ 动作均与 `B0` **逐 token 完全一致**。
- **`B2` 长度与张数匹配精确**：在所有未拒答场景中，`B2` 与 `B3` 的注入张数完全一致，token 差值仅 `3–14` tokens（均值 `172.5` vs `175.0`）。

### 3. 预注册机制风险发现：文本跨局感知串扰（Textual Cross-Episode Perceptual Bleeding）
在 400 局闭环主评测尚未读取任何结果前，本冒烟转录审计暴露出一个与 Step 4（视频 GDN 串扰）同构的潜在风险信号——当历史经验卡包含具体实例数量/颜色时，尽管前缀明确声明 `(historical evidence only, not the current scene)`，冻结 Ora 在 3/8 的 `B3/B3_always` 开局 `<think>` 中仍将历史卡中的物体数量或颜色混入当前场景感知：
- **`hang_mug 9000`**：`B0` 与 `B3`（1 卡）均识别为 `"both mugs"`（2 个）；`B3_always`（2 卡）改称 `"the three tabletop mugs"`；
- **`hang_mug 9001`**：`B0` 识别为单个 `"red mug"`；`B3` 与 `B3_always`（2 卡）改称 `"both mugs"`；
- **`load_plates 9000`**：`B0` 识别为 3 个盘子（gray/teal）；`B3`（1 卡）改称 `"the three white plates and the blue plate"`（4 个）。

> **决策与预注册检验**：不因此回退到 V1 式的过度脱敏阉割。本轮先按原定 V2.1 方案立刻运行 **4 任务 × 20 新种子（`2200..2219`）× 5 臂 = 400 局完整闭环 Pilot**（PID `2017811`，已启动），检验具象 Action–Outcome 卡片在真实闭环中的净收益，并在 400 局收口后将**“无实例计数/颜色串扰子集 vs 发生串扰子集”**作为核心诊断维度，以决定下一波是否做去计数/颜色槽位化的 Action–Outcome 消融或直接转向 GDN–KV 解耦架构。
