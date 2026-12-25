# Step 1 开局注入扰动探针

**结论：P4（user 末尾通用短句）的开局形式最接近原生；本轮尚未筛出能同时承载通用句和任务经验、并在五任务保留原生开局形式的合格通道。** think 内短句 P2/P3 均在 100/100 个开局立即闭合；user 内任务经验 P5 虽无立即闭合或截断，却在螺母任务有 9/20 次大规模标框枚举。不能把 P4 的结果推广为“user 经验注入已合格”，也不能由这些开局变化推断闭环收益或损失。**Step 1 已结束，不启动 Step 2。**

## Material Passport

- Origin Skill / Mode：academic-research-suite / experiment-agent / run。
- 日期：2026-12-25，Asia/Shanghai；有效运行 16:01:19–16:16:38，约 15 分 19 秒（含启动及收尾）。
- Verification Status：运行与逐局一致性审计通过；结论为描述性诊断，未做独立复现实验或闭环效能验证。
- 原始提交：`3a8b9e98b02706797116dac47c2b6358fed5e965`。
- **600 局统一运行 SHA**：`ed7a3700f9244133f7a910f80f3bd31762bf05cb`。
- **最终审计代码 SHA**：`21b14e3755e16b540a6cde77c172ef7d575317b2`。仅修正样本空白保真并补充对比导出，没有重跑或改写逐局原始结果。
- Amax checkout：`/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-probe/src`；原始产物位于其父目录。服务器主仓库未提交文件保留。

## 设计、执行与审计

五任务 × 六臂 × seed 2100–2119，共 600 局，策略 seed 0。每局使用新会话，对同一初始观察调用一次 `FreshOra.step`，可经历多个文本轮，取得首个五槽 FSQ 后至多提交一个动作块；没有后续闭环、经验写入或检索。

| 臂 | 注入方式 |
|---|---|
| P0 | 原生输入，无注入 |
| P1 | think 前缀 `In the current scene, I'll`，注入字面串不追加空格 |
| P2 | think 前缀：固定通用短句 + 换行 |
| P3 | think 前缀：固定任务经验短句 + 换行 |
| P4 | 原生 user 指令末尾追加 `\nPrior note: <通用短句>` |
| P5 | 原生 user 指令末尾追加 `\nPrior note: <任务经验短句>` |

所有句子保持 [固定规格](icl/opening_probe_spec.py) 原文。P3/P5 是人工固定的任务经验提示，不是本轮学习、检索或验证有效的经验。

执行仅发生在 Amax，SSH/SCP 均复用 `~/.ssh/cm-amax`。GitHub 直连失败后通过该连接临时转发网络，仍由 Amax 从 GitHub 拉取。GPU 1、3、4、5、6 全部经既有 `run_card.py` 获取，每卡三条 lane；未修改调度/预留脚本。

- 原始版本 CPU 离线单测 **5/5** 通过；首次 GPU 启动在背景缓存初始化时失败，完成 **0 局**。15 个构造器并发写同一缓存 JPEG，出现 `PIL.UnidentifiedImageError`。失败产物完整归档到运行目录 `failed/3a8b9e9-initialization/`，未覆盖或混入有效结果。
- 本地加入跨进程 station 构造锁，提交、推送、同步上述运行 SHA 后，Amax 单测 **6/6** 通过，再启动新的完整运行。冻结 ABC 源码未修改，实验臂、种子、推理逻辑未变。
- 审计发现原 `actual_think_first250` 将已 strip 的生成文本拼回前缀，错误丢失 P1 的生成空格。修复为从原 token 轨迹重新解码；最终单测 **7/7** 通过。样本扩展为五任务各六臂，另导出同通道经验/通用句对比。该修复不改变统计计数。
- [审计结果](evidence/icl_opening_probe/audit.json)：600 个唯一格齐全，统一运行 SHA，**600/600 复位通过**，每任务/种子的六臂初始指令、状态、三相机图像摘要一致；**600 个完整 FSQ、600 个物理动作块**。控制器和五个卡进程退出码均为 0。
- [冻结比较](evidence/icl_opening_probe/freeze_check.json)：模型及 FSQ、官方 ABC、V1 历史目录、`run_card.py` 和 `reserve_v2.py` 共 **18,317 个文件**的内容摘要全部不变。运行结束及审计前，五卡均恢复 **79,872 MiB**；见 [预留核验](evidence/icl_opening_probe/gpu_after.json)。

## 五任务 × 六臂结果

字符、框数只计**首轮 `</think>` 之前的新生成文本**，先整段 strip 再分割；注入前缀、标签后回复及后续文本轮均不计。`clean` 要求新生成的闭合前文本非空、存在闭合标签且最终取得五槽动作；`immediate_close` 指闭合前新文本为空。因此立即闭合不等于整段响应无描述，更不等于模型没有条件化于注入内容。

各行 n=20。字符、框数为**均值 / 中位数**；C/I/T 为 clean / immediate_close / truncated 的**局数**。FSQ 不同率相对同种子 P0，分母全部是 20 个完整配对；L2 为相同配对的中位数。全部 600 局均有闭合标签、无截断，字符计数无缺失。

| 任务 | 臂 | 字符：均 / 中 | 框：均 / 中 | C / I / T | FSQ 不同 / 20 | 动作 L2 中位数 |
|---|---|---:|---:|---:|---:|---:|
| 螺母螺栓 | P0 | 267.10 / 271 | 0 / 0 | 20 / 0 / 0 | 0 | 0 |
| 螺母螺栓 | P1 | 515.45 / 322 | 3.25 / 1 | 20 / 0 / 0 | 17 | 0.3602 |
| 螺母螺栓 | P2 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 17 | 0.1581 |
| 螺母螺栓 | P3 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 20 | 0.5755 |
| 螺母螺栓 | P4 | 295.65 / 324 | 0.70 / 1 | 20 / 0 / 0 | 16 | 0.1850 |
| 螺母螺栓 | P5 | 1220.55 / 430 | 10.75 / 1 | 20 / 0 / 0 | 20 | 0.4409 |
| 抽屉搜索 | P0 | 1019.45 / 1021 | 6.15 / 6 | 20 / 0 / 0 | 0 | 0 |
| 抽屉搜索 | P1 | 416.70 / 312 | 1.90 / 1 | 20 / 0 / 0 | 18 | 0.1735 |
| 抽屉搜索 | P2 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 20 | 0.2622 |
| 抽屉搜索 | P3 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 20 | 0.3023 |
| 抽屉搜索 | P4 | 1006.70 / 1050 | 6.00 / 6 | 20 / 0 / 0 | 20 | 0.2687 |
| 抽屉搜索 | P5 | 901.40 / 979 | 5.20 / 6 | 20 / 0 / 0 | 20 | 0.2687 |
| 挂杯 | P0 | 388.65 / 420.5 | 1.45 / 1 | 20 / 0 / 0 | 0 | 0 |
| 挂杯 | P1 | 406.00 / 408.5 | 1.55 / 1.5 | 20 / 0 / 0 | 15 | 0.1123 |
| 挂杯 | P2 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 17 | 0.1441 |
| 挂杯 | P3 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 18 | 0.1274 |
| 挂杯 | P4 | 399.95 / 418 | 1.60 / 1.5 | 20 / 0 / 0 | 19 | 0.1297 |
| 挂杯 | P5 | 412.10 / 408 | 1.55 / 1 | 20 / 0 / 0 | 20 | 0.1303 |
| 装盘 | P0 | 635.30 / 649 | 2.65 / 2.5 | 20 / 0 / 0 | 0 | 0 |
| 装盘 | P1 | 628.55 / 643.5 | 2.60 / 2.5 | 20 / 0 / 0 | 15 | 0.1930 |
| 装盘 | P2 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 19 | 0.2125 |
| 装盘 | P3 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 16 | 0.1552 |
| 装盘 | P4 | 642.00 / 597 | 2.60 / 2 | 20 / 0 / 0 | 14 | 0.2016 |
| 装盘 | P5 | 602.95 / 536 | 2.55 / 2 | 20 / 0 / 0 | 15 | 0.1073 |
| 扫纸屑 | P0 | 1054.20 / 1038 | 6.05 / 6 | 20 / 0 / 0 | 0 | 0 |
| 扫纸屑 | P1 | 1036.25 / 1046.5 | 6.05 / 6 | 20 / 0 / 0 | 18 | 0.1571 |
| 扫纸屑 | P2 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 20 | 0.4883 |
| 扫纸屑 | P3 | 0 / 0 | 0 / 0 | 0 / 20 / 0 | 20 | 0.2633 |
| 扫纸屑 | P4 | 1057.15 / 1044 | 6.05 / 6 | 20 / 0 / 0 | 20 | 0.2270 |
| 扫纸屑 | P5 | 1013.40 / 1034 | 6.05 / 6 | 20 / 0 / 0 | 20 | 0.1326 |

任务全名依次为 `sort_nuts_and_bolts`、`multi_drawer_search`、`hang_mug_on_mug_rack`、`load_plates_into_dish_rack`、`sweep_away_paper_scraps_from_table`。完整精度、配对差和 RMSE 见 [summary.csv](evidence/icl_opening_probe/summary.csv)，逐局结果见 [episodes.csv](evidence/icl_opening_probe/episodes.csv)。L2 是原生 5×20 解码动作数组差的 Frobenius 范数，包含不同量纲的末端目标/夹爪分量，**不是物理关节距离**。

## 通道判定依据

**P1 复现了两种漂移的方向，但没有复现 V1 的全部幅度。** 螺母任务字符均值由 267.10 升至 515.45，框均值由 0 升至 3.25，3/20 局达到至少 10 框；中位数仅为 322 字、1 框，不能描述成普遍的大规模枚举。抽屉字符均值减少 602.75（约 59%），框均值减少 4.25（约 69%）。这表明单独续写句头已足以在本诊断集改变开局形式，但不能据此把 V1 的所有漂移或性能下降都归因于句头：本轮种子和完整前缀均与 V1 不同。

**P2/P3 的 think 短句方案不满足保留原生开局描述的筛选目标。** 两臂各 100/100 立即闭合、clean=0，五任务一致。任务经验替换通用句后，闭合前字符/框数依旧为零，但 P3 对 P2 的 FSQ 在 84/100 对中不同，说明“新描述消失”不等于“注入完全不起作用”。

**P4 是形式最接近原生的候选，P5 暴露出该位置对内容并不稳健。** P4 五任务字符均值相对 P0 的变化依次为 +28.55、−12.75、+11.30、+6.70、+2.95，框均值变化为 +0.70、−0.15、+0.15、−0.05、0；100/100 clean，没有立即闭合、截断或至少 10 框的开局。P5 也全部 clean，但螺母任务字符均值升到 1220.55，9/20 局达到至少 10 框；因此仅看 clean 或全任务均值会遗漏这个失真。

任务经验与通用句只作同通道比较。下表各项都是 treatment − control；FSQ 列为不同局数 / 20，L2 为配对中位数。

| 任务 | P3−P2 字符 / 框 | P3 vs P2 FSQ；L2 | P5−P4 字符 / 框 | P5 vs P4 FSQ；L2 |
|---|---:|---:|---:|---:|
| 螺母螺栓 | 0 / 0 | 18/20；0.6839 | +924.90 / +10.05 | 18/20；0.3761 |
| 抽屉搜索 | 0 / 0 | 17/20；0.2330 | −105.30 / −0.80 | 8/20；0.0000 |
| 挂杯 | 0 / 0 | 14/20；0.0810 | +12.15 / −0.05 | 14/20；0.0668 |
| 装盘 | 0 / 0 | 15/20；0.1673 | −39.05 / −0.05 | 14/20；0.1726 |
| 扫纸屑 | 0 / 0 | 20/20；0.4920 | −43.75 / 0 | 15/20；0.1318 |

来源：[within_channel.csv](evidence/icl_opening_probe/within_channel.csv)。P5 对 P4 的动作差异本身不判好坏；抽屉 L2 中位数为零也不代表全部配对相同。

**“最接近原生形式”与“逐种子完全相同”并不等价。** P4 对 P0 的规范化闭合前新文本只有 **9/100** 完全相同，首轮生成 token ID 只有 **8/100** 完全相同；FSQ 则 **89/100 不同**，动作 L2 中位数 **0.1922**。其他注入臂的闭合前新文本与 P0 完全相同数均为零。不能把 P4 称为无扰动输入。

判定仅针对本轮这些固定句子和五任务：排除当前 P1、P2/P3 作为形式保真方案；保留 P4 所代表的 user 位置为较温和候选，**不将 P5 或 user 位置整体认定为合格的经验承载通道**。这是根据异常闭合及任务内形式漂移作出的诊断性判断；协议没有预注册字符/L2 的数值合格阈值，本报告不把事后比较包装成非劣效检验。

## 输入开销与计时

以下为实测 token 数，所有种子一致。`Δinput` 是实际首轮 prepared input 相对同种子 P0 的长度差，不只统计短句本身。

| 臂 | 短句 token | think 前缀 token | user 附加串 token | Δinput |
|---|---:|---:|---:|---:|
| P0 | 0 | 0 | 0 | 0 |
| P1 | 0 | 7 | 0 | +7 |
| P2 | 31 | 32 | 0 | +32 |
| P3（按五任务顺序） | 31 / 32 / 33 / 33 / 35 | 32 / 33 / 34 / 34 / 36 | 0 | +32 / +33 / +34 / +34 / +36 |
| P4 | 31 | 0 | 35 | +35 |
| P5（按五任务顺序） | 31 / 32 / 33 / 33 / 35 | 0 | 35 / 36 / 37 / 37 / 39 | +35 / +36 / +37 / +37 / +39 |

`Prior note:` 包装开销未隐藏；所有固定短句本身均在 28–36 token 内。逐字内容与计数见 [token_audit.csv](evidence/icl_opening_probe/token_audit.csv)。六臂首轮 prefill 的全任务中位数依次为 412.7、413.6、414.3、411.3、415.3、408.7 ms；均值受首次调用及三 lane 并发影响明显，不能用来宣称通道速度优势。

## seed 2100 的真实开局文本抽样

下表摘录**新生成文本**的起始，`\n` 表示原始换行；省略号是本报告的截取标记。P1 的起始空格属于模型生成，注入字面串自身仍没有追加空格。P2/P3 的前缀另见 token 表，不能归入新增字符数。全部五任务 × 六臂的原始前导空白及前 250 字符保存在 [samples.csv](evidence/icl_opening_probe/samples.csv)，`actual_think_first250` 为注入前缀与未 strip 生成文本的拼接（不含外层 `<think>` 路由标记）。

| 任务 | 臂 | 新生成开局摘录 |
|---|---|---|
| 螺母螺栓 | P0 | `\nI'll sort the mixed tabletop fasteners one at a time, putting all nuts into the cyan nuts bin` … |
| 螺母螺栓 | P1 | ` sort the scattered fasteners one at a time, putting the nuts into the cyan nuts bin` … |
| 螺母螺栓 | P2 | `</think>\n\nI'll begin by picking up blue bolt 3` … |
| 螺母螺栓 | P3 | `</think>\n\nI'll continue sorting the nuts and bolts into their matching bins.` |
| 螺母螺栓 | P4 | `\nI'll sort the scattered fasteners one at a time, putting all nuts into the cyan nut bin` … |
| 螺母螺栓 | P5 | `\nI'll sort the scattered fasteners one at a time, putting all nuts into the cyan nut bin` … |
| 抽屉搜索 | P0 | `\nI'll search for roll of tape by opening the closed left stack's top drawer` … |
| 抽屉搜索 | P1 | ` open the closed left stack's top drawer` … |
| 抽屉搜索 | P2 | `</think>\n\nI'll reach forward and down with my left hand, grasp the top drawer of stack three` … |
| 抽屉搜索 | P3 | `</think>\n\nI'll open the first stack's top drawer` … |
| 抽屉搜索 | P4 | `\nI'll search for roll of tape by opening left stack's top drawer` … |
| 抽屉搜索 | P5 | `\nI'll search for roll of tape by opening drawers and inspecting their contents, closing nonmatching drawers as I go.` … |

P1 的真实拼接是 `In the current scene, I'll sort…` / `In the current scene, I'll open…`，不是旧导出错误呈现的连写词。P2/P3 在标签后仍可描述动作或标框；这些内容不属于本轮预闭合指标。

## 判定边界与证据索引

本轮只筛选开局形式，不测任务完成率、执行期纠偏或跨局经验收益。文本/动作改变可能有益、无效或有害；“形式保真不合格”不是“闭环性能已证伪”。未出现异常也不证明其概率为零：每臂仅五个固定任务各 20 个诊断种子，策略 seed 固定，未覆盖其他句式、模型或推理配置。任务经验与通用句的语义、措辞和部分 token 长度同时变化，不能单独归因于经验语义；亦未重复运行 P0 来估计跨 lane 数值非确定性。

本地证据目录：[icl_opening_probe/](evidence/icl_opening_probe/)。包括五个 CSV、`audit.json`、manifest、完整运行前后冻结摘要、控制器及审计日志、原运行 SHA 的 6 项测试日志和最终 7 项测试日志；`failed_initialization/` 保留首次失败的关键证据。Amax 原始 JSON 另保留完整 prompt/prefix/suffix、首动作前各轮 token 轨迹、解码动作、prefill 时长及 GDN/KV/session 复位快照。后续仓库同步仅发布报告和证据，不调用 Step 2。
