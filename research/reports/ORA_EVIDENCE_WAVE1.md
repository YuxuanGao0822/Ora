# Ora 跨局经验的内部证据 · Wave 1 与物理先导

[返回综合诊断报告](ORA_PERSISTENT_EXPERIENCE_EVIDENCE_SYNTHESIS.md)

**最接近「经验内容有额外价值吗」的两次比较都未给出可靠的正证据。** 在相同注入通道内，按任务、种子配对，检索卡相对随机卡在 V1 中净少 6/93 局，V2.1 中净少 1/80 局。两次区间都允许小幅正效应。V2.1 强制检索比原生多赢 4/80 局，固定通用提示多赢 5/80 局。开局文本、首个动作、曾经达标、终局成功分别回答不同问题。这里没有冻结模型普遍无效的证据，也没有新场景上经验价值已成立的证据。

| 研究问题 | 最直接的对照 | 观测与决策边界 |
|---|---|---|
| 冻结策略能否受历史输入影响 | [首动作探针](#opening) 同位置更换提示 | 发生离散动作变化。检验正确性需要闭环结果 |
| 同等条件下选对卡有用吗 | [V1](#v1) 与 [V2.1](#v21) 各自的 B3−B2 | 配对终局差 −6.45 与 −1.25 个百分点。两轮任务、种子、提示及门控不同，不取合并效应 |
| 跳过自动检索或换视频能否改善终局 | [固定短句](#ceiling) 与 [自身视频](#video) | 任务级短句相对原生 −2/60，同任务视频相对原生 −3/20。两组诊断种子重叠 |
| 末帧能否安全触发纠错 | [三视角核验](#verify) | 重点四任务最低误报仍为 26/50。未启动该方案的闭环恢复 |
| 连续积累能否改善控制 | [M1.5–M4 先导](#pilot) 的外部记忆流 | 单任务、六条配对流，修订与原生各 123/180。Wave 1 的固定经验库分支没有测试在线演化 |

## 读数规则与材料状态

ARS-Codex · experiment-agent / validate · 2026-12-26 · validation_v1 · **ANALYZED / CAUTION**。以 Git 快照 `801b0773c1977ac0b162fdb2b4f3c03195647156` 内的已跟踪表格、运行日志、程序及原报告为依据。逐局文件按关键案例抽查，读已有统计量并核对分母和方向，未逐行重算、未执行代码、未独立复现，复现判定为 CANNOT_VERIFY。站端补证单列。CSV 含多行文本，链接行号按文件物理行计。只在本地出现的 `AUTONOMOUS_30H_LOG.md`、`ICL_V1_FAILURE_ANALYSIS.md`、`README.md` 与组会 HTML 未用作结果证据。

- ICL 闭环使用冻结 Ora-BF16、原生 ABC、策略种子 0。**终局成功**取最后一个已完成动作块的达标状态，上下文耗尽按失败。无动作即结束时另读场景指标。**曾成功**取任一动作块达标。**首次成功块**从 1 计，未达标留空。[完成判据](../lifelong_memory/icl/lifelong_runner.py#L72-L80)与[收尾逻辑](../lifelong_memory/icl/lifelong_runner.py#L293-L312)可核。只在共同终局成功对比较的耗时或块数受结果筛选影响。
- 下文差值均为前臂减后臂，pp 为百分点。挽救指前臂赢、后臂输，退化相反。区间除注明外均为按共享环境种子列重采样的 95% 百分位区间，p 为种子列双侧符号翻转原值。跨任务共享编号可能相关，80 个任务种子组合只有 20 列。单一策略种子、固定少量任务和单库限制外推。不同阶段重复使用 B0 等名称，定义仅在各自表内有效。

<a id="v1"></a>
## 1　ICL V1 · 中止后的完整配对

**通道联调。** 三任务各 3 个种子，初检 User / Assistant 终局各 6/9、4/9，后者 9/9 立即闭合。修订后两臂各 6/9，均有 9/9 有效续写。两轮 36 局使用同一组场景。另 9 个 B0 开局只生成首块，不计成绩。同步变化的卡、句尾和长度阻止了单因素归因。[联调表](../lifelong_memory/icl/SANITY.md#L17-L30) · [开局原文](../lifelong_memory/evidence/icl_v1/sanity_openings.csv#L1-L12) · [卡片](../lifelong_memory/evidence/icl_v1/sanity_cards.csv#L1-L5)

**正式查询只跑到 374/720 局。** 支持集 9 任务 × 20 个种子，按层筛成 161 张卡，93 成功、68 失败。支持种子 1000–1019，查询 2000–2019。4 臂齐全的 93 格共 372 局。扫纸屑 2013 只留下 [B1](../lifelong_memory/evidence/icl_v1/stopped_query.csv#L4310) 和 [B2](../lifelong_memory/evidence/icl_v1/stopped_query.csv#L4549) 两个失败，均排除。装盘和第三层三任务无正式查询，在线流未启动。查询版本 `8e7c035`，复核 `2ff091d`。[报告与支持数](../lifelong_memory/ICL_V1_RESULTS.md#L3-L13) · [支持记录](../lifelong_memory/evidence/icl_v1/stopped_support.csv#L1-L6) · [入库卡](../lifelong_memory/evidence/icl_v1/stopped_cards.csv#L1-L162) · [完整配对筛选](../lifelong_memory/icl/audit_query.py#L95-L130)

| 任务 | 每臂 n | B0 原生 | B1 通用 | B2 随机 | B3 检索 | B3 对 B0 挽救 / 退化 |
|---|---:|---:|---:|---:|---:|---:|
| 棋盘 |20|0|0|0|0|0 / 0|
| 挂杯 |20|6|5|6|4|1 / 3|
| 多抽屉 |20|7|4|7|4|0 / 3|
| 螺母螺栓 |20|17|14|13|11|1 / 7|
| 扫纸屑 |13|5|5|5|6|3 / 2|
| **合计终局** |**93**|**35**|**28**|**31**|**25**|**5 / 15**|
| 合计曾成功 |93|38|31|33|29|—|

[逐任务计数](../lifelong_memory/evidence/icl_v1/stopped_mechanisms.csv#L1-L21) · [93 个配对](../lifelong_memory/evidence/icl_v1/stopped_pairs.csv#L1-L94) · [所有差值](../lifelong_memory/evidence/icl_v1/stopped_contrasts.csv#L2-L41) · [重采样和翻转](../lifelong_memory/icl/audit_query.py#L14-L46)

- B3−B0 **−10.75 pp** [−20.88, −1.03]，p=.0874。B1−B0 −7.53 pp，B2−B0 −4.30 pp。B3−B1 −3.23 pp，B3−B2 **−6.45 pp** [−15.22, +3.12]，7 救 13 损，p=.2682。共同成功 20 对中 B3 比 B0 首次达标平均晚 25.35 块、35.37 秒。
- [只留四个跑满任务](../lifelong_memory/evidence/icl_v1/stopped_contrasts.csv#L27)的 B3−B0 为 −13.75 pp，p=.0322。这个筛选恰好排除了唯一净正向的扫纸屑。五任务 × 五对比的逐任务精确检验经 Holm 校正均未过 .05。总体区间与符号检验结论不同，中途停跑增加选择风险。不能引用其中一个数宣称九任务稳定退化。
- B3 的首块与 B0 不同 85/93，B1 也不同 87/93。B2 匹配 B3 的卡片成败与张数。[呈现函数](../lifelong_memory/icl/experience_retriever.py#L106-L120)只保留结果、条件和检查问题，[排序](../lifelong_memory/icl/experience_retriever.py#L142-L173)取图文等权前三。螺母任务 B3 的 20 个前缀都有重复问题。这里检验的是此类提示下的排序增量，无法推断完整动作轨迹价值。
- 原报告将 15 次退化分为 12 次从未达成与 3 次达成后回退，全部以预算结束。[挂杯 2017](../lifelong_memory/evidence/icl_v1/stopped_query.csv#L964-L980)末段文字宣称两个杯子都挂好了，终局只挂 1 个。[螺母 2002](../lifelong_memory/evidence/icl_v1/stopped_pairs.csv#L64)第 1,562 块首次达成、第 1,750 块最后达成，[2,304 块终局失败](../lifelong_memory/evidence/icl_v1/stopped_query.csv#L3779)。仅在模型发出 done 时核验无法覆盖这些退化。缺少逐时刻录像与文字时间戳，不能确定误判时刻或记忆遗忘原因。[原报告边界](../lifelong_memory/ICL_V1_RESULTS.md#L68-L83)

<a id="opening"></a>
## 2　开局探针 · 完成 600 次首动作

五任务各 20 个种子 2100–2119，每臂 100 次，只提交一个物理动作块。初次启动因[图像缓存读取异常](../lifelong_memory/evidence/icl_opening_probe/failed_initialization/gpu3.log#L56-L60)未产出有效格。加构造锁后 `ed7a370` [600 次复位、FSQ、物理块齐全](../lifelong_memory/evidence/icl_opening_probe/audit.json#L1-L10)，[五进程退出正常](../lifelong_memory/evidence/icl_opening_probe/controller.log#L599-L601)。[干净开局](../lifelong_memory/icl/opening_probe_spec.py#L43-L59)要求闭合前新文本非空、出现闭合标签并取得五槽动作。

| 读数 / 100 | P0 原生 | P1 续写句头 | P2 think 通用 | P3 think 任务 | P4 User 通用 | P5 User 任务 |
|---|---:|---:|---:|---:|---:|---:|
| 干净开局 |100|100|0|0|100|100|
| 立即闭合 |0|0|100|100|0|0|
| 首个 FSQ 块与 P0 不同 |0|83|93|94|89|95|

同一位置改内容，P3 对 P2 有 84/100 首块不同，P5 对 P4 为 69/100。P1 已让螺母框数均值从 0 升到 3.25，让抽屉从 6.15 降到 1.90。P5 的螺母开局有 9/20 次至少 10 框。通道对表述敏感，干净开局无法保证内容正确或动作更好。没有重复 P0 估计数值噪声。[分任务和总表](../lifelong_memory/evidence/icl_opening_probe/summary.csv#L2-L37) · [同通道配对](../lifelong_memory/evidence/icl_opening_probe/within_channel.csv#L2-L13) · [逐局](../lifelong_memory/evidence/icl_opening_probe/episodes.csv#L1-L6) · [修复与范围](../lifelong_memory/ICL_OPENING_PROBE.md#L28-L36)

<a id="ceiling"></a>
## 3　固定短句闭环 · 完成 180 局

在开局筛选后的三任务上复用 2100–2119。C0/C1/C2 分别复用 P0/P4/P5，固定任务短句来自 Support 归纳，不看当前局答案，不检索。所谓 ceiling 只测试跳过选卡后这条提示能达到的水平。运行 `08907ed`，[180 局同初态核验与复位、132,731 个物理块](../lifelong_memory/evidence/icl_ceiling_test/audit.json#L1-L13)，[控制器正常退出](../lifelong_memory/evidence/icl_ceiling_test/controller.log#L180-L182)。

| 终局 / 曾成功 | 挂杯各 20 | 扫纸各 20 | 装盘各 20 | 合计各 60 |
|---|---:|---:|---:|---:|
| C0 原生 |5 / 5|12 / 12|10 / 17|27 / 34|
| C1 通用 |4 / 4|7 / 8|12 / 15|23 / 27|
| C2 任务 |6 / 7|9 / 9|10 / 14|25 / 30|

C2−C0 **−3.33 pp** [−15.00, +8.33]，9 救 11 损，p=.796875。C1−C0 −6.67 pp，C2−C1 +3.33 pp，p=.8469。C2 相对 C1 的共同成功 10 对首次达标平均早 116.5 块，p=.0586，但相对 C0 的共同成功 16 对平均晚 26 块 [−39.40, +95.00]。原生装盘已有 7/20 局达成后丢失，回退可在无跨局提示时发生。[逐局](../lifelong_memory/evidence/icl_ceiling_test/episodes.csv#L1-L6) · [计数](../lifelong_memory/evidence/icl_ceiling_test/summary.csv#L1-L13) · [差值](../lifelong_memory/evidence/icl_ceiling_test/contrasts.csv#L11-L13) · [配对与 12 项终局校正](../lifelong_memory/icl/audit_ceiling.py#L180-L245) · [设计](../lifelong_memory/ICL_CEILING_TEST.md#L9-L15)

<a id="verify"></a>
## 4　Fresh-GDN 末帧核验 · 540 次离线判断，未进 Step 3B

每臂复用 180 局 Support 的三视角末帧与原始指令，独立重开会话，无当前动作或历史轨迹。重点四任务为挂杯、装盘、螺母、扫纸。V0 关闭思考，V1 开启思考，V2 在 V1 上增加任务失败提示。三臂均用新会话，无法识别清空 GDN 的因果效果。提示参考过 Support 的失败模式，存在同源选择。[协议和预设门槛](../lifelong_memory/icl/VERIFY_PROBE_PROTOCOL.md#L3-L23) · [问题与提示](../lifelong_memory/icl/verify_probe_spec.py#L4-L26) · [逐例输出](../lifelong_memory/evidence/icl_verify_probe/episodes.csv#L1-L6) · [运行 f1cc1d8](../lifelong_memory/evidence/icl_verify_probe/audit.json#L1-L9) · [收尾日志](../lifelong_memory/evidence/icl_verify_probe/controller.log#L538-L541)

| 臂 | 重点失败召回 | 重点成功误报 | 重点未解析 /80 | 全体失败召回 | 全体成功误报 | 全体未解析 /180 | 全体平衡准确率 | 全体均秒 / 次 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 |30/30|44/50|0|77/78|88/102|0|56.22%|3.73|
| V1 |25/30|31/50|1|65/78|74/102|6|54.41%|13.45|
| V2 |24/30|26/50|2|59/78|64/102|9|55.47%|16.00|

主要指标保留所有真失败或真成功作分母，未解析不计作正确或误报。最低重点误报率仍为 **52%**，Wilson 95% 区间 [38.5%, 65.2%]，未过「全部解析、召回至少 50%、误报至多 5%」门槛。V2−V1 重点误报原比例差 −10 pp，双臂均可解析时为 −8.33 pp（48 对，p=.4316，Holm 后 1）。螺母误报从 10 降到 0，同时该任务 2 个失败全漏检，装盘误报从 8 增到 13。降误报与漏检、解析失败并存，未实测闭环纠错收益。[混淆矩阵](../lifelong_memory/evidence/icl_verify_probe/summary.csv#L2-L34) · [配对检验](../lifelong_memory/evidence/icl_verify_probe/contrasts.csv#L92-L111) · [评分代码](../lifelong_memory/icl/audit_verify_probe.py#L25-L100)

<a id="video"></a>
## 5　自身成功视频 · 技术冒烟通过，60 局闭环未达到扩展条件

每任务取 Support 历史成功前五例重新采集，10/10 在截断终点成功。另两段 24 块冒烟通过。D0 原生，D1 从另一任务、D2 从同任务的五条成功视频中依初态视觉相似度选一条。顶视视频没有显式动作 token。挂杯、装盘各用 2100–2109，三臂配对，共 10 个共享种子列。[采集上限](../lifelong_memory/ICL_VIDEO_PILOT.md#L31-L46) · [视频库](../lifelong_memory/evidence/icl_video_pilot/bank.csv#L1-L11) · [冒烟](../lifelong_memory/evidence/icl_video_pilot/stage_a_gate.json#L1) · [选片](../lifelong_memory/icl/video_pilot.py#L127-L157) · [运行 57f10b3](../lifelong_memory/evidence/icl_video_pilot/audit.json#L1-L12) · [日志](../lifelong_memory/evidence/icl_video_pilot/stage-b-controller.log#L59-L61)

| 终局 / 曾成功 | 挂杯各 10 | 装盘各 10 | 合计各 20 | 均墙钟秒 / 局 | 均视频预填秒 |
|---|---:|---:|---:|---:|---:|
| D0 |1 / 1|6 / 9|7 / 10|595.1|0|
| D1 |1 / 1|5 / 6|6 / 7|626.4|3.27|
| D2 |0 / 0|4 / 5|4 / 5|669.9|3.29|

D2−D0 **−15 pp** [−35, +5]，1 救 4 损，p=.375。D2−D1 **−10 pp** [−30, +15]，2 救 4 损，p=.6875。D1−D0 −5 pp，p=1。全部 60 局开局干净。视频两臂均 6,118 token、46 帧，但有效采样率均值 2.70 和 1.14 Hz。装盘 2100 的 [D1](../lifelong_memory/evidence/icl_video_pilot/openings.csv#L162-L165) 与 [D2](../lifelong_memory/evidence/icl_video_pilot/openings.csv#L202-L205) 原片分别有 84 和 768 帧。挂杯 2100 的相近目标被称为[黑](../lifelong_memory/evidence/icl_video_pilot/openings.csv#L2)、[蓝](../lifelong_memory/evidence/icl_video_pilot/openings.csv#L42)、[白](../lifelong_memory/evidence/icl_video_pilot/openings.csv#L82)。仅凭描述变化无法锁定 GDN 串扰。视频身份、时长、采样率混杂，整局墙钟还受轨迹长度影响。[分臂成本与结果](../lifelong_memory/evidence/icl_video_pilot/summary.csv#L1-L10) · [全部配对差](../lifelong_memory/evidence/icl_video_pilot/contrasts.csv#L2-L10) · [九项终局校正](../lifelong_memory/icl/audit_video_pilot.py#L135-L161) · [扩展门槛](../lifelong_memory/ICL_VIDEO_PILOT.md#L169-L175)

<a id="v21"></a>
## 6　ICL V2.1 · 400 局试点已收口，机制归因仍开放

**建库与联调。** 复用 V1 支持集，按层仅失败、混合、仅成功筛卡。报告记录 161/161 写入、131 种 lesson，4 任务 × 2 个冒烟种子 × 5 臂共 40 次首动作，均通过开局与复位。五臂相对原生首块不同数为 0、4、5、5、7，各 /8。联调中的三例数量或颜色差异是风险线索。此处依据[建库表](../lifelong_memory/ICL_V2_1_BANK_AND_SMOKE_AUDIT.md#L24-L41)和[联调摘要](../lifelong_memory/ICL_V2_1_BANK_AND_SMOKE_AUDIT.md#L95-L118)，本地证据目录未附该轮完整逐局数据。代码可核[卡片字段](../lifelong_memory/icl_v2/retriever.py#L167-L183)和[单块冒烟](../lifelong_memory/icl_v2/runner.py#L370-L399)。

**405 个文件如何形成 400 局。** [审计 JSON](../lifelong_memory/evidence/icl_v2_1/audit.json#L1-L16)的 `total_files` 是筛选前路径数。[审计代码](../lifelong_memory/icl_v2/audit_v2.py#L59-L90)先按清单筛种子再取交集。[执行器](../lifelong_memory/icl_v2/runner.py#L29-L40)将装盘初始化失败的 2213 全任务替换为 2220，[续跑](../lifelong_memory/icl_v2/runner.py#L461-L484)沿用已有复位通过的行。综合报告的站端只读核对确认，`lifelong-icl-v2_1/eval_manifest.json` 为 `ddd3e4b`，`eval/*/*.json` 中旧版 `c0f19a2` 151 个、新版 254 个，排除旧版挂杯 2213 五臂后，入表 **146 旧 + 254 新**，有效种子各 20 格。[两提交差异](https://github.com/YuxuanGao0822/Ora/compare/c0f19a2fe2b0b053a060de700b893b09186f5c10...ddd3e4b4912a43c04da3a3d47a7eeef0bd62d20a)仅涉及执行种子、清单与筛选、文档，未见策略变更。原报告列出的最终清单 SHA 不能覆盖全部逐局来源。

| 终局 / 曾成功 | 挂杯各 20 | 装盘各 20 | 投瓶各 20 | 扫纸各 20 | 总计各 80 | 注入局数 /80 |
|---|---:|---:|---:|---:|---:|---:|
| B0 原生 |5 / 5|13 / 17|18 / 20|8 / 8|**44 / 50**|0|
| B1 固定通用 |6 / 6|15 / 20|18 / 18|10 / 10|**49 / 54**|80|
| B2 门控随机 |6 / 6|12 / 17|19 / 20|9 / 10|**46 / 53**|53|
| B3 门控检索 |6 / 6|11 / 18|17 / 18|11 / 11|**45 / 53**|53|
| B3_always 强制检索 |6 / 6|12 / 17|17 / 18|13 / 13|**48 / 54**|80|

[逐任务汇总](../lifelong_memory/evidence/icl_v2_1/summary.csv#L1-L21)中 400 个开局均标为干净。B1 固定 93 token，表中的 retrieval_rate 统计有注入的比例，含通用文本。B2/B3 同为 11、11、17、14 局有注入。评分用[中心化视觉相似度，异指令库混合文本](../lifelong_memory/icl_v2/retriever.py#L112-L150)，默认按支持集留一第 35 百分位筛选，最多两卡、240 token。B2 按 B3 的门控和成败构成抽卡并近似匹配长度。强制检索取消阈值，可能同时改变覆盖率和张数。[分臂实现](../lifelong_memory/icl_v2/retriever.py#L262-L325) · [开局注入](../lifelong_memory/icl_v2/runner.py#L251-L275)

| 差值 | 挽救 / 退化 | 终局差 pp [95%] | 原始 p | 共同成功对数 / 首次成功块差 |
|---|---:|---:|---:|---:|
| B1−B0 |15 / 10|+6.25 [−6.25, +17.50]|.4321|34 / −8.3|
| B2−B0 |7 / 5|+2.50 [−5.00, +12.50]|.8438|39 / −6.4|
| B3−B0 |8 / 7|+1.25 [−6.25, +8.75]|1|37 / −4.6|
| 强制−B0 |14 / 10|+5.00 [−3.75, +12.50]|.3877|34 / −20.2|
| B3−B1 |8 / 12|−5.00 [−16.25, +5.00]|.5195|37 / −9.2|
| B3−B2 |7 / 8|−1.25 [−10.00, +7.50]|1|38 / +10.3|
| 强制−B1 |10 / 11|−1.25 [−10.00, +7.50]|1|38 / −17.2|
| 强制−B2 |14 / 12|+2.50 [−7.50, +12.50]|.8184|34 / −1.7|
| B3−强制 |5 / 8|−3.75 [−10.00, +2.50]|.4531|40 / +11.8|

[配对表](../lifelong_memory/evidence/icl_v2_1/contrasts.csv#L38-L46) · [区间与翻转](../lifelong_memory/icl_v2/audit_v2.py#L27-L52) · [按列汇总](../lifelong_memory/icl_v2/audit_v2.py#L143-L182)。四任务与总计共 45 项终局比较，未见多重校正。主张检索内容价值时优先看 B3−B2。强制−B2 缺等覆盖随机对照，强制−B1 还混入长度和形式。

**对原报告的三项修正。**

1. [「彻底消除」与「强特异性」](../lifelong_memory/ICL_V2_1_PILOT_RESULTS.md#L14-L21)证据不足。两轮任务、库、种子、通道同变。扫纸强制相对 B0 +25 pp [−5, +50]，7 救 2 损，p=.1797。相对 B1 +15 pp，p=.4531，相对 B2 +20 pp，p=.3438。[任务配对](../lifelong_memory/evidence/icl_v2_1/contrasts.csv#L29-L37)允许多种解释。去投瓶后 B1 和强制均为 31/60，B0 为 26/60。
2. [串扰 20/80、扫纸命中失败卡子集 5/9、装盘 6 次退化中 5 次回退](../lifelong_memory/ICL_V2_1_PILOT_RESULTS.md#L81-L89)来自文字诊断，现有本地三份汇总文件无法还原逐例联表。能直接核实的是强制检索装盘曾达标 17 局、终局 12 局，且相对 B0 有 6 次退化。两集合交集不能由边际计数确定。按注入后文本或命中分层也不能证明纠错路径，无法凭此排除串扰或锁定 GDN 原因。
3. 投瓶 B3、强制相对 B0 各少赢一局。[共同成功 17、16 对](../lifelong_memory/evidence/icl_v2_1/contrasts.csv#L20-L21)分别晚 0.4、3.2 块，未建立非劣或加速。[实现](../lifelong_memory/icl_v2/runner.py#L305-L335)把两臂夹爪闭合次数之和记为 regrasp_count，无法区分首次抓取、空抓与同物重抓。[单臂 mean_fsc](../lifelong_memory/icl_v2/audit_v2.py#L90-L116)包含后来丢失的成功。该汇总还在 opening_clean 字段缺失时默认真，复位另由[写盘路径](../lifelong_memory/icl_v2/runner.py#L503-L508)把关。完整性复查应以逐局字段为准。

<a id="pilot"></a>
## 7　单列先导 · M1–M4 物理与连续流

先导阶段改变物理条件、约束任务配置并允许部分仿真监督，与后来的原生 ICL 口径不同。这些结果不能并入 Wave 1 胜率。

| 阶段 | 设计与读数 | 解释边界及复核 |
|---|---|---|
| M1 物理与复位 | 四瓶，100–105 六个种子。原生 P0、干预 P1 在 128 块分别 3/6、2/6，192 块分别 6/6、5/6。24 局代码 `736e041`。另有六条固定指令带，物体入桶 21/24→18/24，两侧整局仍为 3/6 | 预算变化比两档物理的终局差更大。23 项测试通过包含物理回放，未作第二轮完整模型生成。[分组计数](../lifelong_memory/evidence/m1/report.json#L1-L425) · [逐局](../lifelong_memory/evidence/m1/episodes.csv#L1-L25) · [固定动作](../lifelong_memory/evidence/m1/validation.csv#L1-L8) · [测试日志](../lifelong_memory/evidence/m1/tests-full.txt#L47-L52) · [原报告](../lifelong_memory/M1_RESULTS.md#L40-L57) |
| M1.5 选档与恢复 | 80 局初筛 27 胜、40 局细筛 26 胜、120 局恢复与补充对照 72 胜。原生瓶、杯、盘各 10/10、10/10、7/10，首批强干预各档均 0/10。中间档 R1–4 各 5、8、6、7 胜 /10。R1 的 10 个场景高温探索合计 48/80，八次任一成功 10/10 | 同时增加温度与重试预算。没有跨局更新带来的单次受益证据。另 136 次固定回放、15 段 24 块冒烟不入分母。[各档](../lifelong_memory/evidence/overnight_m15_m4/calibration.csv#L1-L18) · [逐种子](../lifelong_memory/evidence/overnight_m15_m4/pass8.csv#L1-L11) · [冒烟](../lifelong_memory/evidence/overnight_m15_m4/smoke.csv#L1-L16) · [分期](../lifelong_memory/M1_5_M4_RESEARCH_RESULTS.md#L28-L41) |
| M2 动作与结果 | 探索中 518 段抓持，按场景留一，姿态 AUC .559，加入早期运动 .605。严格滑移对照仅 4 个场景、6 个负段，分别 .565、.546 | 运动特征发生于抓取后，不能视作执行前预测。正式库对同瓶仅保留最后一次符合条件的正段，3,815 正段中 2,014 也标记过 drop，B5 的成功段可出自整局失败。[分离度代码](../lifelong_memory/evaluation/calibrate.py#L140-L164) · [分场景](../lifelong_memory/evidence/overnight_m15_m4/separation.csv#L1-L21) · [严格口径](../lifelong_memory/evidence/overnight_m15_m4/slip_specific.csv#L1-L9) · [标签定义与局限](../lifelong_memory/M1_5_M4_RESEARCH_RESULTS.md#L116-L131) |
| M3–4 选择、巩固与修订 | 仅投瓶，六条各 30 局的流，六臂合计 1,080 局、723 胜。复位后读同臂同流历史，原生 B0 无历史。B3–B6 用事后仿真监督，动作引导还以真实位姿投影 | 各臂共享场景。统计单位至多六条独立流，预算与特权不齐。[设计](../lifelong_memory/overnight/protocol.py#L62-L83) · [更新](../lifelong_memory/memory/bank.py#L77-L128) · [36 个臂流覆盖](../lifelong_memory/evidence/overnight_m15_m4/coverage.csv#L1-L37) · [逐局复位与匹配](../lifelong_memory/evidence/overnight_m15_m4/steering_audit.csv#L1-L1081) · [开发至正式数据索引](../lifelong_memory/evidence/research_review/episode_index.csv#L1-L1321) |

| 正式方法 | 终局 /180 | 曾成功 /180 | 对 B0 的终局差 pp [流级 95%] | 秒 / 局 |
|---|---:|---:|---:|---:|
| B0 无历史 |123|141|参照|328.1|
| B2 原始历史 |124|140|+0.56 [−3.33, +5.00]|327.3|
| B3 文本 |124|141|+0.56 [−6.67, +8.33]|327.1|
| B4 动作结果近邻 |114|131|−5.00 [−7.78, −2.22]|382.6|
| B5 仅保留成功段 |115|126|−4.44 [−8.89, 0.00]|377.1|
| B6 巩固与修订 |123|141|0.00 [−5.56, +6.11]|381.5|

[整局均值](../lifelong_memory/evidence/overnight_m15_m4/means.csv#L290-L325) · [曾成功口径](../lifelong_memory/OVERNIGHT_M15_M4_REPORT.md#L141-L155) · [逐流与检验方法](../lifelong_memory/M1_5_M4_RESEARCH_RESULTS.md#L178-L193) · [再分析代码](../lifelong_memory/evaluation/research_review.py#L215-L249) · [记录的成本](../lifelong_memory/evidence/overnight_m15_m4/steering_groups.csv#L8-L43)

六流翻转检验中 [B4−B0](../lifelong_memory/evidence/research_review/paired_tests.csv#L242) p=.125，[B6−B0](../lifelong_memory/evidence/research_review/paired_tests.csv#L482) p=1，[B6−B4](../lifelong_memory/evidence/research_review/paired_tests.csv#L1562) +5.00 pp [−2.22, +12.22]，p=.375。15 个整体成功率对比 Holm 后均为 1。C3 区间 B6 23/30、B4 和 B0 各 18/30，但仅四条流在入口单独切换物理，B6 对 B4 的后四局相对首局恢复差 −6.25 pp [−37.5, +18.75]，尚无确证修订加速恢复。[阶段敏感性](../lifelong_memory/M1_5_M4_RESEARCH_RESULTS.md#L245-L260)

B6 有 10,058/34,560 块受引导，相对原生候选改了 3,409 块，但只有 393 块与候选内最高 log p 的 ID 序列不同。未选候选没有物理结果。等候选、同触发条件下的纯概率选择仍可解释大量变化，不能把全部差异记在历史内容上。[原始计数](../lifelong_memory/evidence/overnight_m15_m4/steering_groups.csv#L43) · [比较口径](../lifelong_memory/M1_5_M4_RESEARCH_RESULTS.md#L319-L327)

## 8　统计与解释风险复核

ARS 统计解释检查覆盖 **11/11**，依据现有材料识别风险，未重新推断显著性。

| 检查项 | 对研究判断的影响 |
|---|---|
| 1 分层反转、2 群体到个体 | 扫纸与装盘方向不同，保留各任务和挽救、退化数。总体差不代表每个场景 |
| 3 选择偏差、4 碰撞偏差 | 成功视频库、被命中卡、共同成功和注入后串扰子集均有条件筛选，不能还原移除经验的反事实 |
| 5 基率、6 回归均值 | 核验要同时看真败与真胜，棋盘无真胜。前轮差的任务在新种子改善不能单凭前后差归因 |
| 7 幸存者偏差 | V1 缺失未按失败填补，部分扫纸单列。核验未解析保留在主分母。V2.1 排除项按清单说明 |
| 8 多重搜索、9 分析路径 | 区分有 Holm 校正的检验和事后子集。固定短句与视频共用筛选种子。V2.1 扫纸与失败卡应视为待验证线索 |
| 10 相关与因果、11 反向因果 | 动作分叉、文字偏差不充分识别组件作用。物理失败也会触发冲突或修订，不能从失败局冲突多推断修订有害 |

**对下一步最有区分力的要求**是让同一失败场景的无历史重试、真实历史重试、等长打乱历史重试共享尝试与动作预算，并保留原本成功场景测误伤。若只超过首次尝试，额外机会仍足以解释差异。若超过无历史但与打乱历史相当，提示扰动仍足以解释。只有对两者都有稳定增量，才值得进一步定位经验内容在哪一步改变了有效控制。这是判读标准，未新增实验。
