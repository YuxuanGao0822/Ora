## Material Passport

- Origin Skill / Mode：ARS-Codex `academic-research-suite` / experiment-agent，run → validate。
- Origin Date：2026-12-25；Version：Step 4 video pilot v1。
- Verification Status：**ANALYZED**。Amax 实测及内部一致性审计；未独立复跑完整 60 局。

# Step 4：自身成功轨迹视频 ICL 配对试点

**判定：No-Go：当前配置不进入扩大验证。** 60/60 局完成。汇总 D2−D0 为 **-15.00 pp**（95% block bootstrap CI [-35.00, 5.00]，精确双侧 p=0.3750）；D2−D1 为 **-10.00 pp**（CI [-30.00, 15.00]，p=0.6875）。

**原生视频链路已经接通，但本轮没有获得闭环净增益。** D0/D1/D2 终局成功分别为 **7/20、6/20、4/20**。D2 相对 D0 挽救 1 局、退化 4 局；挂杯和装盘的成功率差分别为 −10 pp、−20 pp。相对 D1 也没有优势。区间较宽且包含零，不能宣称已证明稳定伤害，更不能将这个小试点推广成“所有视觉经验无效”；但这些结果不支持按当前配置直接扩大样本。

## 设计与执行

两任务各 10 个诊断 seed `2100..2109`，策略 seed `0`，三臂严格配对，每局原生预算 `768` 块。D0 为 Native B0；D1 检索另一任务成功视频；D2 检索同任务成功视频。D1/D2 都按初始三视图冻结视觉特征余弦选一条，使用相同 `6144` 视频 token 上限、原生任务指令和字面 `follow the demo`。冻结 Ora-BF16、FSQ、ABC；没有训练、人工示范、Query 入库或模拟器特权信息输入。当前原生本体观测与三视图仍按官方接口使用。

视频适配器只替换解码输入：顶视 RGB 帧包 → 官方 `plan_chat_video` 与 BICUBIC antialias resize → `adapter.prepare_text_prefix` → 官方 `Policy.prepare_media` 内的 `eviction_step_ranges` → `SglangSession.infer_chat` → `HFSession` 的固定 base、逐段 prefill/evict → 原生 `stream.infer()`。`ora/`、`serving/` 与既有 HFSession 源码未改。

经验视频每块保存一张顶视图，最后使用终局帧，名义采样率 6 Hz；视频中不包含显式 FSQ 动作 token。30 Hz 指原生动作时间轴，不代表模型墙钟实时吞吐。

运行 SHA：`57f10b303f0500fc569ebc9c2a530c2fba2118e3`；审计 SHA：`82c2feb9da1b86680a17d154f2e95efdd84c4cdc`。审计再次确认两版本间运行依赖源码没有差异。先本地修改并推送 GitHub，再同步 Amax `lifelong-icl-video/src` 核对 HEAD 后执行。SSH 全程复用 `~/.ssh/cm-amax`；本地推送经 HTTP/1.1 重试恢复，Amax 审计同步在直连失败后使用临时 SSH SOCKS 转发，拉取后已取消。所有运行产物在 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-video/`。

Stage A 的 10 条采集闭环于 20:34:57–20:47:40 完成，两局冒烟于 20:47:40–20:48:23 完成。Stage B 的原生闭环为 20:51:32–22:03:32，约 72 分钟；初始化和冻结清单复核另计。全部时间为 2026-12-25 CST。仅通过既有 `followup-01/run_card.py` 使用 GPU 1/3/4/5/6，每卡两 lane。

## 成功经验库与冒烟

Amax 上帧包适配单测 2/2 通过，包含全帧、稀疏、单帧和缩放四组对照。使用可控解码源与官方 decode_chat_video 比较 frames/timestamps 字节；这是均匀帧包采样和缩放的一致性检验，不声称与任意有损视频编码的解码像素相同。

运行结束后，Amax 上帧适配和既有配对统计单测合计 **10/10 通过**，覆盖共享种子列重采样、精确符号枚举、共同成功掩码和空抽样处理。原始日志见 [audit_unit_tests.log](evidence/icl_video_pilot/audit_unit_tests.log)。

每任务按 Support seed 升序取前五条历史成功局，重新运行 B0；截断上限为 `min(历史 total_chunks, 历史 sustained_success_chunk+18)`。10/10 本次终局成功，无候选替换。这是截断时的终局成功，并不证明此后无限保持成功。

|任务|Support seed|采集块/帧|本次首次成功块|本次稳定成功块|
|---|---|---|---|---|
|挂杯|1000|79|61|61|
|挂杯|1005|278|260|260|
|挂杯|1007|84|48|66|
|挂杯|1008|768|122|759|
|挂杯|1011|108|90|90|
|装盘|1000|76|58|58|
|装盘|1001|768|320|766|
|装盘|1002|768|282|761|
|装盘|1004|297|181|284|
|装盘|1005|745|119|727|

两局 smoke 使用独立 seed `9000`，每任务 24 块，均通过 think 闭合、连续动作、KV eviction 和完整 reset 检查。它们只检验接口，不用于选择参数或估计成功率。

|任务|峰值 GiB|视频 tokens|chat 后常驻 tokens|开局总耗时 s|
|---|---|---|---|---|
|挂杯|17.99|6118|1381|8.25|
|装盘|18.01|6118|1542|16.92|

两局中间段前填后、末段生成前常驻 tokens 分别为 913 / 913；分段前填耗时分别 1.79 / 3.23 s。开局总耗时还包含准备及文本生成，不能与纯 prefill 耗时混用。显存为 PyTorch 单进程 allocated 峰值，整卡采样另存 gpu_live.csv。正式试点保留每卡两 lane。

## 闭环成功率

|任务|臂|n|final_success|ever_success|开局完整|上下文耗尽|
|---|---|---|---|---|---|---|
|挂杯|D0|10|1/10 (10.0%)|1/10 (10.0%)|10|0|
|挂杯|D1|10|1/10 (10.0%)|1/10 (10.0%)|10|0|
|挂杯|D2|10|0/10 (0.0%)|0/10 (0.0%)|10|0|
|装盘|D0|10|6/10 (60.0%)|9/10 (90.0%)|10|0|
|装盘|D1|10|5/10 (50.0%)|6/10 (60.0%)|10|0|
|装盘|D2|10|4/10 (40.0%)|5/10 (50.0%)|10|0|
|汇总|D0|20|7/20 (35.0%)|10/20 (50.0%)|20|0|
|汇总|D1|20|6/20 (30.0%)|7/20 (35.0%)|20|0|
|汇总|D2|20|4/20 (20.0%)|5/20 (25.0%)|20|0|

|臂|原生 done 局数|done 但终局失败|曾成功但终局失败|
|---|---|---|---|
|D0|2|0|3|
|D1|2|1|1|
|D2|1|1|1|

成功只依据官方已完成动作块的终局指标；模型主动 done 不被自动视为成功，所有提前失败均计入固定分母。

## 配对差与统计不确定性

所有差值为前臂减后臂。相同 seed 跨任务作为一列，10 列共同重采样 20,000 次；精确符号翻转也以共享种子列为单位。终局成功九个对比同时给出 Holm 校正；其他指标为描述性探索。分组依赖、区间与精确检验的不同构造均保留，不能只选择更有利的一项。

|任务|对比|挽救/退化|Δ final (pp)|95% CI (pp)|精确 p|Holm p|Δ ever (pp)|
|---|---|---|---|---|---|---|---|
|挂杯|D2−D0|0/1|-10.00|[-30.00, 0.00]|1.0000|1.0000|-10.00|
|挂杯|D2−D1|0/1|-10.00|[-30.00, 0.00]|1.0000|1.0000|-10.00|
|挂杯|D1−D0|1/1|0.00|[-30.00, 30.00]|1.0000|1.0000|0.00|
|装盘|D2−D0|1/3|-20.00|[-60.00, 20.00]|0.6250|1.0000|-40.00|
|装盘|D2−D1|2/3|-10.00|[-50.00, 30.00]|1.0000|1.0000|-10.00|
|装盘|D1−D0|1/2|-10.00|[-40.00, 20.00]|1.0000|1.0000|-30.00|
|汇总|D2−D0|1/4|-15.00|[-35.00, 5.00]|0.3750|1.0000|-25.00|
|汇总|D2−D1|2/4|-10.00|[-30.00, 15.00]|0.6875|1.0000|-10.00|
|汇总|D1−D0|2/3|-5.00|[-25.00, 15.00]|1.0000|1.0000|-15.00|

共同终局成功对的 Δfsc 指首次成功块差，负数代表前臂更早。该子集由两个臂的结果决定，只能作条件描述，不是总体加速估计。空 bootstrap 抽样不填零。

例如 D2−D1 的共同成功只有 2 对：Δfsc 为 −49 块，百分位 CI 不含零，但精确符号翻转 p=0.5。两种构造在极小样本中可以不同，不能据此宣称稳定加速。挂杯没有共同成功对，效率保持未定义。全部 ever_success 的 CI/p 和其他效率指标见 [contrasts.json](evidence/icl_video_pilot/contrasts.json)。

|任务|对比|共同成功 n|Δfsc|95% CI|精确 p|空 bootstrap 次数|
|---|---|---|---|---|---|---|
|挂杯|D2−D0|0|—|[—, —]|—|20000|
|挂杯|D2−D1|0|—|[—, —]|—|20000|
|挂杯|D1−D0|0|—|[—, —]|—|20000|
|装盘|D2−D0|3|10.67|[-36.00, 76.00]|1.0000|590|
|装盘|D2−D1|2|-49.00|[-77.00, -21.00]|0.5000|2154|
|装盘|D1−D0|4|52.25|[-18.50, 132.75]|0.3750|151|
|汇总|D2−D0|3|10.67|[-36.00, 76.00]|1.0000|590|
|汇总|D2−D1|2|-49.00|[-77.00, -21.00]|0.5000|2154|
|汇总|D1−D0|4|52.25|[-18.50, 132.75]|0.3750|151|

## 视频消耗与真实开局

40 个视频臂的视觉 tokens 范围为 6118–6118；实际采样帧数 46–46，有效采样率 0.36–3.63 Hz。中间段前填后的常驻 token 范围 913–913；chat 结束后为 1325–1533。

|臂|视频 tokens 均值|prefill ms 中位数|开局总 ms 中位数|实际 fps 均值|峰值 GiB 均值|整局 wall s 中位数|
|---|---|---|---|---|---|---|
|D0|0.00|0.00|—|—|18.67|609.13|
|D1|6118.00|3233.00|11944.72|2.70|18.95|618.72|
|D2|6118.00|3222.83|11400.47|1.14|19.31|640.23|

正式 60 局单进程 allocated 峰值最大为 22.51 GiB。整局墙钟同时包含前填开销、动作轨迹与后续思考差异，不能解释成纯前填成本。

以下固定展示每任务 seed 2100 的三臂开局前 300 个字符，不按结果选择；全文在 `openings.json/csv`。词面提及 demo/demonstration/video/clip/example 只是诊断，不等于理解示范的证据。

**挂杯 / D0 / seed 2100**

```text
I'll hang all three mugs by their handles on the central rack, engaging each handle with a peg before releasing. I'll start with the black mug `{"bbox_2d": [732, 464, 812, 530], "label": "black mug", "camera": "base_0_rgb"}` on the tabletop to the rack's right, using my right gripper to carry it ove
```

**挂杯 / D1 / seed 2100**

```text
I'll hang all three mugs by their handles on the central rack, engaging each handle with a peg before releasing. I'll start with the blue mug `{"bbox_2d": [741, 464, 812, 530], "label": "blue mug", "camera": "base_0_rgb"}` on the tabletop, using my right gripper to acquire it for hanging. I'll stage
```

**挂杯 / D2 / seed 2100**

```text
I'll hang all three mugs by their handles on the central rack, engaging each handle with a peg before releasing. I'll start with the white mug `{"bbox_2d": [728, 464, 812, 577], "label": "white mug", "camera": "base_0_rgb"}` on the tabletop to the rack's right, using my right gripper to carry it ove
```

**装盘 / D0 / seed 2100**

```text
I'll load the four plates lying on the tabletop beside the dish rack in order: white plate 1 at `{"bbox_2d": [576, 530, 701, 685], "label": "white plate 1", "camera": "base_0_rgb"}`, white plate 2 at `{"bbox_2d": [723, 577, 848, 732], "label": "white plate 2", "camera": "base_0_rgb"}`, white plate 3
```

**装盘 / D1 / seed 2100**

```text
I'll load the four plates lying on the tabletop beside the dish rack in order: white plate with a black geometric rim `{"bbox_2d": [580, 375, 710, 518], "label": "white plate with a black geometric rim", "camera": "base_0_rgb"}`, white plate 1 `{"bbox_2d": [576, 530, 705, 685], "label": "white plate
```

**装盘 / D2 / seed 2100**

```text
I'll load the four plates lying on the tabletop beside the dish rack in order: white plate 1 at `{"bbox_2d": [576, 536, 701, 685], "label": "white plate 1", "camera": "base_0_rgb"}`, white plate 2 at `{"bbox_2d": [723, 577, 848, 732], "label": "white plate 2", "camera": "base_0_rgb"}`, black geometr
```

|臂|词面提及 demo 等|总数|
|---|---|---|
|D0|0|20|
|D1|0|20|
|D2|0|20|

**40 个视频臂没有显式词面提及 demo 等；这不能证明模型没消费视频，也不能证明它理解了示范。** 分段记录证实视频 tokens 确实进入原生前填。已核看的 seed 2100 中，挂杯同一初态的相近目标位置被三臂分别称为 black、blue、white；装盘 D0 和 D2 的计划很接近，但终局不同。可确认生成内容发生变化，尚不能把这些文字当作成功动作迁移的证据。

时间采样密度也是实质限制：装盘 seed 2100 的 D1 选中 84 帧挂杯源视频，D2 选中 768 帧装盘源视频，二者都保留 46 帧。汇总有效采样率均值分别为 D1 2.70 Hz、D2 1.14 Hz。因而 D2−D1 检验的是两套检索视频干预的整体差异，不能把差异单独归因于任务相关性或预训练对齐程度。

## 审计与判定边界

60/60 唯一单元，60/60 完整复位，60/60 同种子三臂初态完全一致（原生 prompt、三图 SHA256、20 维本体状态）；逐块日志重算 final/ever success 一致。24,812 个冻结文件前后大小及 SHA256 完全一致。五个卡进程均正常退出；GPU 1/3/4/5/6 均恢复 **79,872 MiB**，未修改或停止 reserve_v2.py。

运行前固定 Go 仅表示值得扩大独立种子验证：技术与审计全部通过，汇总 D2−D0 和 D2−D1 都至少 +10 pp，且两任务对两参照都无负差。它是资源决策门槛，不是统计显著性或突破声明。

本轮是两个已选择任务、10 个共享诊断种子的试点。2100..2109 已用于此前诊断，不能称为全新最终测试集；没有跨策略种子或跨模型验证。成功经验的选择限制结论适用范围；共同成功效率存在结果条件化；长视频在 token 预算下明显降采样，当前结果不能概括所有视频时序分辨率。D1/D2 同 token 预算和调用链，但视频身份、持续时间与时间戳仍不同；本轮不能单独识别 GDN 的机制性作用。

ARS 统计解释审查 **11/11 已核对**：分任务与汇总方向均报告，未以汇总替代个体推断；成功库的选择范围、共同成功条件化的 Berkson/collider 风险明确；各臂基率与固定分母齐全；使用同期配对 D0，未将跨研究基线变化解释为改进；60 局含全部失败，无存活者删样；九个终局对比全部展示并作 Holm 校正，避免选择有利检验；协议与资源判定门槛在运行前固定，终止类型拆分仅作描述诊断；不从文字变化推断 GDN 机制；Support 在 Query 前生成、按初态检索，无结果反向入库。零效应或退化 bootstrap 不构成等效证明。

**下一步决策：停止当前“整条成功视频、6144 tokens、单条视觉近邻”配置的扩量。** 若另行继续这一方向，应先用可控的同源视频对照区分时间采样密度、动作顺序和源场景干扰；本轮不执行额外实验。原生接口可用已经得到证据，经验表示能否迁移仍需新的区分性证据。

证据入口：[审计](evidence/icl_video_pilot/audit.json)、[逐局 CSV](evidence/icl_video_pilot/episodes.csv)、[成功率](evidence/icl_video_pilot/summary.csv)、[全部配对统计](evidence/icl_video_pilot/contrasts.json)、[配对明细](evidence/icl_video_pilot/pairs.csv)、[完整开局原文](evidence/icl_video_pilot/openings.json)、[成功经验库](evidence/icl_video_pilot/bank.json)、[冒烟逐段记录](evidence/icl_video_pilot/smoke.json)、[冻结检查](evidence/icl_video_pilot/freeze_check.json)、[GPU 归还](evidence/icl_video_pilot/gpu_after.json)。完整 token 与逐块轨迹保留在 Amax 的 `episodes/` 和 `chunk_log/`。
