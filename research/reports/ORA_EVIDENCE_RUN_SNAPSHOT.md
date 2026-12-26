# 运行证据快照｜Amax 上有哪些实际产物

[返回综合诊断](ORA_PERSISTENT_EXPERIENCE_EVIDENCE_SYNTHESIS.md) · [Wave 1](ORA_EVIDENCE_WAVE1.md) · [Wave 2–3](ORA_EVIDENCE_WAVE2_3.md) · [Wave 4 源码](ORA_EVIDENCE_WAVE4_CODE.md)

**固定截点为 2026-12-26 21:45:26 UTC+8。** Wave 4 的采集已完成，新版验收记录为 6/6。五个训练进程可见，其中 4.1.1 仅 Latent Fail 一臂在跑。检查的目录未见已落盘的训练权重或 Arena A 结果。后续进度以带新时间戳的记录为准。

## 1　核查范围与版本

ARS-Codex · Origin Skill `experiment-agent` · Origin Mode `validate` · Origin Date 2026-12-26 · Version Label `validation_v1` · Verification Status `ANALYZED` · 复现 `CANNOT_VERIFY`。

只读查看已经存在的文件、目录、进程、Git 记录和日志。没有重跑实验、加载权重验证输出、改动队列或同步运行目录。下文路径相对 Amax 的 `$ORA_RUNTIME`。`W/` 指 `lifelong-wave4-mem/`。文件清单和散列用于团队复核，服务器的逐局文件、图像、权重和活动日志不随报告入库。静态判读固定于 [801b0773 的 Wave 4 文件树](https://github.com/YuxuanGao0822/Ora/tree/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem)。

| 时间，12 月 26 日 UTC+8 | `lifelong-icl-v2/src` 的 HEAD 记录 | 能与何种证据对应 |
|---|---|---|
| 13:19:38 | [da1653ce](https://github.com/YuxuanGao0822/Ora/commit/da1653ced1416012f175a1fb37dab27a5db47e92) | 采集清单和 120 份元数据直接记录此 SHA。18:01 的 4.0 验收与 18:02 的三臂启动也在此时间段 |
| 19:27:46 | [c630a4ea](https://github.com/YuxuanGao0822/Ora/commit/c630a4ea7c91086b2061f0df0d21ad0d79de8ca9) | 19:28 旧原生潜向量验收，19:29 两个旧训练入口 |
| 20:02:55 → 20:18:56 | [00276ea7](https://github.com/YuxuanGao0822/Ora/commit/00276ea7c1eb68511b41342f109fea89eb6d0e87) → [090f5bf0](https://github.com/YuxuanGao0822/Ora/commit/090f5bf0d1da552241296f54ef9d16a98860917e) | 早期 4.1.1 验收文件时间 20:04，之后代码又变更 |
| 20:21:38 | [2a50bb53](https://github.com/YuxuanGao0822/Ora/commit/2a50bb530a3c8fd038b43db78519354fb6d96b72) | 最终验收文件时间 20:23，当前 4.1.1 训练日志本段从 20:24:01 开始 |
| 20:38:55 | [d7dce9ea](https://github.com/YuxuanGao0822/Ora/commit/d7dce9ea1ff20a5f39cc650eee751d105288ad20) | 核查时工作树版本。对比 801b0773，`ora/` 和 `research/lifelong_memory/` 下未见可执行代码变化 |

除文件直接带 SHA 的条目外，以上对应关系是按 reflog、日志起始时间与文件修改时间推断。运行中的 Python 进程可早于当前 HEAD。入口还使用外部 layout、模拟器及虚拟环境，仅凭仓库版本不能恢复整个运行环境。实际站点 `sim-v1/layout/ora/playground/stations/abc_da.py`、运行仓库对应文件和 [801b0773 站点](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/ora/playground/stations/abc_da.py#L492-L552) 的 Git blob 均为 `11bb032a3dc671fa9669f549bffc6811c41f9b7a`。这支持用该版本解释取帧语义，不能替代逐帧时钟实测。

<a id="bank"></a>
## 2　采集清单、训练分母和可见历史

原件为 `W/collect_manifest_pilot.json`、`W/bank_index.json`、`W/trajs/sweep_away_paper_scraps_from_table/seed-*-p*/meta.json`。核查 120 份元数据，ABC 版本为 `254140d84269579b9fda112be17b36b846449931`，最小 `saved_turns` 为 174。采集元数据全部记为 `train`，下表按 [4.1.1 实际筛选器](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L914-L941) 解释。

| 环境 | 场景 | 双胜 | 一胜一败 | 双败 | 胜局 | 败局 | 4.1.1 同场配对 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1000–1049 训练 | 50 | 11 | 25 | 14 | 47 | 53 | 25 |
| 1050–1059 验证 | 10 | 4 | 2 | 4 | 10 | 10 | 2 |
| 合计 | 60 | 15 | 27 | 18 | 57 | 63 | 27 |

- 按初始状态、三路初图 SHA-256 与提示的联合记录分组，恰有 60 组、每组 2 条。42 个场景至少成功一次。可观测起点相符，模拟器未记录的状态与整条动力学轨迹仍未核实。
- 训练的策略种子 0、1 分别有 22、25 胜。混合场景中分别有 11、14 次胜出。两次独立冷启动可产生相反结局，不能由配对顺序推得先败后学。训练目标不含 14 个双败场景，后者在随机失败池中贡献 28 条，超过全池的一半。
- 验证双胜为 1050、1051、1053、1055，双败为 1052、1054、1056、1057。1058 的胜局来自策略种子 1，1059 来自 0。因此全体 10 胜只来自 6 个场景，合格的同场失败条件只覆盖其中 2 个。该数由元数据与读取代码共同确定，日志只打印 `val_wins=10`。
- 63 个终局失败均只保存了前 160 个动作块。62 个共执行 768 块，1 个 733 块，保存比例分别约 20.8% 和 21.8%。有 1 个终局失败曾达到过成功条件。`saved_turns` 还包括非动作轮。**失败标签描述结局，不能定位失败发生在哪一帧。**

[采集截断](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/collect.py#L253-L286)发生在构造历史之前。训练和随机失败对照取自这一轨迹库，Arena 的 [实时失败](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/eval_arena_a.py#L253-L290) 可从整次尝试取样。两侧即使都抽 16 个位置，时间覆盖、场景难度和产生记录的策略也可能不同。另有独立的[动作开始时取帧问题](ORA_EVIDENCE_WAVE4_CODE.md#timing)。二者分别限制“看到了哪段失败”和“看到了哪个动作的后果”。

<a id="gates"></a>
## 3　验收记录的四个版本

| 文件，均在 W/ | 实际读数 | 结论边界 |
|---|---|---|
| `verify_stage4_0.json` | `ok=true`。s1000-p0 示范、s1001-p0 样本。3,932,160 个适配参数，KV 859，重置后 GDN 最大值 0，键梯度 0.000756。logit 平均差 0.017796，最大差 0.375，峰值 31.77 GiB | 已见 KV 留存和清零操作。35 个行动类词元与 479 个文本词元，行动 NLL 空前缀 0.84925、带记忆 0.90747。单例诊断 |
| `verify_latent_gate.json` | 旧原生路径 7/7，11,233,025 编码参数，18,112,512 LoRA 参数，49 词元，63/63 编码器参数对象有梯度，峰值 30.74 GiB | 同版本训练随后报错。短样例通过不能排除长训练时的状态异常 |
| `verify_w411_gates.json` | 早期 4.1.1 为 7/7，11,485,441 编码参数，Latent 49、Raw 508 词元，晚段 74/74，峰值 18.33 GiB | 已被改版。敏感度和划分检查 G7 属于这一版 |
| `verify_w411_final.json` | 最终文件标记 `all_gates_passed=true`。仅含下列六项，峰值 18.36 GiB | 结论限于当前验证函数筛选的样例与断言。与早期版本不能相加或互相补项 |

| 最终验收 | 直接读数 | 可以确认的范围 |
|---|---|---|
| G1 输入 | `rich_exp_v3_exact_1chunk`，`abc_oracle_terminal`。报表写 horizon 5、5 槽、4,096 词表、16 个转移，LoRA 18,112,512，编码器 13,066,881。Raw-Full 16 帧 966 词元，Raw-Matched 6 帧 144 词元 | 记录了本样例实际长度。Latent 的 32 槽连同包装为 49 词元。部分字段由代码填写，不能将全表当作独立断言 |
| G2 重复预填 | Z、KV 的两次最大差均 0，turn 0 | 此输入重复计算与新会话预填一致 |
| G3 早晚梯度 | 早段 Z 65.902779、GDN 7.292738、KV 0.007872。晚段 78/78，均值 0.324272 | 存在从动作损失到表征的可微路径。不同尺度的梯度之比不估计各通路的闭环贡献 |
| G4 隔离 | `fresh`、`released`、`exact_iso` 全真 | 通过脚本的重开样例，未覆盖所有跨局污染情形 |
| G5 合法位置分布 | 依次为平均 / 最大 KL。Latent 0.000811 / 0.001808，Raw-Full 0.001077 / 0.001711，Raw-Matched 0.001325 / 0.001741。三者 top-1 都为 5/5 | 单轮增量前向与重放一致度高。缺少长程自由解码的同等证据 |
| G6 无梯度前向 | `val_latent_act=0.8435`，`val_raw_full_act=1.2695` | 单个短样本的有限值检查，没有训练后或配对全验证集含义 |

[代码逐项核对](ORA_EVIDENCE_WAVE4_CODE.md)说明断言究竟比较了哪些张量，特别是 G2 没有逐窗检验真实重挂接，G4 没有第三个独立冷启动参考，G5 第一个位置含路由。未发现最终 JSON 内的闭环恢复、实时服务延迟或跨任务保持验收。

<a id="jobs"></a>
## 4　真实进度与未完成项

交叉查看 `W/logs/train-<名称>.log`、活动进程参数、`W/checkpoints/` 和队列。下列时间是截至截点每个进程最后一次可见进度的时间。进度列按日志原样保留，训练中的损失不作为验证结果。

| 作业 | 训练集和路径 | 最后记录 | 已报告进度 | 峰值 GiB | 截点状态 |
|---|---|---|---|---:|---|
| `pilot_memless` | 47 胜，仅全注意力 LoRA | 21:16:17 | 第 1/3 轮 40/47，更新 10/36 | 42.5 | 进程在 |
| `pilot_rand_mem` | 同批，随机胜局 KV | 21:41:48 | 第 1/3 轮 40/47，更新 10/36 | 42.8 | 进程在 |
| `pilot_roma_mem` | 同批，相关胜局 KV | 21:42:11 | 第 1/3 轮 40/47，更新 10/36 | 42.8 | 进程在 |
| `pilot_memless_all_lm` | 47 胜，全注意力与递归层适配，无记忆 | 21:43:57 | 第 1/3 轮 24/47，更新 6/36 | 45.0 | 进程在 |
| `pilot_native_latent` | 旧原生潜向量 | 约 19:34 | 卷积状态写回触发 `Inplace update to inference tensor outside InferenceMode` | — | 失败，截点未见活动进程 |
| `w411_latent_fail` | 25 对，4.1.1，首败条件的离线近似 | 21:44:59 | 第 1/4 轮 8/25，更新 2/25 | 38.6 | 进程在 |

- 4.1.1 [训练循环](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L1035-L1098) 按轮结清累积梯度。若每轮完整处理 25 条，代码推算将更新 28 次，日志调度分母为 25。不能靠分母预计完工时点。
- `W/logs/run_gpu6_phase_a.sh` 在 `set -euo pipefail` 下先起 `w411_latent_fail`，正常返回后才会起 `w411_raw_fail`。截点未见后者日志或进程。`w411_memless_fail`、`w411_rand_latent_fail` 和可选的 `w411_raw_matched_fail` 有实现，在所查队列与目录中未见已启动的证据。另行作业的可能性不能由本目录排除。
- `W/checkpoints/` 下有作业目录，截点未发现文件。未见 `W/arena*` 产物。未裁决任何训练后效果，未把旧批与新批拼成一组消融。

### 两份初始化验证读数

1. 18:38:10，旧 `pilot_roma_mem`。Empty 0.9735、相关胜局 1.0056、随机胜局 1.0059，相关相对两基准的 NLL 降低量分别为 −0.0321、+0.0003。其验证源和候选规则与 4.1.1 不一致。
2. 21:04:31，`w411_latent_fail` 的 `epoch0_init`。全体 Empty 0.9735、静态胜局 0.9778、随机失败 0.9778。两条同场子集上，Fail 1.0011，日志配对降低量分别为 −0.0048、−0.0001。按显示精度反推，两条对应的 Empty 约 0.9963、随机失败约 1.0010。全体与子集不能直减。详见[实现中的分母](https://github.com/YuxuanGao0822/Ora/blob/801b0773c1977ac0b162fdb2b4f3c03195647156/research/lifelong_memory/wave4_mem/wave4_1_1.py#L975-L1024)。

两份记录均早于相应的权重更新。具有相同的全体验证 Empty 均值不足以证明其余各项面对同样的输入、历史、分母和训练流程。

<a id="history"></a>
## 5　早期运行的站端交叉证据

以下台账保留中断与旧版记录。各行只算一次来源，不能因为报告、日志和 CSV 同时存在就增加样本量。

| 阶段 | 现场文件与确认内容 | 在综合结论中的处理 |
|---|---|---|
| 12 月 24 日 Exp-ROMA | `lifelong-exp-roma/logs/controller.log`，`A2/manifest.json`、`A4/manifest.json`。0154781 的联调之后首次采集进程退出码均为 1。[bfc4f78b](https://github.com/YuxuanGao0822/Ora/commit/bfc4f78baf3359a05478bb66408ccaac3506a057) 于 12:00:52 重启装盘任务，40 场景各 2 次，A2、A4 分别成功 46/80、30/80。14:39:48 采集完成，进入 A2 训练，四个训练退出码均为 −15 | 这是训练前的采集轨迹。保留观察差，不推断任何训练后改善，也不把初始计划的 240 局计入结果 |
| 12 月 25 日 ICL V2 | `lifelong-icl-v2/logs/eval-controller.log` 于 23:29:13 显示 320/320 待做，`logs/eval-gpu3.log` 可见 `ConnectionResetError`。在该目录未见成套评测文件 | 不把 320 当已完成量，单卡错误也不能解释全部中断原因 |
| ICL V2.1 | `lifelong-icl-v2_1/eval_manifest.json` 记 ddd3e4b。`eval/*/*.json` 中 151 条 c0f19a2、254 条 ddd3e4b。按清单剔除挂杯种子 2213 的五个旧臂，实际 146 + 254 = 400 | [归档与入表规则](ORA_EVIDENCE_WAVE1.md#v21)一致。任务和种子有后续复用 |
| Wave 2 | `lifelong-wave2-probes/fold_probe_summary.json`、`final_vis_summary.json` 与 `lifelong-wave2-kv-video/eval_manifest.json`。视频清单 b74efa0，2 任务 × 20 场景 × 4 臂 | 结合[归档逐项表](ORA_EVIDENCE_WAVE2_3.md#probes)区分探针与闭环 |
| Wave 3.1 | `lifelong-wave3-verifier/hidden_probe_summary.json`、`lora_cv_summary.json`、`lora_cv/fold_0.json` 至 `fold_4.json`。4,105 维 reg50 合并 AUROC 0.9306、阈值 0.8203。5 折 LoRA 均 3,932,160 可训参数 | 见[配置差别](ORA_EVIDENCE_WAVE2_3.md#wave31)。有部署文件 `emv_linear_head_reg50.npz`，逐例折外文件仅见 reg10。旧报 4,096 维 reg50 的 0.9305 另列 |
| Wave 3.2 | `lifelong-wave3-emv-fold/eval_manifest.json` 记 b04735f，工作点 0.821。`eval/*/E2-*.json` 中命中挂杯 25、装瓶 4、翻杯 40 次 | [69 次事件涉及 39 局](ORA_EVIDENCE_WAVE2_3.md#wave32)，分母有别于终局对比的 60 对。重开会话时环境未回初态 |

## 6　供复核的文件指纹

以下为截点核查期间的 SHA-256。只列相对稳定的清单和验收文件。对仍在追加的训练日志以上述时间、字段和数值定位。文件散列能核对文件是否相同，不能校验其数值是否正确。

| W/ 下的文件 | SHA-256 |
|---|---|
| `collect_manifest_pilot.json` | `22568636f9ec52ef13f54cbf9f8e4d718d02ba71302fd16ee29f2d9b81fb08fc` |
| `bank_index.json` | `0eb37737d9ac77bd1870f832cf20fbe4493e8878d15e202c6698d7e3c3be3392` |
| `verify_stage4_0.json` | `0c85d35291d62161f73a346bd451b4957cc86ac350156bb11aebfedbdb869af3` |
| `verify_latent_gate.json` | `6a4ee36dba795ace134383c354e65caadff974d892c25f86b26df4b157ead81a` |
| `verify_w411_gates.json` | `d43f88437506180d364d257e53aa23a81224808133caf09b7211d5fcbc243049` |
| `verify_w411_final.json` | `44b8360b0f1b15c818784154f43b4ea1c90f2a18d429da333cd28ea73116f43a` |
