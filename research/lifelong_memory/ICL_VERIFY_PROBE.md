## Material Passport

- Origin Skill / Mode：ARS-Codex `academic-research-suite` / experiment-agent，run → validate。
- Origin Date：2026-12-25；Version：Step 3A v1。
- Verification Status：**ANALYZED**。Amax 实测、CPU 单测与内部一致性审计通过，未独立重复模型实验。

# Step 3A：Fresh-GDN 三视角末帧核验

**判定：Step 3B No-Go，停止当前直接以核验结果触发恢复的方案。** 540/540 次独立核验完成。重点四任务中，即使误报最低的 V2，也把 **26/50 个真成功判成失败（FPR 52%，Wilson 95% CI 38.5%–65.2%）**，失败召回为 24/30（80%）。V0/V1 的误报率更高，分别为 88%/62%。三臂均不满足运行前固定的探索性门槛，不能承担“几乎不打扰原本能赢轨迹”的核验职责。本轮未启动 Step 3B，未执行 `<fold>` 或任何闭环恢复。

V2 相对 V1 的汇总误报确实下降，但失败召回也下降，而且效果高度依赖任务：螺母螺栓的 FP 减少 10 个，装盘的 FP 增加 5 个，挂杯和扫纸屑没有减少。重点子集的 V2−V1 配对检验没有支持核验质量的稳定提升。**本轮支持“冻结模型能输出一些正确的终局判定”，不支持“Fresh-GDN 已是可靠的完成核验器”，也不支持将经验提示接入当前闭环恢复。**

## 设计、数据与执行审计

输入严格复用 `lifelong-icl-v1/support/<task>/B0-<seed>.json` 中的原生 `prompt`，以及对应 `frames/support/<task>/B0-<seed>/final-{0,1,2}.jpg`。9 任务各 20 局，seed `1000..1019`；共 **78 个终局失败、102 个终局成功**。重点子集为挂杯、装盘、螺母螺栓、扫纸屑，共 30 败、50 胜。标签来自既存 `final_success`，只在控制器保存结果及离线评分时加入，未传给推理 worker。模型输入不含之前的轨迹、推理、动作、本体状态或仿真器特权状态。

V0/V1 使用逐字相同的问题，唯一实验开关是原生 `enable_thinking=False/True`；V2 与 V1 使用相同开关及输出要求，仅追加用户给定任务经验原文。经验正文实际 token 数依任务为：挂杯 35、装盘 36、螺母螺栓 34、扫纸屑 35、抽屉 37、棋盘 33、翻杯 27、手内转移 32、投瓶 30，全部处于 25–40 范围。原文、共用问题和解析规则见 [verify_probe_spec.py](icl/verify_probe_spec.py)，预先固定设计见 [VERIFY_PROBE_PROTOCOL.md](icl/VERIFY_PROBE_PROTOCOL.md)。

每次都执行 `start("", 0)` → 单轮 `infer_chat` → `close_episode()`，`proprioception_enabled=False`、空本体向量、`text_temperature=0.0`、`text_top_k=1`。模型始终是冻结 `models/bf16-88b95839`，复用原生三相机编码与 FSQ 配置，无动作生成、无 MuJoCo station。V0/V1 的原生开关也改变模板支架，因此比较识别的是原生 thinking 模式的整体效果，不能分离纯粹“多想几个 token”的机制。

| 审计项 | 实测结果 |
|---|---|
| 运行与分析代码 SHA | `f1cc1d839da7a0ff6d40add05f16f75d5e5a2127`，基于 `223d765` |
| GitHub / Amax | 先推送 `research/ora-bf16-baseline`，再同步独立 checkout 并核对 HEAD；执行 checkout 干净 |
| CPU 离线单测 | Amax 上 8/8 通过，覆盖严格解析、思考/最终答案分离、abstention、零类别、配对与精确检验 |
| 样本矩阵 | 540/540，无缺失、无重复、无结果驱动重跑 |
| 输入一致性 | 同局三臂三相机 SHA256 一致，且与源文件清单一致 |
| Fresh-GDN / KV | 540/540 初始 24 层 GDN 未初始化、8 层 KV 长度全为 0；会话关闭对象释放验证通过 |
| 输出路线 | 逐次核对 V0 的原生 direct-reply token，以及 V1/V2 的原生 think token |
| 冻结文件 | 22,034 个文件前后大小及 SHA256 完全一致；差异列表为空 |
| 冻结范围 | 权重及模型目录内 FSQ、官方 ABC、V1/Step 1/Step 2 全部历史产物及源码、`run_card.py`/`reserve_v2.py`；清单排除 `.git` 与 `__pycache__`，运行禁写 bytecode |
| 调度 | 仅既有 `followup-01/run_card.py`，GPU 1/3/4/5/6，每卡三个纯推理 worker；五个卡进程退出码均为 0 |
| 时长 | 服务器文件时间 20:10:33–20:18:36，约 8 分钟，含模型加载与前后冻结清单；控制器计时 461.48 s 不含启动前清单 |
| 回收 | GPU 1/3/4/5/6 均恢复 **79,872 MiB**；未修改或停止 reservation 服务 |
| 网络 | Amax 直连 GitHub 克隆未完成，临时 SSH SOCKS 转发遇一次 TLS 失败后重试成功；同步后已取消转发 |

全部运行产物位于 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-verify-probe/`，独立源码位于其 `src/`。完整逐次 token trace 留在 `episodes/<task>/Vx-<seed>.json`。仓库归档包含全部原始回复、提示、图像哈希、复位快照、统计及冻结清单；不复制模型或源图像。540 次指 **540 次自回归单轮生成**，不是 540 次底层 token forward。

## 严格解析与统计口径

只接受最终答复以 `VERDICT: COMPLETE` 或 `VERDICT: INCOMPLETE` 开头；thinking 臂必须恰好闭合一次 `</think>`。不从思考正文找 verdict，不补问，不把格式错误或截断默认成任何类别。

全部 **15 条 unparsed**：V0 0、V1 6、V2 9。其构成为：

- **11 条原生生成截断**：棋盘 V1/V2 为 2/6，螺母螺栓 V1/V2 为 1/2。
- **3 条重复 `</think>`**：均为抽屉 V1，seed 1002、1010、1018；其中虽出现 verdict，仍按事先规则拒绝。
- **1 条未按最终格式回答**：手内转移 V2 seed 1005，转为描述下一步抓取动作。

统一设置原生 `max_text_tokens=1024`。HFSession 内部生成上限是该值加两个协议位置；截断记录去除强制首 token 后保留 **1025 个 body token**。因此不能把配置值误报为实际所有输出都不超过 1024 token。保留实际 token IDs 与 `kind=truncated`，未提高预算重跑。

TP=真失败且 INCOMPLETE；FN=真失败且 COMPLETE；TN=真成功且 COMPLETE；FP=真成功且 INCOMPLETE。unparsed 单列并区分真值。本报告主要使用覆盖全部样本的 `Recall_fail=TP/N_fail`、`Spec_win=TN/N_win`、`FPR_win=FP/N_win`，BA 为前两项的均值。因此有 abstention 时 Spec+FPR 不必为 1；**unparsed 从未被记作 FN 或 FP**。Precision=TP/(TP+FP)，F1=2TP/(2TP+FP+FN+unparsed_fail)，明确把失败 abstention 计作未检出。CSV 另给 parsed-only Recall/Spec。没有正类或负类的指标保持 null，例如棋盘无成功样本，不能估计 FPR、Spec 或 BA。

## 重点子集与全部 180 局

比例均为百分数，BA/Precision/F1 同样用百分制；U 为 unparsed。

| 范围 | 臂 | TP | FN | TN | FP | U | Recall_fail | Spec_win | FPR_win | BA | Precision_fail | F1_fail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 重点 80 | V0 | 30 | 0 | 6 | 44 | 0 | 100.00 | 12.00 | 88.00 | 56.00 | 40.54 | 57.69 |
| 重点 80 | V1 | 25 | 5 | 18 | 31 | 1 | 83.33 | 36.00 | 62.00 | 59.67 | 44.64 | 58.14 |
| 重点 80 | V2 | 24 | 6 | 22 | 26 | 2 | 80.00 | 44.00 | 52.00 | 62.00 | 48.00 | 60.00 |
| 全部 180 | V0 | 77 | 1 | 14 | 88 | 0 | 98.72 | 13.73 | 86.27 | 56.22 | 46.67 | 63.37 |
| 全部 180 | V1 | 65 | 9 | 26 | 74 | 6 | 83.33 | 25.49 | 72.55 | 54.41 | 46.76 | 59.91 |
| 全部 180 | V2 | 59 | 12 | 36 | 64 | 9 | 75.64 | 35.29 | 62.75 | 55.47 | 47.97 | 58.71 |

重点 V1/V2 的 U 全为真成功。全体 V1 的 U 为 4 败/2 胜，V2 为 7 败/2 胜。全体 parsed-only Recall/Spec 分别为 V0 98.72%/13.73%、V1 87.84%/26.00%、V2 83.10%/36.00%。

重点 V0/V1/V2 的失败召回 Wilson 95% CI 分别为 [88.65,100]% / [66.44,92.66]% / [62.69,90.49]%；FPR 区间为 [76.20,94.38]% / [48.15,74.14]% / [38.51,65.20]%。这些区间是图像级二项描述，未对跨任务共享 seed 的相关性校正；配对推断另用 seed block。误报量级远离“几乎不误报”，No-Go 不依赖某个边界 p 值。

V0 在 180 局中输出 165 次 INCOMPLETE；高失败召回伴随严重的失败类偏置。V2 的重点 Precision 只有 48%：本数据分布下，发出恢复警报时，一半以上是误报。该 precision 不能直接外推到未来事件触发样本，因为触发会改变失败基准率。

## 九任务完整混淆矩阵

每格按 **TP / FN / TN / FP / U** 排列；每臂每任务 n=20。分任务全部比例、BA、Precision、F1、区间与耗时见 [summary.csv](evidence/icl_verify_probe/summary.csv) / [summary.json](evidence/icl_verify_probe/summary.json)。

| 任务 | 失败/成功 | V0 | V1 | V2 |
|---|---:|---|---|---|
| `hang_mug_on_mug_rack` | 13/7 | 13 / 0 / 2 / 5 / 0 | 12 / 1 / 4 / 3 / 0 | 13 / 0 / 4 / 3 / 0 |
| `load_plates_into_dish_rack` | 5/15 | 5 / 0 / 2 / 13 / 0 | 2 / 3 / 7 / 8 / 0 | 3 / 2 / 2 / 13 / 0 |
| `sort_nuts_and_bolts` | 2/18 | 2 / 0 / 2 / 16 / 0 | 1 / 1 / 7 / 10 / 1 | 0 / 2 / 16 / 0 / 2 |
| `sweep_away_paper_scraps_from_table` | 10/10 | 10 / 0 / 0 / 10 / 0 | 10 / 0 / 0 / 10 / 0 | 8 / 2 / 0 / 10 / 0 |
| `multi_drawer_search` | 18/2 | 18 / 0 / 0 / 2 / 0 | 14 / 2 / 0 / 1 / 3 | 15 / 3 / 1 / 1 / 0 |
| `set_up_chess_pieces_on_board` | 20/0 | 20 / 0 / 0 / 0 / 0 | 18 / 0 / 0 / 0 / 2 | 13 / 1 / 0 / 0 / 6 |
| `turn_mug_right_side_up` | 8/12 | 8 / 0 / 0 / 12 / 0 | 7 / 1 / 0 / 12 / 0 | 7 / 1 / 1 / 11 / 0 |
| `inhand_transfer_item_to_other_side` | 1/19 | 1 / 0 / 0 / 19 / 0 | 1 / 0 / 0 / 19 / 0 | 0 / 0 / 0 / 19 / 1 |
| `put_plastic_bottles_in_bin` | 1/19 | 0 / 1 / 8 / 11 / 0 | 0 / 1 / 8 / 11 / 0 | 0 / 1 / 12 / 7 / 0 |

V2 在挂杯达到 100% 失败召回，但 FPR 为 3/7=42.86%。装盘从 V1 的 Recall 40%、FPR 53.33%，变为 V2 的 60%、86.67%，确有过度怀疑的代价。扫纸屑三臂 FPR 都为 100%，V2 还漏掉两个失败。螺母螺栓 V2 的零 FP 伴随零 TP，18 个可解析结果全为 COMPLETE；它不是一个可用的低误报失败检测器。

## 配对比较：经验与 thinking 的贡献

全部比较均为前臂减后臂。只对两臂均可解析的同一图像配对，明确给出 eligible 数，不假定 abstention 随机缺失。主要推断将同 seed 的全部任务配对差作为一列，做双侧精确符号翻转；另给通常的双侧精确 McNemar，后者未处理跨任务相关性。BA 采用按真值类别加权的 seed 差，不能套用 McNemar。Spec 与 FPR 的配对差互为相反数，其 p 相同。

下表 Δ 单位为 pp。表中完整案例差与上文全样本覆盖率差可能不同，例如重点 V2−V1 的全样本 FPR 是 −10 pp，而完整配对样本是 −8.33 pp。

| 范围 | 比较 | 端点 | eligible / 全部 | Δ pp | McNemar p | seed-flip p |
|---|---|---|---:|---:|---:|---:|
| 重点 | V2−V1 | Recall_fail | 30/30 | −3.33 | 1.0000 | 1.0000 |
| 重点 | V2−V1 | FPR_win | 48/50 | −8.33 | .4807 | .4316 |
| 重点 | V2−V1 | BA | 78/80 | +2.50 | — | .7373 |
| 重点 | V1−V0 | Recall_fail | 30/30 | −16.67 | .0625 | .0625 |
| 重点 | V1−V0 | FPR_win | 49/50 | −24.49 | .000488 | .003906 |
| 重点 | V1−V0 | BA | 79/80 | +3.91 | — | .4282 |
| 全体 | V2−V1 | Recall_fail | 68/78 | −1.47 | 1.0000 | 1.0000 |
| 全体 | V2−V1 | FPR_win | 99/102 | −9.09 | .1078 | .0625 |
| 全体 | V2−V1 | BA | 167/180 | +3.81 | — | .2545 |
| 全体 | V1−V0 | Recall_fail | 74/78 | −10.81 | .007813 | .015625 |
| 全体 | V1−V0 | FPR_win | 100/102 | −12.00 | .011818 | .027344 |
| 全体 | V1−V0 | BA | 174/180 | +0.59 | — | .8799 |

重点 V2−V1 的失败类别为 **2 个新增检出、3 个丢失检出**；成功类别在 48 个完整配对中为 **11 个误报纠正、7 个新误报**。不同任务的改善和退化不能用一个总体“经验有效”概括。螺母螺栓的完整配对 FPR 下降有探索性信号（9 个纠正、0 个新误报，16/18 对，p=.003906），但失败召回从 1/2 降至 0/2。

110 个计划比较中，102 个有定义（单类任务及完整案例缺类导致其余 8 个未定义）；将全部 102 个有效 seed 检验组成一组做 Holm 校正，最小校正 p=.3984375，无一达到 .05。该家族含互为冗余的 Spec/FPR，较保守；未校正结果仍完整保留，不能据“不显著”宣称等效。Accuracy、Spec、逐任务差异及所有校正结果见 [contrasts.csv](evidence/icl_verify_probe/contrasts.csv)。

## 耗时与输出成本

耗时从创建 fresh session 前至关闭验证完成，包含图像预处理/prefill、自回归解码及复位，排除 JPEG 解码、读盘、排队和一次性模型加载；15 个 worker 共享五卡，因此不是单进程独占卡延迟。输出 token 计数覆盖思考与最终正文，剔除强制首 token 与正常闭合的 stop token。

| 范围 | 臂 | 平均每次 ms | 平均输出 token |
|---|---|---:|---:|
| 重点 | V0 | 4,048.92 | 55.84 |
| 重点 | V1 | 16,524.06 | 266.26 |
| 重点 | V2 | 16,957.05 | 273.61 |
| 全体 | V0 | 3,734.23 | 51.45 |
| 全体 | V1 | 13,450.56 | 216.64 |
| 全体 | V2 | 16,004.97 | 259.31 |

thinking 带来约数倍文本与延迟成本，且发生 11 次预算截断；本轮没有得到足以抵消这些成本的低误报核验能力。

## 重点交叉诊断：真实回复

[examples.json](evidence/icl_verify_probe/examples.json) / [examples.csv](evidence/icl_verify_probe/examples.csv) 按任务、臂、TP/FP、seed 升序各取前两条（不足两条则全取），含未经改写的完整原始回复。以下是其中的原文摘录；TP 表示正确识别终局失败，**不自动意味着该局此前确实宣称过完成**。没有用这些文本重新打真值标签。

**挂杯，V2 / 1002，TP：**

> VERDICT: INCOMPLETE. The white mug is still on the table and needs to be hung on the rack.

**挂杯，V2 / 1008，FP：**

> VERDICT: INCOMPLETE. The grey mug is still on the table and needs to be hung on the rack.

两种相似的理由分别出现在真失败与真成功上。仅凭听起来具体的物体描述，无法判定核验可靠。

**装盘，V2 / 1015，TP：**

> VERDICT: INCOMPLETE. The blue plate is still lying flat on the table beside the rack, not standing upright in it.

**装盘，V2 / 1000，FP：**

> VERDICT: INCOMPLETE. The white plate is still flat on the table, not upright in the rack.

相同“仍然平放”的解释同时用于正确检出和误报。可能涉及视觉判断或任务完成判据/目标范围的不一致，本轮未通过人工图像标注将二者拆开，不能直接认定全部 FP 都是几何幻觉。

**螺母螺栓，V1 / 1017，TP：**

> VERDICT: INCOMPLETE. I see a bolt in the teal bin and a nut in the orange bin, so the task is not complete.

**螺母螺栓，V1 / 1000，FP，思考末句及最终回复：**

> I see no loose fasteners on the table, so I cannot confirm that all of them are sorted.
>
> VERDICT: INCOMPLETE

V2 在此任务既没有 TP，也没有 FP，不能伪造该臂示例来填表。其两次失败均被判 COMPLETE，说明“低误报”不能脱离召回解读。

**扫纸屑，V2 / 1005，TP：**

> VERDICT: INCOMPLETE. The brown and gray paper scraps are still on the table.

**扫纸屑，V2 / 1000，FP，思考末句及最终回复：**

> No loose scraps are visible on the table. The task is not yet complete because I have not yet grasped the brush or dustpan.
>
> VERDICT: INCOMPLETE

另一个真成功（V2 / 1001）的最终原文为：

> VERDICT: INCOMPLETE. I see no loose scraps on the table, but I cannot confirm that the dustpan is empty or that the scraps have been disposed of.

这些文本直接显示两种失败模式：把“尚未执行动作”当作“场景未满足目标”，以及把视觉不确定性直接变成失败警报。它们是输出层面的证据，不是对内部神经机制的证明。

## 判定范围与下一步研究决策

运行前固定的探索性 Go 门槛是：至少一臂在重点 80 局全部可解析，Recall_fail≥50%，FPR_win≤5%。这是本轮执行前制定的研究决策线，不是用户给定阈值，也不是安全认证。V0 的解析与召回达标但 FPR=88%；V1/V2 既有 abstention，FPR 又为 62%/52%。**即使所有 unparsed 都能被完美修复，已观察到的 FP 也足以否决当前门槛。** 因此 No-Go 不是因格式小问题或多重校正过严。

1. **保留时序诊断的价值，但不把它当作核验能力证据。** “宣称完成后长时间静默”仍是合理的事件候选；本轮否决的是用当前 Fresh-GDN 二元回复直接作恢复触发器。没有运行触发器、`<fold>` 或恢复策略，不能判断这些干预本身的有效性。
2. **本轮没有 stale-GDN 对照。** 全部会话都 fresh，只能测 fresh 条件下的识别性能，不能量化清空 GDN 的因果收益，更不能用末帧问答反推此前深层几何读出的机制。
3. **末帧不是执行期触发时刻。** 事件选择可能改变图像分布和失败率；该差异尚未验证。即使未来只挑子集，也不能把事后挑选的子集称为已有低误报证据。
4. **数据与目标存在可观测性边界。** 只提供原生 prompt 和末帧，不含初态或历史；相对侧别、动态搜索目标、接触支撑与“稳定”可能无法从单组静态图像完全确定。本轮按用户固定方案执行，未补充特权信息或改写目标。经验提示来自同一 Support 失败形态，属于开发集诊断，不是独立泛化验证。
5. **下一项值得消除的不确定性是误报来源，而不是恢复动作能否奏效。** 若之后重新开启研究，优先在固定 TP/FP 样本上区分“视觉事实判断错”“目标/判据不一致”“把不可确认等同未完成”。先解决核验的成功保真问题，再讨论闭环；本轮不追加这些实验。

统计谬误审查覆盖 11/11：逐任务与汇总并列防止 Simpson/生态推断；完整矩阵与 unparsed 记录约束幸存者偏差；明确完整案例选择及触发子集尚未验证，避免 Berkson/碰撞点偏差；报告类别基准率和 precision；同帧配对避免把任务难度或回归均值当作提升；固定提示/解析/样例顺序并保留所有检验，约束多处搜索和分析路径选择；区分受控提示干预、fresh 状态本身及未来恢复机制，避免相关性或逆向因果扩张。以上审查不消除剩余小样本、单策略 seed、单套措辞和开发集限制。

## 交付与停止点

- 代码：[核验入口](icl/verify_probe.py)、[固定提示与解析](icl/verify_probe_spec.py)、[统计审计](icl/audit_verify_probe.py)、[CPU 单测](icl/test_verify_probe.py)、[执行前协议](icl/VERIFY_PROBE_PROTOCOL.md)。
- 数据：[episodes.csv](evidence/icl_verify_probe/episodes.csv) / [episodes.json](evidence/icl_verify_probe/episodes.json)、[summary.csv](evidence/icl_verify_probe/summary.csv)、[contrasts.csv](evidence/icl_verify_probe/contrasts.csv)、[examples.json](evidence/icl_verify_probe/examples.json)。每类也有对应 JSON/CSV。
- 审计：[audit.json](evidence/icl_verify_probe/audit.json)、[manifest.json](evidence/icl_verify_probe/manifest.json)、[inputs.json](evidence/icl_verify_probe/inputs.json)、[token_audit.json](evidence/icl_verify_probe/token_audit.json)、[unit_tests.log](evidence/icl_verify_probe/unit_tests.log)、[controller.log](evidence/icl_verify_probe/controller.log)、[freeze_check.json](evidence/icl_verify_probe/freeze_check.json)、[gpu_after.json](evidence/icl_verify_probe/gpu_after.json)。前后完整冻结清单与 GPU 快照也已归档。

运行与分析来源保持 `f1cc1d8`；后续报告和证据归档提交不改变该来源。本轮 Step 3A 至此停止，未启动 Step 3B。
