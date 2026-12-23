# 实施地图 · M1 已实现范围

审计基线 [4807945](https://github.com/YuxuanGao0822/Ora/tree/480794575ee2d1a0f2cce8ee625e61803d40868b/research/lifelong_memory) 保留。当前以 [M1_PROTOCOL](M1_PROTOCOL.md) 为准。下方 M0 草案中的全局摩擦、历史输入与 270 局方案已搁置。未实施 M2。

| 当前入口 | 实际功能与验证位置 |
|---|---|
| [runner.main](runner.py#L128) → [run_stream](runner.py#L85) → [run_episode](runner.py#L62) | 每个 seed 一条流，独立 station 进程和策略子进程通过本地 socketpair 交换投影后的输入。每局新建站对象和 HF 会话。见 [复现命令](M1_PROTOCOL.md) 与 [逐局结果](evidence/m1/episodes.csv)。 |
| [make_manifest](environments/episode_stream.py#L4)、[StreamState](stream_state.py#L28) | 有序清单、单写锁、尝试目录、原子提交、独立外部值与恢复。详见 [存储格式](EPISODE_STREAM_SCHEMA.md) 和 [中断测试](tests/test_memory_persistence.py#L33)。 |
| [FreshOra.start](policy.py#L62)、[step](policy.py#L84)、[close_episode](policy.py#L136) | 复用 SimulationSession 和联合 FSQ 解码，检查空 GDN/KV 与关闭后的对象释放。[复位](tests/test_episode_reset.py) 和 [投影测试](tests/test_no_privileged_leakage.py) 见 [测试输出](evidence/m1/tests.txt)。 |
| [BottleEpisode](environments/task_wrapper.py#L17)、[FingerBottle](environments/physics_randomization.py#L31)、[Diagnostics](environments/diagnostics.py#L107) | 原生控制、运行时指瓶摩擦、独立真值记录。[回放](fixed_action_replay.py#L43) 和 [六条命令带验证](evaluation/replay_validation.py#L13) 见 [干预结果](PHYSICS_INTERVENTION.md)。 |
| [evaluate](evaluation/evaluate_fresh_ora.py#L128)、[audit](evaluation/audit_pairs.py#L84) | 已提交局及逐瓶、同 seed 差值、初态和前缀复核。[transport](evaluation/transport.py#L17) 与 [measure](evaluation/contact_motion.py#L47) 区分持物位姿漂移与接触点相对运动。见 [任务判读](TASK_SENSITIVITY.md) 和 [验收](M1_RESULTS.md)。 |

---

# M0 → M1 · 实施顺序与首轮 Pilot（历史草案）

**建议下一步只做可复现的回合流与 Fresh Ora 评测。** 先使同一局在任意前序下都能从相同的模型状态和初始物理状态开始，再谈记忆收益。[计划的 M1 / M2 / M3 分界](RESEARCH_PLAN.md#L1120) 分别是流、记录器、基线记忆。这里列出拟新增路径和验收实验，M0 没有实现它们。

## 1. M1 最小改动面

所有新路径相对于 `research/lifelong_memory/`。下表左列是设计，右列是已核查的现有实现。

| 拟新增 | 职责 | 直接复用与需要补的接口 |
|---|---|---|
| `configs/bottles_m1.yaml`、`environments/episode_stream.py` | 固化任务、场景与策略种子、条件、阶段、预算、实例顺序、版本。离线生成只读 manifest，按方法共享。 | [Suite.budget](../../ora/playground/suite.py#L117)、[abc_crank](../../ora/playground/suites/abc_crank.json#L27)、[WaterBottleResetRequest](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/randomization/requests.py#L153)。`Suite.main` 构造笛卡尔积，不能直接承载有历史依赖的顺序。 |
| `environments/task_wrapper.py`、`environments/physics_randomization.py` | 仿真 worker 按配置构造场景，渲染前设视觉材料，复位后记录实际参数和初态。只向模型暴露必要观测。 | 沿用 [DaAbcStation._build_env](../../ora/playground/stations/abc_da.py#L182) 的 crank 构造参数与 [view_parts.crank_env](../../ora/playground/stations/view_parts.py#L104)。研究侧在 [make_env](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/__init__.py#L159) 构造时显式给 `physics_profile`，保留原生渲染、IK、锁步与 [reset](../../ora/playground/stations/abc_da.py#L766)。普通 reset 不负责修改 profile。 |
| `runner.py` | 每卡常驻一个冻结模型和一个活动回合。一个调度单元是完整 `(method, stream)`，逐局等执行和日志结束。 | [serve.load_model / run](../ora_sim/serve.py#L217)、[SimulationBackend.open_session](../ora_sim/serve.py#L126)、[Suite.trial](../../ora/playground/suite.py#L120)。复用 start、推理、drain、末态评分，研究侧调度器传单局输出目录与 reset JSON。服务 `--episodes` 覆盖本流长度。禁用任何跨局推理缓存。 |
| `stream_state.py` | 只存已提交局号、下一局索引、外部值存储的快照引用。用无语义哨兵验证写入、重启、读回与隔离。B0 不读历史内容。 | 借用 [Queue.reserve / complete](../ora_sim/suite_queue.py#L102) 的独占与发布思路。原队列键缺少方法和流，且 [worker._startup](../ora_sim/worker.py#L34) 依赖旧版布局。无需建向量库、原型、适配器或自更新算法。 |
| `evaluation/evaluate_baselines.py` | 只实现 B0 和配对汇总接口。记录每局得分、终止、进度、动作块数、耗时、token、峰值与文件大小。 | [Suite.trial 返回值](../../ora/playground/suite.py#L286)、[报告](../../ora/playground/suite.py#L345)、[服务显存统计](../ora_sim/serve.py#L146)、[瓶子评分](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/bottles.py#L595)。将服务生命周期峰值和单局值显式区分。 |

**部署。** 按[审计中的版本界线](REPOSITORY_AUDIT.md#versions)锁定 Ora、ABC、检查点和依赖。仿真进程将实际 Git 子模块置于 station 环境旧导入路径之前，并核对 `abc_sim.__file__`、Git HEAD、素材包与评分字段。沿用 [资产检查](../../ora/sim/abc/assets.py#L83) 和 [原生启动入口](../../ora/playground/station_server.py#L782)。先保持 `ABC_MJB_CACHE=0`、`ABC_PREFETCH=0`，按局新建环境。另有 [WaterBottleRandomizer 的进程内缓存](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/randomization/tasks/bottles.py#L307)，不能靠关闭磁盘缓存来隔离不同 profile。

**接入点。** 研究侧单独组装 [StationServer](../../ora/playground/station_server.py#L761) 与派生的仿真 station，按局重建 station 作为参考。覆盖 [_open 所调用的 _make_env](../../ora/playground/stations/abc_da.py#L218)，保留 [构造锁与 seeded_construction](../../ora/playground/stations/abc_da.py#L140)。原方法直接点名基类的 `_build_env`，仅覆盖后者不会生效。先不复用含条件的 scene。若再优化复用，同任务 [reset](../../ora/playground/stations/abc_da.py#L766) 不触发重建，还须比较相对物理 tick 和 FOH 边界。异常断开后 [handler](../../ora/playground/station_server.py#L308) 只保证取消相关异步任务，丢弃故障站点再续跑。

**服务边界。** 保持 [pg 站号](../ora_sim/serve.py#L114) 与策略服务的 `--station-port` 匹配。服务按打开的会话数计数，异常可能耗掉额度，恢复时按剩余清单重启。共享模型权重，不保留含历史任务的状态。[观测布局缓存](../../ora/inference/streaming/trt_backend.py#L303) 以提示和图像形状等为键，不属于 KV。若共享编码器，跨局清理含提示的布局，比较冷热输入。

**落盘。** 建议 `run/config.yaml`、`run/manifest.jsonl` 和 `run/<method>/<stream>/<episode>/<attempt>/`。直接调用 [trial](../../ora/playground/suite.py#L171) 前建好该次尝试的任务子目录，调用方保存返回值。每次尝试保留原始结果，执行完后一次发布含结果与快照引用的提交记录。中断从最后提交的局边界续跑，先恢复快照，再重跑未提交局。任务失败正常入库，基础设施报错另存，禁止以重试替换真实失败。单独分开 A、B、C 数据目录与读取接口，推理端只拿不含条件信息的 A 记录。对照[计划 §11.2](RESEARCH_PLAN.md#L1084)。

<a id="reset"></a>

## 2. M1 验收顺序

1. **建场可复现。** `tests/test_determinism.py` 使用开发种子 100–105，各构造默认和 1.5 上限的场景。按 A→B→A 轮换和新进程单独 A 对照，含先 3 瓶再 2 瓶。用 [reset info 和实际 model/data](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L586) 核对数量、瓶型、初始 qpos/qvel、惯量、接触参数、桶色、首帧 RGB 和本体。先查精确相等，若不等，定位导致差异的字段并报告量级。不能只比较 seed。
2. **策略与物理边界。** `tests/test_episode_reset.py` 对同一固定输入 B 比较独立新进程 B、复用权重 A→B、较长前序 A′→B。覆盖自然结束、预算结束和中途异常。等待 [作业结算](../../ora/playground/suite.py#L266)，关闭 [actor](../../ora/inference/streaming/session.py#L266) 与 [HFSession](../ora_sim/hf_session.py#L54)，释放旧帧、工作区和所有异步引用。重建场景与新 [EpisodeContext](../../ora/inference/streaming/backend.py#L34)，新开 [HFSession.open](../ora_sim/hf_session.py#L35)。核对 `turn/resident_tokens/next_position` 归零、8 层全注意力空、24 层线性层与新建基准的未初始化状态一致、重复动作保护与温度恢复默认。再比较固定图像和种子下首个自由路由、首个动作的 5 个 ID、解码目标和前 8 块轨迹。先查静态输入的模型差异，再查闭环接触分叉。不得用 `empty_cache()` 或只裁 KV 替代重开。
3. **持久性与隔离。** `tests/test_memory_persistence.py` 用新会话和新进程读回同一流上一局的哨兵，另一流、另一方法必须不可见。检查中断恢复不双写。`tests/test_no_privileged_leakage.py` 固定 A 数据，替换 B/C 标签、路径和种子，策略输入及外部可读内容须不变。[原始 capture](../../ora/playground/stations/abc_da.py#L635) 和 [录像 meta](../../ora/playground/recording.py#L132) 含 metrics，必须白名单投影。实际策略种子由 runner 单独控制。
4. **原生等价和可辨识性。** 先在双瓶默认条件下用两个开发种子核对研究封装与原生 [Suite.trial](../../ora/playground/suite.py#L120) 的首次输入、动作与结算。再用 6 个开发场景 × 两个 profile 跑 B0，共 12 局。采用[筛选出的固定四瓶](REPOSITORY_AUDIT.md#four)、128 块、[原生采样](../../ora/playground/presets.py#L7)、锁步与原始任务文本。若出现一档全成功或全失败，或失败局缺少滑落证据，用相同 6 对开发条件另跑 192 块，检验时间不足的解释。两种预算单独报告。抽取同命令片段，在两种接触配置下比较实测滑移、接触对和落点。记录在失败发生前是否已有可用接触。若两档只有地面变化、完全成功或完全失败，暂停记忆对比，先校准任务。此筛查只为识别明显的地板与天花板效应。

**M1 的停止点**是上述验收记录与 B0 清单可重复运行。动作边界记录、分段和回放校验属于 M2。需要在 [事件清空前](../../ora/playground/stations/abc_da.py#L490) 旁路复制时间、行号、job、物理 tick 和实际状态，以 [rec_tap](../../ora/playground/stations/abc_da.py#L437) 验证执行。用连续、迟到、最后一块、提前结束、无动作五类用例验证，不能从 `.steps.jsonl` 猜配对。基于历史的策略属于 M3。

<a id="pilot"></a>

## 3. 首轮科研 Pilot 配置草案，待 M1–M3 通过后执行

| 项 | 冻结配置建议 |
|---|---|
| 规模 | 3 个独立流 × 30 局 × 3 方法，共 **270 局**。每个方法有 3 份完全独立的空初始记录。环境序列在同一流各方法间完全相同。先按方法×流分配 9 个串行作业，每卡 1 路，授权卡 1、3、4、5、6，最多并行 5 个作业。 |
| 随机性 | 流种子 3101、3102、3103。各自将 1000–1029、2000–2029、3000–3029 分别作独立置乱，各取 30 个不重复姿态种子。输出实际排列。避开 M0 的 0–4 和 M1 的开发种子。原生 HF 有效策略种子固定 0，按 [HFSession._generate](../ora_sim/hf_session.py#L175) 的规则记录轮次，关闭状态噪声。 |
| 动作与预算 | 冻结 [Ora-BF16 88b95839](../ora_baseline/model.json#L2)，原任务、3×450×600 RGB、JPEG 85、20 维本体、原生开局思考、文本 T=0/k=10、动作初始 T=0.05/k=25，保留重复保护及自适应温度。Pilot 固定 128 块、speed=1，显式覆盖 768 的套件默认值。所有方法同一 reset 和评分。 |
| 物理与外观 | 固定 `bottle_count=4`、`bottle_variant=bottle_0`、`randomize_scales=false`，见 [TASK_SELECTION](TASK_SELECTION.md#probe)。P0 默认、P1 全局上限 1.5。A0 与 A1 仅对四瓶的可视标签采用两种材质色，建议 RGBA 分别为 (1,0.45,0.45,1) 与 (0.45,0.65,1,1)。[导入代码](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/randomization/assets/water_bottles.py#L193) 区分可视组 2 与碰撞组 3。M0 在 seed 0 的 MJB 查到 `*_txt_label`、`*_txt_label_back`，改色仍待实现。各档固定相同桶色，保持几何、惯量、相机、光照、提示一致。渲染差异必须可见，固定 pose 下无接触初始物理状态必须相同。A 代表瓶身外观，姿态随局变化。 |
| 方法 | [B0、B2、B4](RESEARCH_PLAN.md#L520) 分别为原生 Fresh Ora、最近一次原始片段回放、最近邻动作结果检索。B2/B4 使用各自前序已提交的成功和失败，最多保留最近 64 段，每局开头只读一次、top-1、同一呈现格式和长度预算。B4 初版只用可观测的 RGB 与本体相似度选段，连同可见结果回放，无学习器。B0 保持原生零历史。 |
| 呈现依赖 | B2/B4 首选每条含一对前后观测、一块实测动作和可见结果，同样的三视角数量、最多 256 个附加非视觉 token，超长在统一编码处截断。[SimulationBackend](../ora_sim/serve.py#L99) 关闭聊天附件，[prefill_assistant](../../serving/sglang/serve.py#L734) 消耗一个模型轮次。M3 必须先验证历史输入路径、位置与路由，记录真实 token 和延迟。不可把未经验证的图像注入当作现成功能，也不可把纯文本替代品记为 B2。 |

以各流 E1–5 的瓶子外观和物理条件为参照。三个流参照分别为 A0/P0、A1/P1、A1/P0。C1 同外观同物理，C2 只换外观，C3 只换物理，C4 两者都换。以下用[计划 §3](RESEARCH_PLAN.md#L287)的六个阶段并轮换探测顺序，减少累计经验长度与条件绑定。参照的四种组合未完全平衡，三个流只用于初筛。

| 流 | 1–5 | 6–10 | 11–15 | 16–20 | 21–25 | 26–30 |
|---|---|---|---|---|---|---|
| 3101 | 获取 | C2 | C3 | 干扰 | C1 再激活 | C4 |
| 3102 | 获取 | C3 | C4 | 干扰 | C1 再激活 | C2 |
| 3103 | 获取 | C4 | C2 | 干扰 | C1 再激活 | C3 |

干扰段限定同一任务族，另用 `bottle_1` 四瓶、默认接触和新姿态，不纳入四格估计。该段同时有几何变化，不能当纯外观迁移。各阶段允许在线积累，单列每段第一局与随后四局，后者已有本段反馈。C2 仅检验外观迁移，跨几何、跨物体类别仍未检验。

**资源预估。** 按[四瓶 B0 测量](REPOSITORY_AUDIT.md#four)，270 局原生录像约 29.2 GiB，按九个完整作业分两波约 1.90 小时局内时间。另测建场、历史输入和记录开销后再排期。

**判断标准。** 主要看 C2 上 B4 相对 B0、B2 的逐流配对末态成功率差，同时给出逐瓶进度。C1 看再激活，C3/C4 看切换后首局代价和后四局恢复。报告原始分子、分母、每条流差值、配对胜负、耗时、额外上下文和存储。不能将同一流内 30 局视为独立重复。若 B4 没有优于 B2，先检验检索和记录质量。若有优势，下一项必要对照是同预算打乱动作与结果的对应关系，排除仅靠相似画面或额外上下文获益。三方法主试验本身不能证明结果是致因，亦不直接启动训练或确认性评测。
