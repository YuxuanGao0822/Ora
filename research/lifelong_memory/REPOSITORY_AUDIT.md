# M0 · Ora 跨回合物理经验记忆仓库审计

**结论。** 建议进入可复现回合流的工程验证。冻结 Ora 可用，环境能测到动作执行与物理变化。双瓶默认条件有明显的成功率天花板风险，且原生录像欠缺精确的动作物理边界。先校准难度并验证复位，暂缓记忆机制比较。审计按[新计划](RESEARCH_PLAN.md#L149)执行，未沿用旧实验结果。

## 1. Ora-BF16 推理、动作与状态边界

**可以复用冻结模型的推理路径。独立回合的边界是整个策略会话。** [`SimulationSession.__init__`](../ora_sim/serve.py#L77) 沿用 Ora 的流式协议，将执行引擎换成 [`HFSession`](../ora_sim/hf_session.py#L18)。模型和编解码器可复用，跨回合应重建会话及任务上下文。以下结论来自源码，未实测缓存隔离或重放一致性。

### 1.1 从观测到模型输入

| 环节 | 仓库中的调用与数据 |
|---|---|
| 权重与配置 | [`main`](../ora_sim/serve.py#L270) 选择 `ORA_RUNTIME/models/bf16-88b95839`，对应 [Ora-BF16 清单](../ora_baseline/model.json#L2)。[`_load_chat_cfg`](../../ora/inference/qwen3_5_trt_chat.py#L78) 从 `config.json` 定位同目录的 Ora 配置并解析所需文件。[`Policy.__init__`](../../serving/sglang/serve.py#L136) 构建适配器、分词器和动作协议，按具身标识读取 `norm_stats.json`。 |
| 模型加载 | [`load_model`](../ora_sim/serve.py#L217) 从本地 safetensors 加载 Transformers 的 `Qwen3_5ForConditionalGeneration`，使用 BF16、SDPA 和 `eval()`。[`HFSession._generate`](../ora_sim/hf_session.py#L162) 使用推理模式。[`run`](../ora_sim/serve.py#L231) 的 `--check-policy` 在加载主干前返回，只覆盖前处理和样例动作解码。 |
| 视觉输入 | [`_observation_from_message`](../../ora/inference/streaming/server.py#L473) 接收图像数组或解码 JPEG。[ABC 预设](../../ora/playground/presets.py#L18) 的三帧均为 `450×600×3`、HWC、uint8 RGB，按 [`CAMERAS`](../../serving/sglang/serve.py#L35) 的 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb` 顺序绑定。[`_observation_content`](../../ora/inference/streaming/trt_backend.py#L273) 将相机名与图像配对。 |
| 本体输入 | [`StreamingObservation.__post_init__`](../../ora/inference/streaming/backend.py#L76) 接收一维 float32 状态。[`register_robot`](../../ora/data/robots.py#L219) 定义左右臂各 10 维绝对实测末端状态，依次为位置 3、Rot6D 6、夹爪 1。[`convert_state_content`](../../ora/models/qwen3_vl_action/action_content.py#L268) 归一化并离散化为状态文本。可选的 [`apply_training_state_noise`](../../ora/inference/streaming/proprioception.py#L20) 另依赖会话 ID 和观测序号，默认关闭。 |
| 任务与融合 | [`SglangSession.infer`](../../serving/sglang/serve.py#L638) 仅首轮传入任务文本。[`_prepare`](../../ora/inference/streaming/trt_backend.py#L681) 将其追加到相机和状态之后，[`_prepare_decode_inputs`](../../ora/models/qwen3_5_action/adapter.py#L72) 渲染多模态模板。[`HostLayoutEncoder._finalize_prepared`](../../serving/sglang/serve.py#L193) 返回 token ID、三轴 M-RoPE 位置、BF16 图像块和图像网格。 |

### 1.2 路由、FSQ 与连续目标

| 环节 | 实际语义 |
|---|---|
| 思考、动作与终止 | [`SimulationBackend`](../ora_sim/serve.py#L99) 默认首轮强制思考。随后 [`route`](../../ora/rl/rollout/sglang_protocol.py#L67) 与 [`HFSession._sample`](../ora_sim/hf_session.py#L121) 在思考、动作首槽、配置启用的任务结束符之间贪心路由。**动作路由 token 就是第一个动作 token**。非聊天文本中也可发出结束符。[`_consume_turn_events`](../../ora/inference/streaming/session.py#L365) 标记终止后，[`submit`](../../ora/inference/streaming/session.py#L178) 拒绝后续观测，任务是否成功仍需环境判定。 |
| 动作生成 | [`_validate_expected_contract`](../../ora/models/tokenizers/fsq_action.py#L158) 和 [`generation_schedule`](../../ora/models/tokenizers/fsq_action.py#L444) 固定每块 5 个自回归槽，共用 4096 个动作 ID。[`_generate`](../ora_sim/hf_session.py#L163) 按策略种子和会话轮次设置随机数，返回 5 个动作 ID，剔除强制后缀。[`infer`](../../serving/sglang/serve.py#L649) 还维护重复动作保护和自适应温度，思考轮次变化会改变后续采样序列。 |
| 编解码 | [`load_fsq_codec`](../../ora/models/tokenizers/fsq/loader.py#L130) 冻结编解码器。[`FSQActionTokenizer.encode`](../../ora/models/tokenizers/fsq_action.py#L348) 接受归一化动作块。推理时 [`decode_action_tokens`](../../ora/models/qwen3_vl_action/action_content.py#L240) 先减去语言词表偏移，[`decode_policy_tokens`](../../ora/models/tokenizers/fsq/model.py#L165) 联合解码整个序列，[`_finalize_action`](../../ora/models/qwen3_5_action/adapter.py#L150) 反归一化。不能将单个 token 单独解释为某一时刻的位姿。 |
| 目标语义 | [`Qwen35AdapterActionDecoder.decode`](../../ora/inference/streaming/trt_backend.py#L812) 输出 float32 的 `5×20` 数组。按 [`register_robot`](../../ora/data/robots.py#L219) 的 `REL_EEF_ROT6D` 约定，每行左右臂各含相对平移 3、相对旋转 6、夹爪 1。五个目标均相对**观测时同一实测末端位姿**，在世界坐标系表达。逐行累加会改变目标轨迹。 |
| 可记录事件 | [`BackendActionResult`](../../ora/inference/streaming/backend.py#L212) 包含原始全词表 ID、解码指令和耗时。[`_consume_turn_events`](../../ora/inference/streaming/session.py#L408) 再关联轮次、观测序号与采集时间。[`infer`](../../serving/sglang/serve.py#L665) 在发布动作后才更新防重复和温度状态，直接调用时须消费完整事件流。实测执行结果需从仿真侧另取。 |

### 1.3 回合隔离与隐藏状态

- **回合内保留什么。** [`HFSession.open`](../ora_sim/hf_session.py#L35) 根据检查点的 `layer_types` 创建混合 `DynamicCache`，分别识别线性注意力与全注意力层，具体层数由运行配置确定。[`_generate`](../ora_sim/hf_session.py#L223) 与 [`_commit`](../ora_sim/hf_session.py#L94) 保留普通思考轮的 KV。动作轮仅回退本轮全注意力 KV 与位置游标，GDN 卷积和递归状态仍吸收本轮观测、动作和后缀。只检查 KV 长度无法验证跨局隔离。
- **回合间重置什么。** [`EpisodeSessionActor.close`](../../ora/inference/streaming/session.py#L266) 等待正在处理的推理结束，[`HFSession.close`](../ora_sim/hf_session.py#L54) 释放缓存引用并禁止再次打开。[`SglangSession.reset`](../../serving/sglang/serve.py#L756) 会沿用旧上下文。切换任务或种子时，应通过 [`open_session`](../ora_sim/serve.py#L126) 传入新的 [`EpisodeContext`](../../ora/inference/streaming/backend.py#L34)，同时重建 [路由与防重复状态](../../serving/sglang/serve.py#L597)。外部经验应独立于上述会话。
- **动作前特征的缺口。** [`HFSession._forward`](../ora_sim/hf_session.py#L78) 只返回末位置 logits，[`session_config`](../ora_sim/serve.py#L162) 关闭视觉特征捕获。当前 HF 流式接口没有直接返回动作前隐藏向量。若后续验证特征读取，应对齐 [`_generate` 的观测前向](../ora_sim/hf_session.py#L184)，待路由确认为动作后再记录，排除 [逐 token 前向](../ora_sim/hf_session.py#L209) 中已包含当前动作的信息。具体张量接口和读取前后输出一致性仍待验证。

**实物核对。** [运行时配置入口](../ora_sim/serve.py#L302) 指向 Amax 的 `models/bf16-88b95839/`。[config.json 的 text_config](https://huggingface.co/Amazon-FAR/Ora-BF16/blob/88b958391af7f29bcbbd166727d104d45391b713/config.json#L7) 实读为 32 层，24 层线性注意力、8 层全注意力，hidden size 4096。[action_config.json](https://huggingface.co/Amazon-FAR/Ora-BF16/blob/88b958391af7f29bcbbd166727d104d45391b713/action_config.json#L5) 的 `expected_n_tokens=5`、动作偏移 248077、词表大小 4096、`emitted_action_horizon=5`。实跑 [verify_policy](../ora_sim/serve.py#L195) 也得到 3 张 450×600 图、20 维状态、5 槽和 `[5,20]` 输出。`abc-sim` 的[通用预设](../../ora/playground/presets.py#L7)写有 FP8，本次精度由上述 BF16 加载器决定。

## 2. 仿真、执行与回合生命周期

审计基线为 [Ora 6fe685a](https://github.com/YuxuanGao0822/Ora/tree/6fe685a37a1f2a99642bccc21d081e87f4dfc52b)，仿真以 [abc_crank.json](../../ora/playground/suites/abc_crank.json#L4) 锁定的 [ABC 48701ce](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_specs.py#L195) 为准。下文相对路径按这份 Ora 源码定位。只核验仿真，未改权重、Backbone、动作协议、Codec 或控制器。

| 时点 | 真实控制流与边界 |
|---|---|
| 建场 | [station_server.load_adapter](../../ora/playground/station_server.py#L752) 选 `abc_da`。[DaAbcStation._build_env](../../ora/playground/stations/abc_da.py#L182) 对 `abc_crank` 调 [abc_sim.make_env](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/__init__.py#L159)，传 `environment_factory=crank`、`render_cameras=False`、`chunk_dim=1`、`control_decimation=1`。渲染归站端。 |
| 环境复位 | [Suite.trial](../../ora/playground/suite.py#L145) 发送 reset、显式 seed、任务及可选 JSON。[StationServer.dispatch](../../ora/playground/station_server.py#L591) 转交 [reset](../../ora/playground/stations/abc_da.py#L766) 和 [_reset](../../ora/playground/stations/abc_da.py#L289)。清空待执行作业、调用 `forget_arm_state`、[env.reset](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L529)，清除播放引擎、tail/prev、anchor 和终止标记，按当前 model 重建渲染快照。随机化能替换底层 model/data，旧引用必须失效。 |
| 开局与循环 | [Suite.trial 的 start_episode、relay 和 plan](../../ora/playground/suite.py#L161) 首帧用静态场景，后续可重用同一图像完成思考，指令变化发用户消息。ABC 未设 `policy_seed_base`，[SimulationSession](../ora_sim/serve.py#L81) 对缺省种子使用 0。`v1` 由 [load_suite](../../ora/playground/suite.py#L31) 设为 10000 加场景种子。 |
| IK 与控制 | [DaAbcStation.submit](../../ora/playground/stations/abc_da.py#L506) 用实测 anchor 和前次规划尾部调用 [YamKinematics.plan](../../serving/sglang/omni_yam/kinematics.py#L80)。FastIK 可回退 Mink。[compute_joint_targets](../../ora/robot/controllers.py#L144) 取 `R_goal=ΔR·R_anchor` 和 `p_goal=p_anchor+Δp`，再转到各臂 IK 原点。左右臂各 6 关节和 1 夹爪，共 14 维。夹爪开合约定由 [canonical](../../ora/playground/stations/abc_da.py#L63) 翻转，索引 6、13，规范值 1 为合拢。 |
| 执行时钟 | [CONTROL_DT](../../ora/playground/stations/abc_da.py#L47)、[_stream](../../ora/playground/stations/abc_da.py#L470) 和 [LinearChunkPlayback](../../ora/robot/yamctl.py#L414) 以 speed=1 每 1/30 秒给一个目标点，块名义时长 5/30 秒。[物理线程](../../ora/playground/stations/abc_da.py#L390) 每次只推进一个原生步，等待后继时锁步时钟可暂停。本任务实测步长 0.002 秒，约 83.33 步/块，不能固定切成 83 步。30 Hz 描述仿真目标点频率，墙钟吞吐见 §5。 |
| 结束与结算 | [env._episode_status](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L835) 产生 terminated/truncated，[_physics](../../ora/playground/stations/abc_da.py#L429) 只置位。原生 [Suite.trial](../../ora/playground/suite.py#L248) 在策略结束、预算耗尽或上下文耗尽时收尾，等待已发执行回复，必要时 drain。主指标沿用末态 `success`，`token_limit` 记失败并另存 `scene_success`。预算耗尽仍按末态计分。基础设施错误须独列，不能把模型结束符等同于成功。 |

**可以跨局只保留独立外部记录。** [StreamingInferenceServer._handle_admitted_client](../../ora/inference/streaming/server.py#L273) 为每个新 episode 建立 context、backend_session 与 actor，在[结束与退出](../../ora/inference/streaming/server.py#L350)时关闭 actor。 按 [HFSession.close](../ora_sim/hf_session.py#L54) 和 [SimulationBackend.open_session](../ora_sim/serve.py#L126) 的对象所有权，策略会话外可以持有仅含值或文件引用的存储。当前调用链不负责跨局持久化、事务恢复或验证无泄漏。需对原生策略和启用记忆的策略执行同一套边界，见 [M1 验收](IMPLEMENTATION_MAP.md#reset)。显存分配器仍保留容量不能作为 GDN 泄漏证据。

## 3. 动作前后物理状态能记录到什么程度

**可以按原生物理步读取。现有录像单独使用不足以得到精确的动作因果对。** [MuJoCoYAMEnv.get_state](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L997) 只投影 14 维关节状态。[capture_state](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L856) 复制全场 `qpos/qvel/time` 并转换为 float32，另带物理配置。它不保存接触、控制器内部状态或完整求解器状态。需数值原精度时在物理锁内复制 `env.data` 的相应数组，避免保留可变视图。实测见 [任务核验](TASK_SELECTION.md#probe)。

| 应分开的量 | 可复用位置与记录方法 |
|---|---|
| 决策帧 | [Suite.trial.plan1](../../ora/playground/suite.py#L210) 和 [StationServer._execute_streamed](../../ora/playground/station_server.py#L414) 关联 `capture_seq → observation_seq → turn_id → execute id`。仅开启录像时才有 [capture_seq](../../ora/playground/station_server.py#L442)，关闭时需自定义编号。块 i 的开始帧通常供 i+1 决策。首块或迟到块还可能在起步混合前复制。[_observe](../../ora/playground/stations/abc_da.py#L635) 会改写下一个 anchor，禁止为日志额外调用 capture。 |
| 模型命令、规划与实测 | [动作事件](../../ora/inference/streaming/server.py#L632) 保存 5 个 ID 及 5×20 指令。[submit](../../ora/playground/stations/abc_da.py#L527) 生成 5×14 关节节点。[rec_tap](../../ora/playground/stations/abc_da.py#L437) 在 step 后提供仿真时间、14 维实测关节和插值命令。可用 [EefStateEncoder.encode](../../ora/robot/yamctl.py#L503) 从实测关节推算末端轨迹。三者分列。 |
| 物理边界 | [select_segment](../../ora/robot/yamctl.c#L793) 的末段可使用后继首节点。[sample_](../../ora/robot/yamctl.c#L836) 的前块结束与后块开始可同刻发生。[_stream](../../ora/playground/stations/abc_da.py#L491) 在 step 前消费并清空 [identity、row、count、time](../../ora/robot/yamctl.py#L390)。后续需旁路捕获这些事件，连同实际 tick、首段混合和末段 drain，按半开区间归属执行。`job.done` 只有指标。 |
| 结果标签 | 物理线程在 `rec_tap` 存在时才调用 [sim_tap](../../ora/playground/stations/abc_da.py#L438)。按边界复制状态、逐步记录接触对象及持续时间。另记终态与结束原因。动作效果可能跨块延迟，不能由下一张策略图或渲染时的 metrics 替代。 |

按[计划 §4.2](RESEARCH_PLAN.md#L415)，A 通道仅含 RGB、任务、本体、可观察的实际执行与效果。B 通道单独保存物体位姿、接触、环境进度等标签。C 通道含摩擦、质量和参数条件，仅供评测。原始 `capture_state`、`info`、`metrics`、MJB 和含条件名的路径均不得整体送入策略或检索器。

## 4. 可复用基础设施

| 已有工具 | 复用建议 |
|---|---|
| 任务和评价 | [Suite.budget / trial](../../ora/playground/suite.py#L117)、[report](../../ora/playground/suite.py#L345) 提供逐局 JSON、逐动作 `.steps.jsonl`、耗时、token、末态与原因。[worker._observe](../ora_sim/worker.py#L103) 用完成 future 提取逐块命中，须区分末态、块级曾成功和模拟器逐步曾成功。任务比较见 [TASK_SELECTION](TASK_SELECTION.md)。瓶子提供逐瓶反馈，盘子额外要求释放与接触，翻杯更依赖旋转，传送带的物理变化可直接从运动中估计。 |
| 录像 | [Suite.trial 的 record](../../ora/playground/suite.py#L155) → [StationServer._rec_open](../../ora/playground/station_server.py#L679) → [Recorder](../../ora/playground/recording.py#L101)。[EpisodeLog.ticks / observation / chunk / event](../../ora/playground/mcap_log.py#L178) 分别存 `/state`、`/action_intp`、`/motor`、图像、`/policy/action`、`/action` 和事件。H.264 录像和模型实际收到的 JPEG-85 不保证像素相同。要重放模型输入应按 capture 去重保存原始线传 JPEG。检查 [dropped 及 partial](../../ora/playground/recording.py#L3)。 |
| 仿真回看 | [SimStateLog](../../ora/playground/recording.py#L72) 自动保存场景 `.mjb` 与约 30 Hz 的 `.simstate.npz`，含 time、qpos 和 mocap，无逐 tick 的 qvel 或接触。可用于回看，单独不能证明精确重放。 |
| 多进程 | [Suite.worker / main](../../ora/playground/suite.py#L300) 支持多站点和模型端口，按任务/seed 跳过已有输出。[Queue.reserve / complete](../ora_sim/suite_queue.py#L102) 有文件锁、重试和发布逻辑。[HFSession 模块](../ora_sim/hf_session.py#L1) 要求每个 worker 同时一个会话。M1 按完整方法×流分配，流内串行，另加 episode 序号隔离文件。原生同任务同 seed 会撞路径。 |
| 现有验证 | [test_playback_random / test_encoder_random](../../ora/tests/robot/test_yamctl_parity.py#L81) 覆盖回放和编码一致性，未验证跨局清空或因果对齐。 |

<a id="versions"></a>

**版本陷阱。** [layout._sources / _check_abc](../ora_sim/layout.py#L44)、[trial.trial](../ora_sim/trial.py#L45) 和 [worker._startup](../ora_sim/worker.py#L34) 针对旧 Ora tree 与 `254140d8`。Amax 的 `sim-v1/abc-rigor` 仍是这版，且有额外的 Python 缓存文件，旧布局的逐文件校验也未通过。[旧评分器](https://github.com/Tonghe-Zhang/abc-rigor/blob/254140d84269579b9fda112be17b36b846449931/abc_sim/task_eval/bottles.py#L564) 缺少[新版桶口朝向条件](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/bottles.py#L572)。不混合评分。M0 用隔离 Git 工作树加载新版 ABC 并共享已安装素材，保留原环境。[revisions](../../ora/playground/suite.py#L49) 只查 Git，仍须核对 `abc_sim.__file__`。

<a id="cost"></a>

## 5. Amax 五卡测量与成本

**口径。** 2026-12-23，在 5×A100-SXM4-80GB 的 1、3、4、5、6 卡，各用 `followup-01/run_card.py` 启动 1 个独立策略服务和 1 个 station。仅仿真。下表采用 Ora `6fe685a`、ABC `48701ce`、BF16 `88b95839`、PyTorch 2.14.1+cu126、Transformers 5.19.0、MuJoCo 4.0.1。原生 `sim-v1/policy` 日志显示 causal-conv1d 与 FLA 均走参考 PyTorch 路径。结果不代表其他内核或单卡多副本。另做过旧布局兼容性短测，每卡 8 块，结果完全排除于下表和选择依据。

**复现入口。** 用 [station_server.main](../../ora/playground/station_server.py#L782) 的 `abc_da / abc_crank / abc-sim / lockstep / --no-view`，策略用 [research/ora_sim/serve.py](../ora_sim/serve.py#L270) 默认 32 GiB 分配器上限，评测用 [suite.main](../../ora/playground/suite.py#L392) 的 `--suite abc_crank --tasks ^put_plastic_bottles_in_bin$ --record DIR`，逐站指定一个种子，传[固定双瓶请求](TASK_SELECTION.md#probe)，默认物理条件和 768 块预算。启用原生思考、温度及动作保护。未设早停、未训练、未注入记忆。

| seed / 卡 | 末态 | 首次块末成功 | 终止 / 块 | 局内秒 | model_ms 中位数 | 峰值 allocated / reserved GiB | 总 MiB |
|---|---|---:|---|---:|---:|---:|---:|
| 0 / 1 | 2/2 | 60 | task_done / 131 | 101.31 | 495.0 | 18.231 / 18.459 | 90.40 |
| 1 / 3 | 2/2 | 50 | chunk_budget / 768 | 508.34 | 497.0 | 18.202 / 18.420 | 107.84 |
| 2 / 4 | 2/2 | 53 | chunk_budget / 768 | 509.61 | 501.3 | 18.201 / 18.404 | 107.73 |
| 3 / 5 | 2/2 | 54 | chunk_budget / 768 | 515.24 | 495.7 | 18.231 / 18.459 | 107.87 |
| 4 / 6 | 2/2 | 50 | chunk_budget / 768 | 509.19 | 500.2 | 18.201 / 18.404 | 108.11 |

- **时间与行为。** 5/5 成功，全部在第 50–60 块首次达到块末成功，之后每块结束都保持成功。4/5 仍耗尽预算。因此块数还反映停机行为，不能直接视作抓持难度。按 [Suite.trial](../../ora/playground/suite.py#L169) 的 `elapsed_seconds`，均值 428.74 秒，中位 509.19 秒。共 3,203 块，按总块数除以累计局内秒得每路 1.49 块/秒。[plan1](../../ora/playground/suite.py#L210) 从发观测到动作的延迟含期间思考，合并 p50/p95 为 499/564 ms，首块 5.73–6.28 秒。推理与执行重叠，不相加。
- **端到端。** 五路同时启动到最后退出共 557.35 秒，含模型加载、场景初始化、[worker 到达抖动](../../ora/playground/suite.py#L300)、渲染、录像与退出。按这一批折算 **32.3 局/小时**。理想连续补位、无额外开销的算术估算为 `5×3600/428.74 ≈ 42.0` 局/小时，未实测长期稳态。若全部按双瓶长度跑 270 局，约 32.2 GPU 小时，九条等长 30 局串行作业分两波约 7.15 小时，按冷启动批次约 8.36 小时。实际随条件和方法变化。
- **显存与利用率。** [SimulationServer._handle_admitted_client](../ora_sim/serve.py#L146) 打印 PyTorch 进程峰值。另按约 2 秒间隔采 `nvidia-smi`，取各局 JSON 落盘时间往前 `elapsed_seconds` 的近似活动窗口，1,034 个卡采样点，平均 GPU 利用率约 56.5%，整卡最高 19,936 MiB，包含 EGL 等。样本无法证明单卡多副本的安全余量或长上下文峰值。
- **落盘。** 统计每局同名 JSON、步骤 JSONL、MCAP、MJB、NPZ。合计 521.95 MiB，均值 104.39 MiB，其中 [SimStateLog](../../ora/playground/recording.py#L77) 的 MJB 约 86.25、NPZ 0.91、[MCAP](../../ora/playground/mcap_log.py#L99) 16.91、两种 JSON 合计 0.32 MiB。按相同分布 270 局约 27.5 GiB。若额外存未压缩 RGB，每次采集 `3×450×600×3 = 2,430,000` 字节，按 3,208 次采集外推另需约 392 GiB。优先存一次线传 JPEG 后复用引用。未测训练、特征库或精确逐 tick 记录开销。
- **日志交叉检查。** 5 个 [Recorder.close](../../ora/playground/recording.py#L205) 均报告空 dropped。seed 0 有 132 次采集、138 次策略观测、131 份动作、10,971 份关节采样和 646 个 NPZ 时点。[SimStateLog.tap](../../ora/playground/recording.py#L85) 的间隔量化至实际步长。4 个预算结束局各有 768 份 `/action` 和 `chunk_done`，却仅有 767 个 `chunk_start` 与 767 行步骤 JSONL。[最后一块改走顺序执行](../../ora/playground/suite.py#L257)，[chunk_start 只随流水采集记录](../../ora/playground/station_server.py#L442)，末次 debug 也可能未读。五局 MCAP 的 `/episode` 中逐动作 token 事件全部为 5 个 ID。应以实际执行事件核账。

**证据位置。** Amax 的 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-memory-m0/` 下，`native/{start,finish}` 为整批时钟，`native/<gpu>/{launch,policy,station}.log` 为服务日志，`native/<gpu>/put_plastic_bottles_in_bin/seed-NNN.*` 为逐局记录。`util.csv`、`summary.log`、`score_timing.log` 是采样与汇总。首次成功取 [chunk_done.metrics](../../ora/playground/station_server.py#L461) 首次为真。独立审计数据留在服务器。

<a id="four"></a>

### 5.1 四瓶限时筛选

**将四瓶、128 块作为 M1 开发起点。** 双瓶的五局在第 128 块时已经全部成功。为判断同一任务族有无难度空间，保留相同版本、种子 0–4、默认物理、固定 `bottle_0` 和禁缩放，改用 [--randomization 与 --num-chunks](../../ora/playground/suite.py#L392) 设 `bottle_count=4`、预算 128。改数量也改变布局，预算末段还会触发顺序执行，两个样本不能用来估计单一因素的因果效应。

| seed | 最终入桶 | 首次块末全部入桶 | 局内秒 | 总 MiB |
|---|---:|---:|---:|---:|
| 0 | 3/4 | 未达到 | 114.82 | 110.71 |
| 1 | 4/4 | 120 | 117.29 | 110.58 |
| 2 | 4/4 | 125 | 113.70 | 110.65 |
| 3 | 4/4 | 127 | 112.52 | 110.67 |
| 4 | 4/4 | 116 | 112.67 | 110.65 |

五局都耗尽 128 块，末态成功 **4/5**，共 19/20 瓶入桶。唯一失败只说明在给定预算内未完成。成功集中在第 116–127 块，时间不足是强替代解释。小样本不能证明难度适中或接触失稳。M1 应保留成功所需块数、实际手指接触与运输脱离诊断。

同一 [trial 计时口径](../../ora/playground/suite.py#L286) 平均每局 114.20 秒，峰值 allocated / reserved 最高 18.372 / 19.055 GiB。每局同名文件均值 110.65 MiB，其中 MJB 106.46 MiB。按此长度，270 局需要约 8.56 GPU 小时，九条等长 30 局作业分两波约 1.90 小时、29.2 GiB 原生记录。全部原始 RGB 另需约 78.8 GiB。以上是按 B0 局内耗时的估算，未加重建、重试、历史输入和 M2 记录成本。训练吞吐不在本次审计范围。

首轮有 4 个策略进程在 [端口绑定](../ora_sim/serve.py#L297) 时遇到 `EADDRINUSE`，未进入评测。换空闲端口后按原配置补齐，未替换任何已评分结果。该批不同步启动，不报告冷启动并发吞吐。证据在同一目录的 `four/1/`、`four-retry/{3,4,5,6}/`、`summary-four.log` 和 `score_timing.log`。
