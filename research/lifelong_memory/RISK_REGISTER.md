# M0 · 风险登记与放行条件

**当前建议是推进 M1 验证，暂缓记忆方法比较。** 最高优先级是排除旧状态泄漏、虚假物理变化和时间错配。下表的停止条件是针对下一项实验的研究建议。M0 没有训练，也没有验证 H1–H5。

## 影响基线或因果解释的风险

| 级别与风险 | 已知证据 | 下一步验证和失败处置 |
|---|---|---|
| P0 · 两版成功定义不同 | [ABC 新版](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/bottles.py#L570) 加入桶口朝向。[旧 trial](../ora_sim/trial.py#L20) 和 [layout._sources](../ora_sim/layout.py#L44) 固定另一版。 | M1 保留本次隔离部署，核对实际导入路径、子模块与 `bin_upright_z` 字段。不同口径分开归档。 |
| P0 · 跨局 GDN、路由或任务泄漏 | [HFSession._commit](../ora_sim/hf_session.py#L94) 回退动作 KV 时保留线性层。[SglangSession.reset](../../serving/sglang/serve.py#L756) 沿用旧 context。[_reset](../../ora/playground/stations/abc_da.py#L289) 与模型关闭相互独立。 | 以独立进程 B 对照 A→B、A′→B，分别核对首帧、缓存、首个自由路由与动作。差异未定位前停止比较记忆方法。 |
| P0 · 物理开关未生效或残留 | [crank 构造](../../ora/playground/stations/abc_da.py#L197) 不传 profile。[apply_physics_profile](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/physics.py#L56) 原位裁剪。[瓶型缓存](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/randomization/tasks/bottles.py#L307) 能复用编译模型。 | 新建环境，默认→低摩擦→默认逐次核对编译矩阵与实际 collision pair。只看到 metadata 变化视为失败。 |
| P0 · 利用真值或文件名 | [_observe](../../ora/playground/stations/abc_da.py#L635)、[Recorder.observation](../../ora/playground/recording.py#L132) 携带指标，[capture_state](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L856) 携带物理条件。 | 只允许 A 通道的可见输入与执行结果。屏蔽路径、种子、条件、绝对时间和评估标签。替换 B/C 后检查检索、输入与写入记录。历史失败同样保留，但在线不能按真值筛选。 |
| P0 · 命令被误作实测或错一块 | [采集和执行](../../ora/playground/station_server.py#L426) 并行，[末段](../../ora/robot/yamctl.c#L793) 依赖后继。[_copy](../../ora/playground/stations/abc_da.py#L568) 的 8 个缓冲区会循环覆盖。 | M2 当场复制，分别保存决策、起步混合、块边界和关节轨迹。核对相邻时间与总 tick，验证记录开关不改动作序列。对齐失败的数据保留作诊断，禁止进入记忆库。 |
| P0 · 任务饱和或失败与物理无关 | [原生评分](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/bottles.py#L595) 只检查入桶。[双瓶](REPOSITORY_AUDIT.md#cost) 5/5、[四瓶](REPOSITORY_AUDIT.md#four) 4/5，均为默认物理。四瓶成功都靠近 128 块边界。 | M1 对照同种子双 profile，必要时以 192 块复核时间截断。分离无接触、未抬升、运输脱离、放偏及停机问题。若观察到的差异与稳定抓持无关，先修改干预或缩小结论。 |

## 会扭曲结果解释或资源估算的风险

| 级别与风险 | 证据及处置 |
|---|---|
| P1 · 属性混杂 | [瓶体惯量](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/randomization/assets/water_bottles.py#L212) 和 [质量加权评分中心](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/bottles.py#L127) 随物体属性变化。固定瓶型并锁定尺度、桶色和照明。先在同一姿态上验证只换外观时物理数组相同、只换物理时接触前像素相同。全局摩擦不能解释为单瓶材质迁移。 |
| P1 · 旧数量、时钟或并发残留 | [_resolve_bottle_count](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/randomization/tasks/bottles.py#L231) 可沿用上局数量。[站端时钟](../../ora/playground/stations/abc_da.py#L114) 在构造时设置。[断连清理](../../ora/playground/station_server.py#L308) 取消的是异步任务。显式传数量和 seed，测试重建站点与复用时的边界 tick。异常后重建物理端，按局恢复。 |
| P1 · 时间、额外信息量或采样伪增益 | [HFSession._generate](../ora_sim/hf_session.py#L175) 按 seed 和 turn 派生采样，历史前缀会改轮次。[原生重复保护](../../serving/sglang/serve.py#L649) 还可调温。B2、B4 匹配读数、预算和注入路径，记录首个分叉、温度和耗时。若有增益，再做错配结果对照。 |
| P1 · 把三条流当成数百个独立样本 | [计划 §3.5](RESEARCH_PLAN.md#L346) 区分 Pilot 与确认阶段。按流配对，报告逐流与逐阶段结果。控制条件顺序，隔离开发和正式种子。只把 Pilot 作为去留判断，不用它证明显著性、长期学习或跨任务泛化。 |
| P1 · 末态、曾成功与故障混淆 | [Suite.trial](../../ora/playground/suite.py#L266) 与 [worker._observe](../ora_sim/worker.py#L103) 的采样频率不同。保留 evaluator 的 ever、块完成时的 ever、末态、停止原因和基础设施异常。不可挑最优历史帧作为成功。 |
| P1 · 记录不完备、存储被低估 | [Recorder.close](../../ora/playground/recording.py#L205) 会返回丢失和写入错误，[SimStateLog](../../ora/playground/recording.py#L72) 每局附带模型。[Suite.trial](../../ora/playground/suite.py#L228) 收到动作先返回，末块 debug 可能尚未入日志。核对实际消息数、场景文件、丢弃数与帧关联。按录制配置分别计价，不能用压缩视频体积推导无损输入体积。 |
| P1 · 断点续跑写错流或丢历史 | [Suite.worker](../../ora/playground/suite.py#L310) 只看任务与 seed，录像重试会[删除同名文件](../../ora/playground/suite.py#L155)。独占方法×流，按局、尝试号分目录。恢复时验证快照和前序连续，失败尝试不可重复提交。 |

进入 Pilot 的条件是 [M1 复现与隔离](IMPLEMENTATION_MAP.md#reset)、M2 动作对齐、M3 在相同清单下的输入预算验证均通过。若 B4 的优势在打乱结果后保留，应优先考虑视觉检索或前缀效应。若 B2 已足够，不据此引入更复杂的结构。
