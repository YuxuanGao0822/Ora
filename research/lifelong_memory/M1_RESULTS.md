# M1 验收 · Frozen Ora 与四瓶物理干预

**可以重复干预夹持过程，尚不具备把任务分数解释为跨局经验收益的证据。** 同一批 6 个种子，128→192 块使 P0 从 3/6 提升至 6/6，P1 从 2/6 提升至 5/6。物理差异主要见于夹持漂移与失载。建议停在 M1，先审查 [任务敏感性](TASK_SENSITIVITY.md) 再定方向。

## 证据范围

M0 基准为 `480794575ee2d1a0f2cce8ee625e61803d40868b`。以下路径相对于 Amax 的 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-memory-m1/`。ABC 固定 `48701ce5a242f5ce9e86b107aa5a2bff4448f870`，MuJoCo 4.0.1。模型、仿真器、种子和复现命令见 [M1_PROTOCOL](M1_PROTOCOL.md)。每次从 GitHub 获取后核对 SHA，闭环运行时离线分析使用独立 checkout。仅提交代码、说明和数值证据，模型、图像与完整场景留在 Amax。

| 阶段 | 代码提交 | 原始日志或数据 |
|---|---|---|
| 持久化和输入边界 | `094ab48` | `logs/infra-094ab48.log`，8 项通过 |
| 初筛和重建空对照 | `e7cb98b`、`7b3b3ce` | `logs/event-e7cb98b.log`，`replay/*/`，`logs/replay-*.log` |
| 统一事件定义、复位和正式回放 | `9023ad14826eafad8ea0ca4ea30d7efb799b8a04` | `logs/{event,profiles,reset}-9023ad1.log`，`profiles/`，`reset/`，`calibration/`，`logs/calibration-*.log` |
| 集成验收、Fresh Ora | `736e0413f8be2f7fd92d13779ff7cd685b053cfc` | `logs/{replaytests,suite}-736e041.log`，`logs/card-*.log`、`logs/fresh-{100..105}.log`，`fresh/manifests/`，`fresh/FreshOra/` |
| 离线配对、复测与接触运动 | `9e7b209`、`d56293b`、`6a7cb6158b605f7b80d482e94a0556bf4e3786ce` | `validation/<seed>/{P0,P1}/`，`logs/validation-*.log`，`motion/`，`fresh/evaluation/`，`logs/suite-6a7cb61.log` |
| 逐局物理复现 | `ad64023105c22c04c55a2ec98f0a1439341451c4` | `logs/suite-ad64023.log`，24 条轨迹逐步比较 |

## 必需测试

在站端 Python 设置 `M1_ROOT` 后运行 [指定测试输出](evidence/m1/tests.txt)，7 个文件、22 项通过，零跳过。该次测试读取先前真实仿真与模型探针产物，用时不含 GPU 采集。

闭环结束后再加入 [test_rollout_reproduction](tests/test_rollout_reproduction.py#L15)。[最终全套运行](evidence/m1/tests-full.txt)共 8 个文件、23 项全部通过，耗时 191.202 秒。每局重新建场，并按其原始条件回放保存的 500 Hz 插值命令。24/24 局每步位置、速度、逐瓶 `physical.json`、模型与接触 `contacts.json`、成功标记及入桶数均相同。这里检验物理复现。没有对整个 24 局矩阵做第二次全长模型生成，也未测试跨硬件一致性。

| 文件 | 通过 | 实际检查 |
|---|---:|---|
| [test_determinism](tests/test_determinism.py) | 2 | 相同清单顺序、方法共享、冲突拒绝 |
| [test_episode_reset](tests/test_episode_reset.py) | 3 | 三个进程、七次会话、五个 B、初态与首块逐元素比较 |
| [test_memory_persistence](tests/test_memory_persistence.py) | 3 | 进程中断、失败局也提交、外部值恢复、幂等、流与方法隔离 |
| [test_no_privileged_leakage](tests/test_no_privileged_leakage.py) | 3 | 注入真值字段不改变投影，缓冲区独立，额外维度被拒绝 |
| [test_physics_profile_isolation](tests/test_physics_profile_isolation.py) | 2 | 同一 seed 重建、模型字段与初态、实际目标对、桌面、桶及其他接触 |
| [test_fixed_action_replay](tests/test_fixed_action_replay.py) | 2 | 源轨迹与空重建、重复回放、分叉时刻、物理后果 |
| [test_physical_event_logging](tests/test_physical_event_logging.py) | 7 | 负载、转手、重抓、开指和下落顺序、观察截尾、计时与逐瓶掩码 |

### 独立性与持久化

[reset_probe](runner.py#L108) 的五个 B 来自独立、A→B、A′→B、全新策略进程及独立流。[复位逐局表](evidence/m1/reset.csv)记录三个策略 PID。A 与 A′ 关闭前各有 24 层已初始化 GDN，分别驻留 1056、1052 个 token。[close_episode](policy.py#L136) 关闭对象并检查旧 cache 和各层弱引用均已释放。[start](policy.py#L62) 检查下一局 8 个 KV 长度为零，24 层 GDN 卷积、递归、历史标记为空，位置、轮数、重复与温度状态复位。全程未用清空显存分配器代替会话重建。

五个 B 的 `oracle/initial.npz` 位置速度与 `first.npz` 三视角 RGB、JPEG 字节、本体完全相同。跳过强制开场后，第 1 个自由轮均选 `action`，路由 ID 252002。首组码均为 `[252002, 251684, 251911, 250516, 249553]`，联合解码的 100 个数逐一相同。[StreamState.external](stream_state.py#L62) 的独立持久化由 [进程中断测试](tests/test_memory_persistence.py#L33) 验证。Fresh Ora 的外部值始终为空。

### 固定带物理证据

[校准逐瓶表](evidence/m1/replay.csv)及[接触级验证](PHYSICS_INTERVENTION.md)显示 P0、P1、P2 分别入桶 4、3、2 瓶。瓶 2 在相同指令下依次更早失去夹持，不同处理的第一处物理差异与指瓶首次接触吻合。三档重复均完整复现。补充的 [6 条 P0 命令带](evidence/m1/validation.csv) 从 21/24 降到 18/24 瓶，整局成功却均为 3/6。变化集中在 100 和 103 两个种子。物理效果存在且依赖场景，没有证据说明所有轨迹都会恶化。

## Fresh Ora 闭环

[run_episode](runner.py#L62) 共提交 24/24 个配对单元，全部使用 `736e041`，策略种子 0。全部为 `chunk_budget` 结束，实际完成 3,840 块、321,204 步。没有上下文耗尽或基础设施缺局。各局外推计数均为 1，与 [原生末块无后继](../../ora/robot/yamctl.c#L793) 一致。最后块成功和入桶数与最后积分后评测一致。Amax 上 `fresh/` 含 MJB 和诊断约 3.12 GB。实跑时用 5 张 A100、6 个实例，复位及回放数据另计。

[原始逐局](evidence/m1/episodes.csv) · [逐瓶](evidence/m1/bottles.csv) · [同种子差](evidence/m1/paired.csv) · [汇总 JSON](evidence/m1/report.json) · [逐种子与物理判读](TASK_SENSITIVITY.md)。下表成功分母 6 局。其余计数以每格 24 个瓶次为分母，每瓶同类事件最多记一次。不同事件可发生在不同尝试中。接触秒数含未接触的零值，漂移为夹持过的瓶的最大相对平移再取均值。

| 条件 | 成功 | 入桶 | 有效夹持 | 稳定抬升 | 滑移标记 | 未开指下落 | 开指释放 | 截尾 | 接触 s | 漂移 mm | 秒/局 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P0 128 | 3/6 | 21 | 23 | 22 | 1 | 7 | 8 | 5 | 2.909 | 4.1 | 130.1 |
| P1 128 | 2/6 | 19 | 21 | 20 | 3 | 13 | 4 | 2 | 2.357 | 11.6 | 132.9 |
| P0 192 | 6/6 | 24 | 24 | 24 | 1 | 7 | 12 | 0 | 3.373 | 4.6 | 174.1 |
| P1 192 | 5/6 | 22 | 23 | 22 | 4 | 14 | 5 | 0 | 2.774 | 13.2 | 187.6 |

**最一致的物理差异是夹持期间的相对漂移。** [compare](evaluation/evaluate_fresh_ora.py#L91) 限同名且两侧均曾夹持的瓶，先在 seed 内平均再跨 seed。P1−P0 在 128 块、192 块分别为 +7.2 mm（20 个匹配瓶次）、+9.1 mm（23 个）。两个预算各 6/6 seed 方向相同，预算之间共享前缀。峰值漂移会包括触桌调整与重抓，不能当成空中滑移。按 [transport](evaluation/transport.py#L17) 的更严格定义，90 次有合格离地窗口的闭环夹持中没有一次持续空中平移达到阈值。[逐次记录](evidence/m1/transport.csv)及[接触点速度](evidence/m1/motion.csv)支持把失载、姿态变化与滑移分开报告。

**配对复核。** [verify_episode](evaluation/audit_pairs.py#L16) 和 [prefix](evaluation/audit_pairs.py#L65) 检查了 24 局。每个 seed 四局的初始 `qpos/qvel/ctrl`、图像、编码字节、本体、记录的场景参数和原始 prompt 相同，正式外部快照为空。12 对 P0/P1 在 11–15 个完全相同的动作块后出现不同命令，首次状态差异都在首次指瓶接触那一步。P1 两预算合计修改 260,978 个指瓶接触点，P0 修改 0 个。各类非目标对摩擦一致。见 [contacts.csv](evidence/m1/contacts.csv)、[prefixes.csv](evidence/m1/prefixes.csv) 及 `logs/prefix-6a7cb61.log`。

**预算解释。** 两条件各有 3 个种子在延长后由失败翻为成功，没有反向翻转。唯一仍失败的是 P1 seed 102，瓶 3 有 9 次双指负载却未抬起，瓶 1 未触及。所有未入桶的瓶都没有满足 `slip` 或 `drop` 判据。不能把成功率差写成滑移导致的任务失败。详见[预算和反例](TASK_SENSITIVITY.md)。

## 验收与下一项决策

| 标准 | 判断和依据 |
|---|---|
| 1. 独立与连续进程复位 | 通过。[五个 B](evidence/m1/reset.csv)和[首块全量比较](tests/test_episode_reset.py#L55)吻合。 |
| 2. 外部持久化和隔离 | 通过。[进程中断、重复提交与跨方法隔离](tests/test_memory_persistence.py#L33)实测通过。 |
| 3. 目标接触和物理恢复 | 通过。[重建测试](tests/test_physics_profile_isolation.py)和[实测接触表](evidence/m1/contacts.csv)均支持。每条正式流还包含同一 seed 的 P0→P1→P0。 |
| 4. 相同动作的物理结果 | 通过。[校准带](PHYSICS_INTERVENTION.md)可定位到同一瓶更早失载，[其他命令带](evidence/m1/validation.csv)显示效应异质。 |
| 5. 配对完整性 | 通过。[24 局](evidence/m1/episodes.csv)，无缺失、无重复、单一闭环提交。 |
| 6. 区分时间与物理困难 | 通过。[长短前缀](evidence/m1/prefixes.csv)显示可恢复的 6 局与 1 局持续抓起困难。两种原因在同一局中可共存。 |
| 7. 可复现性与输入边界 | 通过本轮范围内的核查。[24 局逐步回放](evidence/m1/tests-full.txt)、[模型输入投影](policy.py#L12)、[进程调用](runner.py#L62)、[独立与连续复位](tests/test_episode_reset.py)及同种子前缀均符合协议。未发现真值进入策略输入。 |

**研究决策。** 建议保留这一仿真任务做机械诊断。若目标是夹持稳定性，先用未参与当前筛查的新场景确认早期失载、重抓代价与漂移的差异能否复现。若目标明确为持续空中滑移，先调整干预或重新选任务。当前 192 块成功率接近饱和，128 块易混入预算效应。现有结果不支持直接开始记忆研究。未执行 270 局 Pilot、M2、训练或实机工作。
