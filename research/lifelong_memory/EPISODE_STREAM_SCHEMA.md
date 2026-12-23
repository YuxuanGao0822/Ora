# M1 回合清单与续跑约定

## 正式配对

FreshOra 配置为 **6 条流，每流 4 局，共 24 局**。每个场景种子 `100–105` 单独组成一条 `seed-{seed}` 流。[`make_manifest`](environments/episode_stream.py#L4) 按传入的种子、预算、条件顺序枚举，`index` 在流内从 0 开始。每个预算按同种子配对 P0 与 P1，两个预算分别汇总。四局均从新场景和新策略会话开始，192 块的局独立运行。

| `index` | `budget`（动作块上限） | `condition` | `friction` |
|---:|---:|---|---|
| 0 | 128 | P0 | `null` |
| 1 | 128 | P1 | 0.15，仅指瓶接触 |
| 2 | 192 | P0 | `null` |
| 3 | 192 | P1 | 与 `index=1` 相同 |

每行另含 `stream`、`seed`、`policy_seed=0`、`suite=abc_crank`、`task=put_plastic_bottles_in_bin`、`bottle_count=4`、`bottle_variant=bottle_0` 和 `randomize_scales=false`。[`FingerBottle.advance`](environments/physics_randomization.py#L58) 在 P0 使用原生步进。P1 仅对匹配的手指与瓶体接触调用 [`_intervene`](environments/physics_randomization.py#L84)，设置两个切向摩擦分量。该值不代表全场摩擦上限。

## 落盘与恢复

路径均相对本次运行根目录。[`StreamState.__init__`](stream_state.py#L31) 将每条流的清单发布到 `manifests/<stream>.jsonl`，一行一局，方法间共享。结果按 `<method>/<stream>/<index:06d>/` 隔离。正式方法名为 `FreshOra`。

1. [`begin(index)`](stream_state.py#L67) 独占当前方法与流，只能领取下一局。每次尝试创建独立的 `attempt-*/`，保留中断现场。
2. [`commit`](stream_state.py#L88) 将局号 `index`、尝试目录名 `attempt`、评测摘要 `summary` 和外部快照 `external` 一起发布为本局的 `commit.json`。任务失败照常提交。[`_publish`](stream_state.py#L14) 用完整临时文件创建只读硬链接，清单和提交均接受相同内容的重复发布，拒绝覆盖冲突记录。
3. 基础设施中断时不提交，[`close`](stream_state.py#L98) 或进程退出释放锁。重启后 [`commits`](stream_state.py#L46) 核对提交顺序与对应尝试目录，[`next_index`](stream_state.py#L58) 取连续提交数。只重跑未提交局，汇总时只读提交记录引用的尝试。

## 数据与验证边界

正式运行每局 `external={}`，不检索历史，不启用记忆算法。[`policy_input`](policy.py#L12) 仅投影三视角 JPEG 和 20 维实测本体，[`FreshOra.start`](policy.py#L62) 单独接收原始任务与固定策略种子。场景种子、清单、路径、条件、摩擦和评测标签不进入策略。[`close_episode`](policy.py#L136) 关闭当前会话并检查缓存引用。

A → B、A′ → B 与 Process Restart 用于检验同一 B 在不同前序或进程下的复位一致性，单独记录，不计入 24 局。[`test_restart_resumes_only_after_committed_failure`](tests/test_memory_persistence.py#L33) 使用无语义哨兵验证提交恢复，[`test_separate_streams_methods_and_one_writer`](tests/test_memory_persistence.py#L69) 验证隔离与独占。这些存储测试与模型复位测试分开判定。

## FreshOra 文件与时标

[run_stream](runner.py#L85) 的根目录为 Amax 的 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-memory-m1/fresh`，复位探针用同级 `reset`。示例 `FreshOra/seed-100/000000/commit.json` 内的 `attempt` 与该文件同级。下面的各项相对这个尝试目录。[正式结果表](evidence/m1/episodes.csv)保留每条路径。

| 文件 | 写入函数与含义 |
|---|---|
| `first.npz` | [BottleEpisode.__enter__](environments/task_wrapper.py#L26) 保存重置后尚未执行动作的 `rgb[3,450,600,3]`、`jpeg0..2`、`state[20]`。只留首帧用于复位和配对检查。 |
| `session.json` | [run_episode](runner.py#L62) 保存策略进程 pid、原始指令、开始和结束时的缓存计数及释放检查。若模型发结束路由，另记 `terminal`。 |
| `commands.jsonl` | [FreshOra.step](policy.py#L84) 和 [BottleEpisode.submit](environments/task_wrapper.py#L49) 每个已发块一行。`chunk` 从 1 起，`turn_id` 从 0 起，`observation_tick` 为观测复制时的站端步，`route_id` 为本次调用的首个自由路由，`token_ids[5]` 是一组码，`actions[5,20]` 为联合解码，`ik[5,14]` 为规划节点。另记采样、token 和耗时。不把观测时刻当成执行完成时刻。 |
| `oracle/scene.mjb`、`initial.npz`、`contacts.json` | [FingerBottle.save](environments/physics_randomization.py#L101) 保存基础物理模型、初始 `qpos/qvel/ctrl`、逐 geom 参数、逐对原始及实测摩擦、首次接触步和累计数。覆盖范围见[干预说明](PHYSICS_INTERVENTION.md)。 |
| `oracle/execution.npz` | [_record](environments/task_wrapper.py#L44) 与 [finish](environments/task_wrapper.py#L58) 每个 2 ms 步存插值关节命令 `hold`、实测关节 `measured`、执行器 `ctrl`、积分后 `qvel`、`time_s`，共 N 行。`qpos` 额外含第 0 行初始位置。第 k 个物理步读 `qpos[k]`、`hold[k-1]`、`measured[k-1]`。 |
| `oracle/physical.npz`、`physical.json` | [Diagnostics.save](environments/diagnostics.py#L186) 包括 reset 在内 N+1 行。位姿与相对变换按步记录，法向力与力模数组依次为步、瓶、臂、指。事件用 `name/arm/grasp_tick` 归并同一次双指夹持。逐瓶记录初末位姿、入桶、接触秒数、漂移和各事件标记。 |
| `oracle/chunks.json` | [finish](environments/task_wrapper.py#L58) 保存原生块完成时的成功和入桶数。`commit.json.summary` 另记预算、实际块数、末态、首次成功块、停止原因、最后积分后结果、总步数、外推计数、耗时与代码 SHA。 |

物理步和动作块不等长。首块有启动混合，后续目标点每 1/30 秒更新。[原生播放器](../../ora/robot/yamctl.c#L793)可在前块末段使用后继首节点。同一局的末段没有后继时延续前一斜率，计一次 `underflows`。不要把一次末段外推解释成推理故障，也不能把总步数按块均分成严格的作用区间。

`StreamState` 的恢复粒度是一整局。进程退出时未发布的尝试仍在原目录，重启不会从中间动作继续。原子发布适用于本次文件系统上的单个 journal 记录，不保证突然断电时所有独立文件也已同步。不同配置须分运行根目录，跨版本恢复前检查 `summary.git_sha`。固定带 [replay](fixed_action_replay.py#L43) 的 `trajectory.npz` 中 `qpos` 和 `qvel` 都含初态，因此同一步读相同下标。
