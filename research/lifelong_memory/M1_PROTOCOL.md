# M1 · 冻结 Ora 的跨回合实验前提

**本轮只检验物理交互是否可测、可干预、可复现。** [研究计划](RESEARCH_PLAN.md)的长期问题是跨局经验能否改善策略。本轮只有 Fresh Ora，无历史输入，无法估计经验带来的收益。以 [M0 的 4807945](https://github.com/YuxuanGao0822/Ora/tree/480794575ee2d1a0f2cce8ee625e61803d40868b/research/lifelong_memory) 为审计基准。旧记录只读。M0 的全局摩擦试案与 270 局设想不适用于 M1。

## 假设与反证

* **独立性。** 相同 B 在邻接历史、进程或流改变后应给出相同初态、第一自由路由以及首块动作。会话残留、场景复位偏差或策略采样不稳定都可能产生伪迁移。任何分叉都先定位，不以平均分相似代替复位检查。
* **可干预性。** 保持命令不变，只有第一次目标接触之后才允许轨迹分叉。若原生回放不能复现、无改值的约束重建产生差异、非目标接触改值或只有终态分数变化，就不能据此归因于夹持稳定性。见 [定向干预与回放](PHYSICS_INTERVENTION.md)。
* **任务敏感性。** 同一场景下减少切向摩擦可能缩短夹持、增加相对漂移或引起提前失载。替代解释包括接近偏差、桶沿碰撞、正常放下、末块外推和预算不足。对照 128 与 192，另看长局第 128 块的状态、配对前缀和同次抓持的逐步记录。若只有分数差或差异仅来自时间不足，不据此启动经验研究。

## 固定配置和执行边界

| 项目 | 配置与来源 |
|---|---|
| 任务 | [make_manifest](environments/episode_stream.py#L4) 和 [REQUEST](environments/physics_randomization.py#L10) 固定 `abc_crank/put_plastic_bottles_in_bin`，`bottle_count=4`、`bottle_variant=bottle_0`、`randomize_scales=false`。场景 seed 与策略 seed 分开。 |
| 会话 | [FreshOra](policy.py#L42) 复用 [SimulationBackend.open_session](../ora_sim/serve.py#L126)，原生 `models/bf16-88b95839`、BF16、eval、冻结参数、策略 seed 0。每轮由 [HFSession._generate](../ora_sim/hf_session.py#L163) 基于 seed 和 turn 重置采样器。使用原生 SIM 采样、强制开场思考、防重复与自适应温度。 |
| 观测 | 每局同一原始指令 `put the plastic bottles in the bin`。按 [Suite.trial](../../ora/playground/suite.py#L145) 采用 studio/white、abc-sim、lockstep，三路 450×600 RGB 经 JPEG-85 与 20 维本体送入独立策略进程。相同观测可复用于后续思考。见 [投影](policy.py#L12) 和 [IPC](runner.py#L20)。 |
| 执行 | [SglangSession.infer](../../serving/sglang/serve.py#L638) 复用路由，实际调用 Transformers [HFSession](../ora_sim/hf_session.py#L18) 和 [SimulationBackend.decode](../ora_sim/serve.py#L136)。5 个 FSQ ID 联合解码成一个 5×20 块，原生 [submit](../../ora/playground/stations/abc_da.py#L506) 做 IK 并插值，speed=1。30 Hz 节点、500 Hz 物理步。仿真时钟原点固定为 1024 秒，未改控制器。 |
| 观测和结算 | [BottleEpisode.submit/finish](environments/task_wrapper.py#L49) 用块开始快照规划下一块。首块或迟到块按 [原生逻辑](../../ora/playground/stations/abc_da.py#L543) 在起步混合前复制，第 2 块可再次使用 tick 0。末块不等后继。停止时 drain，等所有已发块完成。沿用 [Suite.trial](../../ora/playground/suite.py#L266) 和 [原生块完成](../../ora/playground/stations/abc_da.py#L491) 的最后一次 `success`，另存末次积分后掩码和首次成功块。预算到达照常评分，策略 `task_done` 不保证成功。本入口遇到 [上下文耗尽](../ora_sim/hf_session.py#L168) 或基础设施异常会报错、保留未提交尝试。原生 [Suite](../../ora/playground/suite.py#L297) 另有 `token_limit` 计分分支，不能将缺局当作已完成。 |
| 隔离 | [StreamState](stream_state.py#L28) 按方法、流和尝试隔离，正式运行每局 `external={}`。物理参数、模型文件、接触、真值和评分仅由站端写入调度或离线评测文件。无检索接口、无训练、无实机调用。详见 [清单和状态](EPISODE_STREAM_SCHEMA.md)。 |

## 实验顺序

1. [复位探针](runner.py#L108) 做 7 个短局，A 为 seed 100、P1、2 块，A′ 为 seed 101、P2、3 块，B 为 seed 102、P0、1 块。进程一独立跑 B，进程二依次跑 A→B、A′→B，进程三重开已完成的 A→B 流并跳过两局，再在两条新流各跑 B。前序测试覆盖非空 GDN/KV 和动作历史，未要求短前序碰到瓶子。[物理探针](runner.py#L118) 另做同一 seed 的 P0→P1→P2→P0 且不推理。持久化测试用独立非语义值。复位探针依赖三组 PID，若中断应保留原现场并用新目录重做整组。
2. [固定动作](fixed_action_replay.py#L65) 只读 M0 seed 1 成功的完整 500 Hz 轨迹，包含四次抓运。比较原生、重建空对照、候选系数。按[筛查结果](PHYSICS_INTERVENTION.md)在闭环前锁定 P1=0.15、P2=0.05。固定带重新建场重复验证。重复是数值复现，独立校准场景仍只有 1 个。
3. [闭环](runner.py#L128) 在 100–105 六个开发场景上，按每流 P0/128、P1/128、P0/192、P1/192 独立跑满矩阵，共 24 局。P2 不进闭环。GPU 1、3、4、5 各跑 100、101、102、103，GPU 6 运行两个独立进程分别跑 104、105，同种子的四局始终同卡。墙钟包含建场、执行和落盘，排除常驻权重初始化。不同卡负载不等，不将延迟差解释为摩擦效应。
4. [evaluate](evaluation/evaluate_fresh_ora.py#L128) 以 seed 为配对单位，报告每格成功和逐瓶计数，以及 P1−P0、192−128 同 seed 差值。四瓶共享场景，六个种子各重复四种条件，不能把 96 个瓶次当成独立样本。漂移限已夹持瓶，配对漂移限两侧都夹持过的同名瓶，存在选择效应。
5. [audit](evaluation/audit_pairs.py#L84) 逐局复查观测、初态、接触、实际执行及策略边界。用 [prefix](evaluation/audit_pairs.py#L65) 比较路由、动作 token、解码值、IK、观测步号和 qpos。最后一段因 [select_segment](../../ora/robot/yamctl.c#L793) 可使用后继首节点，长短局即便 128 块命令相同也可在最后约 17 步出现不同。另用 [transport](evaluation/transport.py#L17) 在同一次双指夹持内，对连续离开其他支撑且升高 ≥30 mm 达 100 ms 的区间重取第一个负载点为原点。只把双指同时加载时持续 ≥30 ms、相对平移 ≥15 mm 的运动记为额外空中滑移指标。它排除了纯转角触发，仍无法直接测量材料表面微滑。

## Amax 复现入口

下列命令仅在 Amax 的新运行目录执行。保留原始目录避免混用 journal。实际 SHA、日志目录和测试见 [M1_RESULTS](M1_RESULTS.md)。检查主仓 HEAD 及 ABC Git pin 后使用 M0 同一站端、策略环境和已部署的相同 ABC 资产。`PYTHONPATH` 中的 `abc-pin` 优先于环境中旧的 ABC 安装。

```bash
cd /data1/workspace/gaoyuxuan2/ora-runtime
R=$PWD
A=$R/lifelong-memory-m1
S=$A/src
X=$A/abc-pin
ST=$R/sim-v1/station/bin/python
OUT=$R/lifelong-memory-m1-reproduction
export ORA_RUNTIME=$R ORA_REPO=$S PYTHONPATH=$S:$X PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 ABC_SIM_CACHE_DIR=$R/sim-v1/cache ABC_PREFETCH=0 ABC_MJB_CACHE=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export M1_ROOT=$OUT
git -C "$S" rev-parse HEAD
git -C "$X" rev-parse HEAD
mkdir -p "$OUT/calibration"
src="$R/lifelong-memory-m0/four-retry/3/put_plastic_bottles_in_bin/seed-001.mcap"
for suffix in "" "-r"; do
  "$ST" -B -m research.lifelong_memory.fixed_action_replay "$src" "$OUT/calibration/native$suffix"
  for mu in 0.15 0.05; do
    "$ST" -B -m research.lifelong_memory.fixed_action_replay "$src" "$OUT/calibration/$mu$suffix" --friction "$mu"
  done
done
"$ST" -B -m research.lifelong_memory.fixed_action_replay "$src" "$OUT/calibration/sham" --rebuild-only
python3 followup-01/run_card.py 3 "$ST" -Bu -m research.lifelong_memory.runner --root "$OUT/profiles" --profile-probe
python3 followup-01/run_card.py 1 "$ST" -Bu -m research.lifelong_memory.runner --root "$OUT/reset" --reset-probe
"$ST" -B -m unittest -v research.lifelong_memory.tests.{test_determinism,test_episode_reset,test_memory_persistence,test_no_privileged_leakage,test_physics_profile_isolation,test_fixed_action_replay,test_physical_event_logging}
```

正式矩阵可按上面的卡分配将 `--seeds` 分开执行。以下写成单卡顺序版，示意完整的数据依赖。对已有目录重启将校验清单并跳过已提交局。完整矩阵结束后再运行全套测试，其中 [test_rollout_reproduction](tests/test_rollout_reproduction.py#L15) 从每局 `hold` 重算全部物理步骤，不调用模型。

```bash
for seed in 100 101 102 103 104 105; do
  python3 followup-01/run_card.py 1 "$ST" -Bu -m research.lifelong_memory.runner --root "$OUT/fresh" --seeds "$seed"
done
"$ST" -B -m research.lifelong_memory.evaluation.evaluate_fresh_ora "$OUT/fresh"
"$ST" -B -m research.lifelong_memory.evaluation.audit_pairs "$OUT/fresh"
"$ST" -B -m research.lifelong_memory.evaluation.transport "$OUT"
"$ST" -B -m unittest discover -s "$S/research/lifelong_memory/tests" -v
```

## 两项补充离线检查

在 P1 已锁定且 128 块回合开始落盘后补充，未据此改条件、模型或终点。它们只读取已存日志，不追加模型闭环局数。

* **检验校准轨迹选择偏差。** 用 [validate](evaluation/replay_validation.py#L13) 取全部 6 条开发集 P0/128 的 `hold` 命令，不按成功筛选。逐步核对原生回放与闭环 `qpos`、`qvel`，再对相同命令施加 P1 并核对首次分叉。该分析估计沿 P0 命令执行的物理后果。与 P1 自主闭环之间的差异还包含观测反馈、采样分支和 IK 的改变。原始输出在 `validation/<seed>/{P0,P1}/`，汇总见 [validation.csv](evidence/m1/validation.csv)。
* **检查滑移的物理依据。** [tangent_speeds](evaluation/contact_motion.py#L16) 从积分前位置、速度重建接触，在同一接触点用 `mj_jac` 分别求两刚体材料点速度，将速度差投影至接触切平面。只保留双指负载、瓶体离开支撑且升高至少 30 mm 的时刻。每指取穿透或相切接触点的速率中位数，再取两指较小值。[measure](evaluation/contact_motion.py#L47) 报连续 30 ms 有效窗内的平均速率最大值，缺失窗口留空。单位 mm/s。它描述切向相对运动强度，无法判定净位移或夹爪意图。多点接触未逐点用力加权，软接触求解也容许微小相对速度，不能用非零速率直接定义失败。见 [接触运动表](evidence/m1/motion.csv)。

```bash
for seed in 100 101 102 103 104 105; do
  "$ST" -B -m research.lifelong_memory.evaluation.replay_validation "$OUT" "$seed"
done
"$ST" -B -m research.lifelong_memory.evaluation.replay_validation "$OUT"
for which in replay 100 101 102 103 104 105; do
  "$ST" -B -m research.lifelong_memory.evaluation.contact_motion "$OUT" "$which"
done
```
