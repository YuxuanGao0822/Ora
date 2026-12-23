# M1 · 四瓶任务的手指与瓶体接触干预

**只改手指与瓶体接触时的两个滑动摩擦系数。** 固定同一条成功轨迹的关节与夹爪命令后，原生回放 4 瓶入桶，系数设为 0.15 时有 3 瓶入桶，设为 0.05 时有 2 瓶入桶。这个单种子结果说明命令固定时物理结果可变，不能估计闭环策略成功率，也不能把每次失败归因于滑移。

## 1. 干预对象

沿用 [M0 四瓶审计](REPOSITORY_AUDIT.md#four)的 `abc_crank/put_plastic_bottles_in_bin`，固定 4 个 `bottle_0`，关闭尺度随机化。M0 的[物理核验](TASK_SELECTION.md#probe)发现，全局上限 1.5 在第 11 个物理步就改变了瓶与地面的摩擦。只改瓶体材质也可能被高优先级的指垫覆盖。因此本实验取代[原草案的全局上限](https://github.com/YuxuanGao0822/Ora/blob/480794575ee2d1a0f2cce8ee625e61803d40868b/research/lifelong_memory/IMPLEMENTATION_MAP.md#L45)，在碰撞配对之后修改接触参数。

每次 reset 重载模型后，[collision_groups](environments/physics_randomization.py#L14) 用 [ABC 的手指和子树查询](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/contacts.py#L6-L33)取得双臂手指及 `bottle_1` 至 `bottle_4` 子树内有碰撞掩码的 geom。[FingerBottle](environments/physics_randomization.py#L31) 对两种排列都匹配，只处理实际出现的指瓶对。对象由本局模型解析，日志中的 geom 编号不能跨局复用。

MuJoCo 4.0.1 的 [mj_contactParam](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_core_constraint.c#L149-L231) 对不同优先级取高者的参数，同优先级的摩擦逐项取大值。接触摩擦依次为两个滑动分量、一个扭转分量和两个滚动分量。P0 保留各接触原值。干预组将 `data.contact.friction[mask, :2]` 赋为指定常数，其余三项不变。几何、质量、惯量、碰撞掩码、接触维数、求解器设置与评分规则均沿用原场景。瓶与桌面、桶、其他瓶以及手指与其他物体的摩擦参数保持原值。动力学轨迹分叉后，这些接触的时刻和受力仍可变化。

## 2. 为什么要重建约束

本场景每条命令推进 2 ms，积分器为 `implicitfast`，使用棱锥摩擦锥，无显式接触对、全局参数覆盖或额外任务回调。[advance](environments/physics_randomization.py#L59) 保留 ABC 的[控制映射](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/env.py#L928-L955)，P0 直接调用 `mj_step`。干预组按以下顺序执行。

1. [mj_step1](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_forward.c#L2518-L2544) 在返回前已通过 [mj_fwdPosition](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_forward.c#L136-L165) 完成碰撞、约束生成、分岛和投影。[构造棱锥约束](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_core_constraint.c#L1479-L1497)时，摩擦系数已进入雅可比矩阵。仅改日志可见的摩擦字段会留下旧约束。
2. 有指瓶接触的步由 [_intervene](environments/physics_randomization.py#L84) 复制修改前的摩擦数组，写入目标值，再依次调用 `mj_makeConstraint`、`mj_island`、`mj_projectConstraint`、`mj_referenceConstraint`。引擎的 [arenaAllocEfc](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_core_constraint.c#L117-L131) 将分配指针移回接触数组末端，重建会复用其后的求解器空间。不要保留旧约束数组的视图。重建后逐项比对完整摩擦数组，验证只有目标两列按指定值变化。
3. [mj_step2](https://github.com/google-deepmind/mujoco/blob/4.0.1/src/engine/engine_forward.c#L2549-L2583) 求解并调用隐式积分。该顺序针对当前版本和场景。换积分器、求解器或启用额外物理回调时需重新核对。

## 3. 固定命令回放与对照

[read_commands](fixed_action_replay.py#L16) 按 MCAP 时间戳合并 `/action_intp` 的 12 个关节命令和 `/motor` 的 2 个插值夹爪命令，经 [canonical](../../ora/playground/stations/abc_da.py#L63) 转换夹爪方向。[replay](fixed_action_replay.py#L43) 从相同种子重置，逐步执行这 14 维命令。各条件共享命令，实测状态自由演化。回放在命令用尽时结束，不再调用模型。

- **原生复现。** P0 与源录像在 631 个有记录的时点上 `qpos` 最大绝对差为 0。源录像的状态采样稀于物理步，不能据此证明逐步一致。
- **拆步与重建对照。** [--rebuild-only](fixed_action_replay.py#L65) 保留各接触原始系数，同时走与干预组相同的拆步和重建路径。正式回放 `calibration/sham/` 与 `calibration/native/` 的 10,718 步命令、每步 `qpos`、`qvel` 和结果完全一致，`changed_contacts=0`。见 [FixedReplayTest](tests/test_fixed_action_replay.py#L18) 和 `logs/replaytests-736e041.log`。
- **常数 4.0 不适合做空对照。** `native/contacts.json` 中同时存在 4.0 和 3.0。第 7461 步首次出现的 geom 对 (153, 82) 的原值为 (3, 3, 0.03, 0.003, 0.003)，固定 4.0 后变成 (4, 4, 0.03, 0.003, 0.003)。两条 `trajectory.npz` 的 `qpos` 也在该步首次分叉。该对在原生路径累计出现 4 个接触点，在修改后的路径累计出现 6 个。

### 单条轨迹的系数筛查

记录来自 Amax 上的提交 `e7cb98b`，ABC `48701ce`，MuJoCo 4.0.1。以 `/data1/workspace/gaoyuxuan2/ora-runtime/` 为根目录，源文件为 `lifelong-memory-m0/four-retry/3/put_plastic_bottles_in_bin/seed-001.mcap`，输出位于 `lifelong-memory-m1/replay/<目录>/`。各行均回放 10,718 步。下表取自各目录的 `result.json`、`contacts.json` 与 `physical.json`，重建对照另计。

| 目录 | 指瓶接触点累计数 | 其中参数改变数 | 瓶 2 接触秒数 | 瓶 2 最大相对平移 (mm) | 稳定抬升瓶数 | 滑移瓶数 | 末态入桶瓶数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 23,637 | 0 | 2.348 | 2.60 | 4 | 0 | 4 |
| 4.0 | 23,384 | 6 | 2.348 | 2.60 | 4 | 0 | 4 |
| 1.5 | 14,730 | 14,730 | 2.322 | 0.94 | 4 | 0 | 4 |
| 0.5 | 20,142 | 20,142 | 2.310 | 1.52 | 4 | 0 | 4 |
| 0.15 | 24,670 | 24,670 | 1.238 | 23.92 | 4 | 0 | 3 |
| 0.05 | 17,553 | 17,553 | 0.464 | 25.38 | 3 | 1 | 2 |

接触点逐物理步累加，同一步同一对 geom 可贡献多个点。0.15 下瓶 2 曾稳定抬升，接触时间缩短，最终未入桶，未达到连续滑移判据。0.05 下触发滑移的瓶 3 最终入桶，失败的是瓶 2 和瓶 4。原生路径的瓶 1 在第 4551 步失去双指载荷，第 4612 步达到下落阈值，最后也入桶。因此要同时报告连续量、事件和末态，避免由终态反推失效机制。

### 锁定 P1、P2 与重复验证

在看到闭环结果前，追加 `7b3b3ce` 固定带筛查。`replay/{0.08,0.10,0.12,0.20,0.25}/result.json` 的入桶数依次为 3、3、3、4、4。取已试过且有部分放置失败的最高系数 **0.15** 作 P1，0.05 作 P2。两者都远低于原值，只是仿真压力条件。单条轨迹不保证响应单调，也不能据此标定现实材质。

**正式证据根目录为 Amax 的 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-memory-m1/`。** 以下用 `9023ad1` 更新后统一的事件定义重新运行。`calibration/{native,0.15,0.05}/` 及其各自 `-r` 副本，从头重建两次，命令、逐步位置速度、逐瓶事件摘要和结果完全相同。三个条件执行相同的 10,718×14 指令，P1、P2 各自相对 P0 的首次 `qpos` 和 `qvel` 差异均出现在首次目标接触的第 875 步。[四项集成检查](tests/test_physics_profile_isolation.py)见 `logs/replaytests-736e041.log` 和 `logs/profiles-9023ad1.log`。seed 102 的 `profiles/{0-P0,1-P1,2-P2,3-P0}/` 依次重建，初始位置、速度、驱动、三视角原图及 JPEG、本体与记录的模型字段均一致。

`calibration/native/contacts.json` 的 `fingers` 共 52 个可碰撞 geom，其中 32 个优先级 2，摩擦向量 (4, 0.1, 0.01)，20 个优先级 0，向量 (2, 0.1, 0.01)。`bottles` 共 64 个，优先级 1，向量 (3, 0.03, 0.003)。[save](environments/physics_randomization.py#L101) 保存全部几何、质量、惯量和原生 `scene.mjb`。`pairs` 逐对记首次步、次数、由几何计算的原值与实际接触值。P0/P1/P2 分别实触 26/67/70 种指瓶对，非目标点累计 289,304/290,317/303,595 个。`table_plane`、`bin_container` 以及所有其他非目标对均保留原参数。仅加载 `scene.mjb` 不会应用干预，必须同时安装 [FingerBottle](environments/physics_randomization.py#L31)。

按 `calibration/*/{physical.json,physical.npz,result.json}` 追踪右手抓运的 `bottle_2`，步号从 1 开始。三条轨迹均达到稳定抬升。

| 条件 | 双指夹持步区间 | 失载时最后夹持高度 m | 后续可观测事件 | 终态 |
|---|---|---:|---|---|
| P0 | 906–2047 | 0.985 | 2048 失载，2068 达开指阈值，2086 下落 30 mm | 入桶 |
| P1 | 898–1505 | 1.132 | 1506 失载，1532 下落 30 mm，未达开指阈值 | 桌面高度，未入桶 |
| P2 | 897–1118 | 0.848 | 1119 失载，1151 下落 30 mm，未达开指阈值 | 桌面高度，未入桶 |

这个片段给出可重复的提前失载证据。P1、P2 的该瓶漂移虽大，却未持续满足 `slip`，不能把所有提前失载重新命名为滑移。另见 [逐瓶表](evidence/m1/replay.csv)。

## 4. 物理事件与解释边界

[Diagnostics.sample](environments/diagnostics.py#L134) 在求解后读取接触与 `mj_contactForce`。第 0 行为重置位姿，接触置零。第 k 行记录第 k 个区间的载荷及积分后的位姿。[位姿重建](environments/diagnostics.py#L161)在独立 `MjData` 上用该行 `qpos` 做正运动学，避免将上一步的 site 数组与本步瓶体位姿混用。瓶根位姿为世界坐标 xyz 和 wxyz 四元数，相对位姿用夹爪 `grasp_site` 坐标系中的瓶体质心和瓶根朝向。

| 量或事件 | [操作定义与阈值](environments/diagnostics.py#L18-L104) |
|---|---|
| 接触与力 | 指瓶接触距离 ≤ 0 或接触力非零。逐瓶时长取各臂各指接触时间的并集。另存每指时长、法向力和各点力模之和，后者不含力矩，不能当作净合力。 |
| 夹持 | 同一臂两指各有至少 0.05 N 法向力，填补两段载荷间 ≤ 10 ms 的空隙，持续 ≥ 40 ms。左右臂独立判定。 |
| 相对漂移与滑移 | 每次夹持满 40 ms 重新取参考位姿。只在双指实际加载的样本中计算最大相对平移与转角。平移 ≥ 15 mm 或转角 ≥ 20° 持续 ≥ 30 ms 记一次滑移。无合格夹持时汇总值为 0，比较漂移应限于有 `grasp` 事件的样本。 |
| 稳定抬升 | 夹持期间，质心比重置时高 ≥ 30 mm，且与非手指物体没有距离 ≤ 0 的接触，持续 ≥ 100 ms。 |
| 张开与释放 | 夹持结束后 60 ms 内的实测开度较此前夹持末段 60 ms 内最小值增加 ≥ 4 mm，记为释放。另记首次满足阈值的张开时刻。 |
| 下落与掉落 | 夹持结束后 250 ms 内、任一手再次形成合格夹持前，质心较夹持最后一步下降 ≥ 30 mm，记为下落。若完整的 60 ms 张开窗口内未发生释放，才把该下落记为掉落。张开和下落分别计时，可同时发生。仍在夹持或观察窗口不足以判定时标记 `censored`。 |
| 终态 | 直接采用 [ABC 逐瓶入桶掩码与原生成功判定](https://github.com/Tonghe-Zhang/abc-rigor/blob/48701ce5a242f5ce9e86b107aa5a2bff4448f870/abc_sim/task_eval/bottles.py#L548-L633)。回放终止原因为 `end_of_tape`。 |

上表描述当前实现。早期筛查提交 `e7cb98b` 没有独立的张开、下落和截尾标记，且短暂双指载荷即可中断下落观察。对比这些事件时应使用同一版本重算。

这些阈值是诊断约定。翻滚可触发转角阈值，快速脱手可在滑移满足持续时间前结束夹持，夹爪开度也不能揭示释放意图。按 [M0 的数据边界](REPOSITORY_AUDIT.md#L63)，`physical.npz`、`physical.json`、接触参数、场景文件和回放结果仅供离线评测。策略与检索接口均不接收这些字段、条件名或含条件的路径。
