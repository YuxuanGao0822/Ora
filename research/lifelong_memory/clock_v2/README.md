# clock_v2 整数时钟设计与 CPU、GPU 回归记录

2026-12-29 · Amax · 代码与仿真器版本 `b31c1160c992c2e33b24faa95c5a207847bd6122`

**CPU 回归 #1、#2 和 GPU 并发度回归 #3 均通过。** 证据覆盖锁步、单位速度、同一主机与软件环境，GPU 侧限同卡同后端的固定动作和短程闭环。详见[CPU 原始指标与构建清单](../evidence/phase_a/clock-v2-cpu-regression.json)及 [GPU 单路和三路记录](../evidence/phase_a/clock-v2-gpu-regression3.json)。CPU 原始文件中的 PENDING 保留当时状态，以后续 GPU 验收为准。

## 解决的问题

在原生锁步站中，播放器的浮点时间起点受主机运行时长影响。相同的 2 ms 增量加到不同数量级的浮点绝对时间上，实际增量分别可为 0.0020000000949949026 和 0.001999999862164259 秒。控制边界接近物理采样点时，两个增量可能使控制事件落在不同拍。固定起点可以重放某个格点，仍保留该舍入效应。

本目录实现独立的 `clock_v2`。原始 `sim-v1/layout`、历史轨迹与历史运行目录保持不变。`build.py` 检查原生站、C 播放器和 Python 包装层的 SHA-256，在私有副本中保存原站并安装子类，向副本的 yamctl 追加独立 ABI，再编译到版本专属目录。构建前后检查源摘要，已有构建拒绝覆盖。原生播放器保留给历史格点阳性对照。

## 时间、相位与采图

1. 每次 reset 停止物理推进，清空调度记录和采图记录，将 `physics_tick` 及作业编号归零。C 接口校验非负有符号 64 位 tick 和乘法边界。一次成功积分只推进一拍。MuJoCo 步长须为 1/500 秒。兼容的秒读数由 tick 除以 500 生成。
2. C 播放器以 1/1500 秒为单位。一拍为 3 单位，一个 30 Hz 控制区间为 50 单位。初始加速度约束斜坡的持续时间只向上量化一次，记结束拍为 R。常规第 j 个控制点边界为 `B = 3R + 50j`，首个可执行拍为 `(B + 2) // 3`。插值相位为 `(3t - B) / 50`。只在计算连续目标值时将相对时间转成浮点。跨块保留余相，未到下一控制点时不会按整拍重新起算。
3. 缺少前瞻目标时，锁步站在需要该目标的采样前暂停。第二块 IK 使用已提交计划的末两行，避免其速度先验取决于物理线程是否已消费第一块。启动帧取 tick 0，后续帧用物理锁内的快照携带 `capture_tick`。渲染完成时间不参与选帧。墙钟只用于计时、等待和节流。
4. 运行方应在最后一次采图后读取 `station.clock_metadata()`，保存 `clock_version`、`start_tick`、`end_tick`、`control_schedule_hash`、`simulator_revision`，并保存各帧 `capture_tick`。原生 job 的完成事件在本拍积分前评分，最终 `end_tick` 取积分后的值。调度摘要按小端序依次编码每拍相位和控制点事件，包括块 ID、行号、行数与精确边界。它不替代图像、动作和物理终态的独立比对。

## 回归结果

纯 C 播放器与站接口共 7 项测试。覆盖常规及单臂保持、超出双精度整数范围的起点、精确相位与速度、前瞻等待、恢复与无效输入、快速连续提交、历史格点对照和长序列。2,304 块的所有控制事件均符合整数公式。

真实 MuJoCo 4.0.1 站使用 Mesa llvmpipe 软件渲染。固定 `sweep_away_paper_scraps_from_table` Dev 2201 的前 8 块，每块 5 行、每行 20 维。动作带与历史拍表分别取自 Amax 的 `lifelong-wave4-mem/scratch/drift_audit_2201/B/trace.jsonl` 和 `M/fixed.json`，读取前核对整文件指纹。没有策略解码。

- **#1** 在站端模拟 0、2,000,000、2,200,000 和 10,000,000 秒四种主机运行时长。全部运行的 48 个控制事件、715 拍命令和实测、10 个观测点的三视角 RGB 与 JPEG、20 维 float32 本体、采图 tick 和 MuJoCo 终局积分状态逐字节一致。10 个观测点包括初始帧、8 个块起点、终帧。
- **#2** 共 5 次独立进程冷启动，含重复的 2,200,000 秒，以及 1 次同进程复位，6 次全部相同。起止 tick 为 0 和 715，调度 SHA-256 为 `1bc11c7a4e713d8ac9ea1c8bac31259c2c1c077ad9905dcdedb43b91f131ec96`，二进制轨迹 SHA-256 为 `ef3f0e3366b4ec583618529fa8790c63116741c0acf6d0576657e02c9ef861cf`。

### #3 同卡不同并发度

2026-12-29 18:26 CST 在 Amax GPU 5 完成。驱动代码 `de357b8` 使用上述 `b31c116` 隔离构建，核验站、Python 包装层和实际加载的 C 库路径与哈希。所有进程均使用 NVIDIA A100-SXM4-80GB 的 EGL 渲染。每种条件先在一个独立进程运行，再让三个独立进程同时通过启动屏障。每个并发进程均与同后端单路逐字节比较，另核对完整结构化记录，排除墙钟耗时。

| 检查 | 8 块固定带 | 32 块冻结策略 |
|---|---:|---:|
| 三路实际共同运行秒数 | 2.825 | 86.379 |
| 起止 tick | 0–715 | 0–2715 |
| 控制事件 | 48 | 192 |
| 观测点 | 10 | 33 |
| 与单路相同的并发轨迹 | 3/3 | 3/3 |
| 调度 SHA-256 前缀 | `1bc11c7a` | `0999223e` |

固定带使用与 #1、#2 完全相同的动作及终态采样方法。闭环使用 Dev 2201 的 `cf_dpo_v1_ep1` 空前缀首试、原生确定性解码和 32 块短预算。闭环记录 32 个策略输入和终帧，最后一块以无前瞻方式排空。每个对照均匹配逐拍命令和实测、三视角 RGB/JPEG、20 维本体、采图 tick、精确事件边界和 MuJoCo 终态。闭环另匹配 160 个 FSQ 槽位、解码动作及各轮 token 摘要。

这两项比较都在同一 GPU 上进行。未验证不同 GPU 间逐位一致、CPU 与 NVIDIA 渲染像素相等、记忆重试或完整 768 块策略复现。短预算的末尾排空也不同于长预算的中间状态。正式 Dev 控制器 `arena.py` 独立隔离输出，逐进程核验实际站和库，逐试保存时钟元数据。三项通过只解除该版本的 Dev 验证门禁。

### 拍表与训练对齐

以下只比较相同固定输入下的时序，不合并任何版本的成功率。本带 R = 47。

- `clock_v2` 的前八个块起点为 `0, 131, 214, 297, 381, 464, 547, 631`。
- `clock_v1_legacy` 在 2,000,000 秒起点的拍表与该 v2 拍表相同。真实站从第 2 块开始本体字节不同，第 3 块起图像字节也不同，终态不同。相同的采图拍不能保证拍间插值和物理状态相同。
- `clock_v1_high_epoch` 在 2,200,000 秒起点的拍表为 `0, 131, 214, 298, 381, 464, 548, 631`。第 4、7 块各晚 1 拍，即 2 ms。真实站第 2 块起本体及图像字节均有差异，终态不同。

独立的重复目标时序实验中，legacy 相对 v2 在 160、768、2,304 块均无采图拍偏差。high_epoch 分别有 53、255、767 个块起点晚一拍，其余相同。这些计数对应指定的启动斜坡和无缺块控制流，不能外推为历史训练集中实际错位的样本数。

保留原训练记录内的观测、动作和结果配对。不能仅修改时间标签或把所有动作整体平移一拍来生成 v2 轨迹。需要同状态监督时应在目标协议下重新回放并逐块比对。跨模型分析先在同版本、同任务、同解码方式内列出共同种子与缺失项，再做配对统计。版本之间仅单独报告时钟敏感性。

## 在 Amax 复核

从 GitHub 同步对应提交，设置 `ORA_RUNTIME` 和 `ORA_REPO` 指向运行根目录及对应的独立检出目录。在仓库外运行，避免当前目录遮蔽覆盖层。以下命令用于首次构建，已有目录则核对 manifest 后直接复用，复测 JSON 另取新文件名。

```bash
set -eu
cd "$ORA_RUNTIME"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ORA_RUNTIME/sim-v1/layout:$ORA_RUNTIME/sim-v1/abc-rigor:$ORA_REPO"
ST="$ORA_RUNTIME/sim-v1/station/bin/python"
V2="$ORA_RUNTIME/sim-v2-clock/$(git -C "$ORA_REPO" rev-parse HEAD)"
"$ST" -Bu -m research.lifelong_memory.clock_v2.build
export PYTHONPATH="$V2/layout:$ORA_RUNTIME/sim-v1/abc-rigor:$ORA_REPO"
export YAMCTL_BUILD="$V2/yamctl"
"$ST" -Bu -m unittest research.lifelong_memory.clock_v2.test_tick_player -v
"$ST" -Bu -m research.lifelong_memory.clock_v2.compare_schedule
"$ST" -Bu -m research.lifelong_memory.clock_v2.test_station --out "$V2/regression.json"
```
