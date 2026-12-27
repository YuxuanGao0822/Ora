# Wave 4.1.1 · Arena A 六臂确定性 Dev 结果

2026-12-28 05:32 CST · `sweep_away_paper_scraps_from_table` · 审计版本 `76476e6`

**同场景失败记忆未显示出超越 Memless 或随机失败记忆的稳定收益。** Memless 首试成功 12/20。Latent、Rand-Latent 和 Raw-Matched 在允许一次同场景重试后也达到 12/20，Raw-Full 为 8/20。最高观测值是 Rand-Latent 配随机失败重试的 14/20，比 Memless 多 2 局，配对差 +10 个百分点，95% CI [−15, 35]，双侧精确 p = 0.6875。

## 闭环主表

Dev 使用 2200–2220 中预定的 20 个种子，清单不含 2213。六臂各 20/20，120 个模型与种子组合，共 294 次尝试，排除 0，记忆跳过 0。已逐项核对六份 summary、首帧图像哈希与初始状态、复位及重试完整性。四个记忆臂的 51 份首败包均保留第 1–160 块。Final Test 2400–2419 保持冻结。

基座冻结。五个 W411 臂使用同一批 25 对 Train 胜败轨迹，训练 4 轮。Rand-Latent 在训练时使用错配失败。首试均无记忆，只计终局成功。Empty、FailMem、RandFail 分别从首败复位后独立重试一次，条件恢复列仅以该臂首败为分母。J11、J1rand 分别合并首胜与对应重试恢复，每个种子最多计一次。Base 首试为 J00，其余为 J10。

| 模型 | 首试 | Empty 恢复 | FailMem 恢复 | RandFail 恢复 | J11 | J1rand |
|---|---:|---:|---:|---:|---:|---:|
| Base | 7/20 (35%) | 0/13 | — | — | — | — |
| Memless | 12/20 (60%) | 0/8 | — | — | — | — |
| Latent | 8/20 (40%) | 0/12 | 4/12 | 4/12 | 12/20 (60%) | 12/20 (60%) |
| Rand-Latent | 8/20 (40%) | 0/12 | 4/12 | 6/12 | 12/20 (60%) | 14/20 (70%) |
| Raw-Matched | 7/20 (35%) | 0/13 | 5/13 | 4/13 | 12/20 (60%) | 11/20 (55%) |
| Raw-Full | 6/20 (30%) | 0/14 | 2/14 | 3/14 | 8/20 (40%) | 9/20 (45%) |

## 配对差

每个环境种子为一个配对单元，胜／负／平从左侧策略看。差值和区间单位均为百分点。95% 区间按种子重采样 20,000 次，随机种子 20261225。p 为不一致配对的双侧精确符号翻转检验，未校正多重比较。小样本时 bootstrap 区间与精确检验可能不一致。Empty 在 72 次首败中无恢复，所有臂的 Empty 总成功与首试逐种子相同。

| 左侧 − 右侧 | 胜／负／平 | 差值 [95% CI] | p |
|---|---:|---:|---:|
| Memless − Base | 6/1/13 | +25 [0, 50] | 0.125 |
| Latent J11 − Memless | 3/3/14 | 0 [−25, 25] | 1 |
| Rand-Latent J11 − Memless | 3/3/14 | 0 [−25, 25] | 1 |
| Raw-Matched J11 − Memless | 3/3/14 | 0 [−25, 25] | 1 |
| Raw-Full J11 − Memless | 2/6/12 | −20 [−45, 5] | 0.2890625 |
| Raw-Matched J11 − Raw-Full J11 | 8/4/8 | +20 [−15, 50] | 0.3876953125 |
| Latent J11 − J1rand | 2/2/16 | 0 [−20, 20] | 1 |
| Rand-Latent J11 − J1rand | 0/2/18 | −10 [−25, 0] | 0.5 |
| Raw-Matched J11 − J1rand | 2/1/17 | +5 [−10, 20] | 1 |
| Raw-Full J11 − J1rand | 1/2/17 | −5 [−20, 10] | 1 |
| Rand-Latent J1rand − Base | 7/0/13 | +35 [15, 55] | 0.015625 |
| Rand-Latent J1rand − Memless | 4/2/14 | +10 [−15, 35] | 0.6875 |

相对各自 Empty，Latent、Rand-Latent、Raw-Matched、Raw-Full 的 J11 分别增加 20、20、25、10 个百分点，p 分别为 0.125、0.125、0.0625、0.5。Rand-Latent 的 J1rand 比自身 Empty 高 30 个百分点（6/0/14，p = 0.03125）。这个对照同时引入记忆前缀和错配内容，无法单独证明同场景信息有用。各臂首败集合不同，跨模型只比较全 20 局。

## 两类限制

### Latent Representational Collapse toward a Task-level Soft Prompt

固定 25 条 Train 失败，按槽位展平 32×4096 编码，统计 300 对余弦。跨轨迹余弦与中心化残差能量占比使用 BF16 写入精度，后者为去均值平方和除以总平方和。相对均值余弦按 Mean-Prefix 的逐槽范数匹配口径计算。

| 检查点 | 跨轨迹余弦 | 相对均值余弦 | 残差能量 |
|---|---:|---:|---:|
| Latent epoch 3 | 0.994341 | 0.997281 | 0.5433% |
| Latent final，v1 起点 | 0.994544 | 0.997379 | 0.5238% |
| CF-DPO v1 epoch 1 | 0.994151 | 0.997190 | 0.5615% |

v1 首轮跨轨迹余弦下降约 0.000393，残差能量增加 0.0377 个百分点。编码略有分散，仍由共有成分主导。v1 是后续诊断，未计入六臂结果。

Latent 的 FailMem 与 RandFail 各恢复 4/12，仅 2211、2217 同时恢复。两者在 6/12 个首败上改变了彼此的首块动作。事后挑选的 2210、2211、2215、2216 上，固定均值前缀仅恢复 2211，同场景与随机失败分别恢复 2 和 3 局。高余弦与任务级软提示解释相容，但残差仍可能影响闭环决策，不能把四局结果外推到全部首败。

### Raw-Prefix Interference under Full-Backbone Prefill

GPU 4 首组为 `w411_raw_fail`，视频预算 512。每条 Val 胜轨迹与来源使用同一次 Raw 预填，在后续观测到达前分别干预缓存，再回放相同观测与目标。下表为逐轨等权的 `act_nll`，单位 nats/token，越低越好。10 条胜轨迹来自 6 个场景，同场景失败只在 1058、1059 可配对。

| 预填后保留的状态 | RandFail（10 条） | 同场景失败（2 条） |
|---|---:|---:|
| Empty | 0.949156 | 0.973325 |
| 仅 M-RoPE 偏移 | 0.948942 | 0.972458 |
| 偏移 + KV，清零 GDN | 1.009437 | 1.034878 |
| 偏移 + GDN，清空 KV | 1.027021 | 1.052292 |
| 完整 32 层 | 1.082121 | 1.106943 |

| 分解项 | RandFail 增量 | 占总增量 | 同场景增量 |
|---|---:|---:|---:|
| 仅移位 − Empty | −0.000214 | −0.2% | −0.000866 |
| 24 层 GDN 相对仅移位 | +0.078079 | 58.7% | +0.079833 |
| 8 层 Full-Attn KV 相对仅移位 | +0.060495 | 45.5% | +0.062420 |
| GDN × KV 交互 | −0.005395 | −4.1% | −0.007768 |
| 完整 − Empty | +0.132965 | 100% | +0.133618 |

纯 M-RoPE 偏移接近零。GDN 和 KV 各承担约一半的离线干扰，GDN 较大。两项主效应合计超过 100%，由负交互及位置项抵消。两种缓存均由完整骨干共同计算，这项干预只分解跨预填边界保留的状态，不能把闭环失败唯一归因于 GDN。

训练日志的 `u_fail_vs_empty` 取两条同场景配对的 Empty 减完整前缀，实测 −0.133618，`u_fail_vs_rand_fail` 为 +0.005437。两者及三项绝对 NLL 均通过 epoch 4 四位小数校验。10 条 RandFail 的 +0.132965 使用不同子集和方向。Base 512、Raw-Matched 72、Base 72 的五路结果待补。

## 可核查记录

- [完整审计](evidence/phase_a/audit.json) · [来源提交与进度](evidence/phase_a/progress.csv) · [排除清单](evidence/phase_a/excluded.csv) · [逐次尝试](evidence/phase_a/attempts.csv) · [成功率](evidence/phase_a/rates.csv)
- [配对统计](evidence/phase_a/contrasts.csv) · [补充比较](evidence/phase_a/additional_contrasts.json) · [开场与运动变化](evidence/phase_a/behavior.csv) · [训练记录](evidence/phase_a/epochs.csv)
- [编码器复核](evidence/phase_a/v1_epoch1_encoder_audit.json) · [均值前缀四局](evidence/phase_a/mean_prefix_dev_subset.csv) · [五路原始结果](evidence/phase_a/raw-ablation-w411_raw_fail-vb512.json)

快照由 Amax CPU 在 Phase A.2 评测前用 [audit_phase_a.py](wave4_mem/audit_phase_a.py) 导出。训练记录中另列的 47 胜 pilot 不参与六臂比较。早期版本 `c5ddc56` 仅涉及 Base 和 Latent 三个首胜，未给记忆重试引入旧窗口。Rand-Latent 超时后仅重跑未完成的 2218、2220，统计中每个种子仅计一次。
