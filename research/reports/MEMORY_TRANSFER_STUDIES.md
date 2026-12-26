# VLA 的两种经验迁移｜跨试次引导与跨任务重放

[返回总报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [Retrieve-then-Steer](#rts) · [PHASER](#phaser)

**先问历史信息在哪个时刻生效。** Retrieve-then-Steer 允许同一任务后续测试回合读取此前的成功经验。PHASER 在顺序训练时回放旧任务示范，最终部署的是更新后的参数。两种闭环成功率分别包含在线经验积累与离线训练的贡献，不能据此排序。下列数值均为作者报告，代码仅做静态审阅。

<a id="rts"></a>

## Retrieve-then-Steer

### 1　来源与公开程度

[Retrieve-then-Steer: Online Success Memory for Test-Time Adaptation of Generative VLAs](https://arxiv.org/abs/2605.10094v2)，arXiv 2605.10094，2026-05-11 首版，05-12 v2。Jianchao Zhao、Huoren Yang、Yusong Hu、Yuyang Gao、Qiguan Ou、Cong Wan、SongLin Dong、Zhiheng Ma、Yihong Gong，西安交通大学、One Robotics、深圳理工大学。[论文所链视频页](https://anonymous.4open.science/r/nips2026-1D23/)未核到内容。[作者仓库 README](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/README.md) 标注 NeurIPS 2026，按作者自述记录。审阅 [c65a25f8fdb65345742d657356f60894eaf425da](https://github.com/ZJC25127/Retrieve-then-Steer/tree/c65a25f8fdb65345742d657356f60894eaf425da) 的 π₀.₅ LIBERO 路径，不能确认覆盖全部平台或直接复现论文。

### 2　问题与假设

在反复执行近似任务时，冻结策略能否从自己此前的成功中获益？作者假设相近视觉状态常对应可复用的局部动作模式，但最终动作仍需根据当前观测修正。系统依赖足够早出现的成功与可识别的进度。失败回合会被过滤，未构建失败原因或恢复动作库。[§3–4](https://arxiv.org/html/2605.10094v2#S4)

### 3　架构

```text
相机 → 冻结 VLA 视觉网 → 池化键 → 余弦近邻读取成功库 → DTW 筛选与聚合
                         │                                 ↓
视觉、指令、本体 → 当前条件 → π₀ / π₀.₅ 流匹配动作头 ← 置信度控制的带噪先验
                         │
                 键与预测动作块暂存 → 执行 → 新观测
                         ↓                     ↓
                  回合结束后提交 ← VLAC 进度筛选 ← 训练示范、指令
                         ↓
                  成功库 FIFO → 后续回合
```

CogACT 分支使用扩散前向加噪后继续反向去噪。两类接口都依赖连续动作采样器。[图 2、式 6–10](https://arxiv.org/html/2605.10094v2#S4) · [附录 B](https://arxiv.org/html/2605.10094v2#A2)

### 4　表示

论文把各视角 patch 按二维位置池化、拼接、归一化。代码将每个有效视角汇为 2×2 网格。设视角数 V、通道 d、预测长度 H、动作维 A，默认键与动作库逻辑形状为 `[N,4Vd]`、`[N,H,A]`，float32，另有块索引。存储成本约为 `4N(4Vd+HA)` 字节，未计元数据。库保留粗空间布局和块内顺序，无显式跨回合时空编码。通过写入资格间接表示成功，未保留逐步结果、原图或状态差分。条目无梯度。[visual_key](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/memory_policy.py#L20-L55) · [SuccessfulMemory](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/memory_policy.py#L254-L295)

### 5　生命周期与实现差异

**论文。** 每任务用训练集一条成功视频作为 VLAC 参照。预训练 critic 按相邻检查时刻给出有符号变化 c，进度从 0 开始，`v ← v + (100−v)c/100`。回合结束后，峰值过阈才提交至 argmax v 的前缀。式 2 用百分制，表 8 阈值写成 0.95，复现时须统一量纲。[§4.1](https://arxiv.org/html/2605.10094v2#S4) · [附录 A](https://arxiv.org/html/2605.10094v2#A1)

**公开实现。** 以下细节直接影响哪些测试数据能进入库。

| 路径 | 静态核验 |
|---|---|
| [运行入口与权重配置](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/run_libero.py#L132-L202) · [示范来源](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/vlac/references/libero10_reference24/reference_map.json#L1-L14) | π₀.₅ 按任务启动服务，记忆读取 base 视角，显式指定 label 模式。任务 0 参照清单有 train 分片、记录索引及哈希。 |
| [采集端](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/vlac/scripts/openpi_vlac_collect_client.py#L130-L174) · [任务配置](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/vlac/configs/pi05_reference24/task_00.json#L1-L16) | 每次执行预测的前 5 步，至多 520 步。每 8 步及终点检查。环境成功信号参与停止，事件分别发送环境及 critic 标签。 |
| [进度与提交门](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/vlac/scripts/vlac_progress.py#L4-L43) · [服务端](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/vlac/scripts/openpi_vlac_server.py#L28-L45) | 每 64 步刷新参考基准。label 依 critic **首次达 95** 的时间，只提交此前完整的五步重规划窗口。observe 使用环境成功标签。首次过阈与全程峰值可以不同。 |
| [适配器](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/memory_policy.py#L345-L452) | 暂存采样得到的动作块，finish 决定入库。完整执行一个重规划窗口不保证整段预测 H 步都已执行，因此库内值不能全当作经过验证的控制序列。 |

### 6　训练

额外记忆模块无优化器、学习率、RL 奖励或可训练效用函数。部署冻结策略，VLAC 仅推断。实机基础策略每任务使用 100 条示范，以 batch 64、学习率 2.5×10⁻⁵ 微调 8k–10k 步。所核协议未明确给出全部层冻结范围、微调损失细节、优化器、验证切分和训练算力。参照视频属于额外任务信息。[附录 D.3](https://arxiv.org/html/2605.10094v2#A4)

### 7　推理

每任务从空库开始，当前回合暂存与已提交库分开。每次重规划按余弦筛选前 K，计算两两多变量 DTW，以到其他候选的距离中位数 rᵢ 剔除离群轨迹。余下权重为 `softmax(sᵢ/τ)`，平移按加权均值，旋转按 SO(3) 几何处理。代码对旋转以外的通道线性聚合。[聚合](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/memory_policy.py#L121-L138) · [一致性](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/memory_policy.py#L196-L244) · [附录 C](https://arxiv.org/html/2605.10094v2#A3)

```text
c = α clip((mean(s)−s_ref)/s_scale) − β std(r)
t₀ = t_min + (1−t_min) sigmoid(−γc)
x(t₀) = (1−t₀) a_elite + t₀ ε
x(t−Δt) = x(t) − Δt vθ(x(t),t,当前条件)
```

置信度高时从更接近先验的位置出发。无有效候选时回退原采样器，无需跨回合保留 KV 或递归状态。[配置](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/resources/memory_configs/pi05_memory_dtw.json#L1-L30) 取容量 1200、K=10、阈值 0.9992、τ=0.0002、t_min=0.42、8 步，**τ 与[表 8](https://arxiv.org/html/2605.10094v2#A7) 的 0.05 不同**。[表 7](https://arxiv.org/html/2605.10094v2#A6) 的相对动作生成时间在排除和计入检索时为 0.95×、1.10×，不能覆盖整回合验证成本。

**源码中的 KV 生命周期。** [sample_actions](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/scripts/memory_policy.py#L62-L96) 每次从当前前缀重算 KV，复用范围是此次生成的速度场迭代。8 步指积分基准步长 1/8，提前起步会减少实际迭代数。[安装与入口](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/vlac/README.md#L37-L62) 要求另备 VLAC-8b 与策略权重，按任务隔离策略进程，跨任务共享打分服务。

### 8　结果与反例

- [表 1–3](https://arxiv.org/html/2605.10094v2#S5) 给出 LIBERO-10 每任务 50 次，平均成功率按三种子均值±标准差计。π₀ 从 81.6±0.8% 到 84.4±0.4%，TACO 为 83.8±0.2%。π₀.₅ 从 92.4±0.2% 到 94.4±0.3%，Book in Caddy 却从 100% 降至 92%。SIMPLER 上 CogACT 从 75.8±0.3% 到 79.5±0.2%。实机同组初态各 50 次，四支试管全部放好的比例从 18% 到 24%，即多 3 次，平均完成数从 1.54 到 1.94。
- [表 4–5](https://arxiv.org/html/2605.10094v2#S5) 中直接执行聚合先验为 87.8%，输出插值 93.0%，中途初始化 94.4%。Top-1、Top-K 分别为 93.6%、94.0%。不验证写入为 87.6%，预测成功后整条写入为 91.8%，预测成功前缀为 94.4%。[表 6](https://arxiv.org/html/2605.10094v2#A5) 单任务连续 300 回合，无库、FIFO 3k、无限库累计成功率为 61.0%、68.5%、71.2%。未见足以判定各小幅差异显著的配对检验。

**仓库自带结果与论文须分列。** [results_summary.json](https://github.com/ZJC25127/Retrieve-then-Steer/blob/c65a25f8fdb65345742d657356f60894eaf425da/experiments/results_summary.json#L1-L73) 明示只有 seed 7，每任务清空库后按初态 0–49 顺序运行。基线 463/500，DTW 和 VLAC 各 476/500，后两者分任务结果不同。基线采用 10 步、两个带记忆版本采用 8 步，单凭这些记录无法把全部差值归因于记忆，也无法验证三种子均值。

### 9　独立评价

最有区分力的证据是同一先验换注入位置后结果逆转。DTW 相对软聚合仅增加 0.4 个百分点。初始成功稀少、相似画面对应不同接触状态、环境变化都可能削弱收益。[作者局限](https://arxiv.org/html/2605.10094v2#A9) 与此相符。已核路径无直接证据表明未来回合流入当前预测，但读过往测试轨迹、按环境完成停止、有任务示范与 critic，均须计入比较条件。未知是否严格隔离重复初态和每个种子，不能当作逐回合重置的零样本成绩。跨到统一自回归模型时，验证前缀、近邻一致性与拒用规则仍有独立价值。离散 token 缺少连续噪声时间，如何保留约束与当前条件修正的平衡仍是实质迁移问题。

<a id="phaser"></a>

## PHASER

### 1　来源与公开程度

[PHASER: Phase-Aware and Semantic Experience Replay for Vision-Language-Action Models](https://arxiv.org/abs/2606.03598v2)，arXiv 2606.03598，2026-06-02 首版，06-03 v2。Ziyang Chen、Shaoguang Wang、Weiyu Guo、Qianyi Cai、He Zhang、Pengteng Li、Yiren Zhao、Yandong Guo，香港科技大学（广州）、AI Robotics 深圳。[补充视频链接](https://anonymous.4open.science/r/rollout_video-F1D8) 未核到内容。未核到独立项目主页、正式出版记录或可归属的训练仓库，以下仅依据原文。

### 2　问题与假设

给定依次到达的任务示范，均匀抽帧容易漏掉短促抓取等必经阶段。若完成任务要求每个阶段都成功，则整体成功率不超过最弱必要阶段的成功率。存在替代路径或允许重试时，此推论需要重新定义阶段事件。作者关注训练中的灾难性遗忘。[§2.1–2.2](https://arxiv.org/html/2606.03598v2#S2)

### 3　架构

```text
历史示范 → 人工或 Auto-PC 分段 → 各阶段抽帧写库 → 分层样本池
                    ↓                                ↓
当前示范 → 语言、视觉、动作原型 → 干扰评分与抽样概率 → 重放批
    └────────────────────── 当前批与重放批合并 ───────┘
                                  ↓
       OpenVLA-OFT 或 Qwen2.5-VL 加动作头 → 模仿训练 → 更新 LoRA
                                  ↓
             部署仅由最终策略根据观测和指令产生动作
```

按[§2.5](https://arxiv.org/html/2606.03598v2#S2) 描述，OpenVLA-OFT-7B 使用 Llama 2、FiLM 与并行连续动作头。QwenGR00T-3B 和 QwenOFT-3B 共享 Qwen2.5-VL-3B，分别搭配 DiT-B 回归和去噪扩散头。头部归类沿用本文，未经训练代码核对。

### 4　表示

各阶段最多 K 条示范帧及动作监督，另有原型 `Pᵢ=(eᴸ,eⱽ,eᴬ)`，分别为 CPU 上 MiniLM-L6-v2 的 384 维指令向量、平均视觉特征与归一化运动特征。m 个历史阶段的原型可逻辑表示为 `[m,384+dᵥ+dₐ]`，后两维未核定。保留阶段和抽样帧证据，未见独立时空位置编码、显式状态转移或每步结果字段。原型与池按规则更新。[附录 A](https://arxiv.org/html/2606.03598v2#A1)

### 5　生命周期

主结果用人工边界。Auto-PC 根据动作变化、夹爪和低速信号提出切分，再由 VLM 看抽样视频核验。步幅 3 降采样，在每阶段内做蓄水池采样。切换到新训练阶段 k 时，按旧阶段 i 计算下式，任务切换时缓存分布，训练内循环按其抽取旧示范。[式 1–2](https://arxiv.org/html/2606.03598v2#S2)

```text
S = 0.5 cos(Lᵢ,Lₖ) + 0.5 cos(Vᵢ,Vₖ)
D = (1−cos(Aᵢ,Aₖ))/2
Uᵢₖ = S [D−0.5(1−D)]          pᵢ ∝ exp(Uᵢₖ/0.25)
```

上下文接近且动作冲突的历史阶段通常获更高权重。U 是干扰启发式，未直接测量梯度冲突，也未从后续操作回报学习。

### 6　训练

LIBERO-Goal、Long 分别按 10 个任务顺序训练。当前和历史示范共同提供模仿监督。每任务 10k 步，双 A800 80GB DDP，全局每步 4 当前加 4 重放，rank 32 LoRA，学习率 5×10⁻⁴，5k 步后余弦衰减，整条任务流约 24 小时。每任务预算 OV 为 110/180，两个 Qwen 均 1000，阶段池与 ER 总量容差 ±10%。未核全精确损失、优化器、头部冻结清单和独立验证切分，未见额外 RL 奖励。[附录 A–B](https://arxiv.org/html/2606.03598v2#A1)

### 7　推理

最终 checkpoint 每任务独立评测，无需在测试间维护样本池、KV、递归状态或继续更新参数。每回合成功标签用来计分。没有部署期额外检索步骤，未给实测动作延迟。[表 5](https://arxiv.org/html/2606.03598v2#A2) 的额外开销发生在训练任务切换，OV 相对 ER 增约 5 分钟和 12 GB 峰值显存，QwenGR00T 约 2.5 分钟和 0.62 GB。

### 8　闭环结果

[表 1](https://arxiv.org/html/2606.03598v2#S2) 按终态策略 10×50 次仿真算 ASR，NBT 是前九任务各自刚学完与最终的成功率之差的均值，越小越好。下表为 LIBERO-Long 的 ASR / NBT，单位为 % / 百分点。

| 模型 | 均匀 ER | 其余基线中 ASR 最高者 | PHASER |
|---|---|---|---|
| OpenVLA-OFT | 54.6 / −5.6 | MIR 82.2 / 10.0 | 85.8 / 10.0 |
| QwenGR00T | 31.4 / 35.6 | iCaRL 37.0 / 23.3 | 48.6 / 11.1 |
| QwenOFT | 33.0 / 33.3 | MIR 41.0 / 19.6 | 51.6 / 12.4 |

[表 2–4](https://arxiv.org/html/2606.03598v2#S3) 在 OV-Long 只加路由降至 23.4%，QwenGR00T-Long 只加路由达到 50.0%，超过完整方法。三模型按表中顺序换成自动分段后为 89.6%、48.0%、49.0%。任务顺序对照覆盖两种 Qwen。未见主表逐项训练种子置信区间，500 次环境执行不能代替重复训练。

### 9　独立评价

最有解释力的是库容量分配与抽样概率的相互作用。OV 最终 ASR 较高，NBT 却与 MIR 持平且弱于 ER。低初始掌握度也会带来较低的遗忘分数。新任务的完整专家动作可用于训练期打分，若在部署时使用未执行的真值动作就会引入未来信息。原文未显示这种泄漏。仍缺少逐轨迹划分、跨任务重复示范和路由实现的独立核验。阶段覆盖与冲突采样可跨输出架构迁移，但统一推理与动作序列的监督跨度、阶段边界和运动距离如何对应，现有结果尚未回答。

---

**审阅范围**　截至 2026-12-26，按题名、编号、作者和 GitHub 线索核对两篇 v2 的正文、表格与相关附录。仅第一篇核到上述提交及行链接，未执行第三方代码，未验证权重下载、实机协议或表格复现。图为按证据重绘的信息流。
