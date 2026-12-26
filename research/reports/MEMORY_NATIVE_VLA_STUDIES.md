# 专题附卷｜原生视频历史、混合缓存与导航记忆

[返回主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · 文献与代码截止 2026-12-26

同样写着「记住视觉历史」，有的策略从一段视频中直接选动作，有的先把视频压成固定数量的向量，还有的把常用的转向序列编进动作词表。判断它们能否迁移，先沿两个方向追踪数据。**跨决策保留了什么？下一个真实动作能访问其中哪些信息？** N1–N4 分析操作与导航，N5 对照四篇层级策略，N6 追踪统一自回归推理与动作的接口。

| 索引 | 决策间保存的证据 | 动作前最后一道信息瓶颈 | 对状态生命周期最关键的限制 |
|---|---|---|---|
| [N1 · LongContextVLA](#n1) | 俯视图视觉特征及混合前缀缓存 | 推理槽隐状态、子任务、分组离散动作 | 各次决策的临时后缀要回滚 |
| [N2 · SimpleMemVLA](#n2) | 采样窗口、视频 patch 特征、可选预填前缀 | 子任务 span 的上下文隐状态与词嵌入 | 窗口相对时间戳会变化，旧缓存未必可用 |
| [N3 · MemVLN / Liu](#n3) | 分辨率随年龄变化的图像 | 10 个中层动作之一 | 宏动作压缩控制序列，历史视觉另行压缩 |
| [N4 · MemVLN / Wang](#n4) | 视觉特征、步号、相对位姿 | 300 个 memory tokens，另有局部观测 | 同一 episode 内合并，未来需用的证据可能已丢失 |
| [N5 · 对照文献](#n5) | 关键帧、分层事件或已完成子目标 | 独立高层规划器和低层执行器 | 存入、取回、被真正使用是三件不同的事 |
| [N6 · G0.5](#g05) | 可选的多相机与本体状态短窗 | 末帧图像表示、可选推理、离散码或连续头 | 训练时的时序融合与部署时的实际读窗要分开核实 |

**读表约定。** 下文的实验数值由原作者报告。文内「源码」指在指定 SHA 上看到的静态路径，「评议」是本调研的判断。没有安装依赖、运行评测、计时、重新训练或实测缓存等价性。本卷所读研究均未建立「机器人将上一回合失败写入长期库，并在以后回合中改进」这一证据链。真机展示、跨数据集泛化、离线后训练与跨回合在线学习分别记录。

<a id="n1"></a>

## N1 · LongContextVLA 的可回滚视觉前缀

**1　文献与代码。** Ji Woong Kim、Ke Wang、Ajay Sridhar、Aneesh Muppidi、Marcel Torne、Chelsea Finn，Stanford University。[LongContextVLA: Scaling Robot Memory to Hundreds of Images via Reasoning](https://arxiv.org/abs/2612.03534v1)<!--ref:kim2026lc--><!--anchor:section:Abstract-->，2026-12-02，arXiv 预印本 v1。[项目页](https://jwbkim.github.io/longcontextvla/) 链接到 [jwbkim/longcontextvla-code](https://github.com/jwbkim/longcontextvla-code)。截至所核快照 `8968cae7252e77603754806e25a01cf0861a91d8`（2026-11-30），仅有一行[发布占位 README](https://github.com/jwbkim/longcontextvla-code/blob/8968cae7252e77603754806e25a01cf0861a91d8/README.md#L1)。没有可查的训练、损失、推理、检查点或评测实现。下述缓存算法、动作组和损失均据论文本身。

**2　问题。** 同一个当前画面可能对应不同的正确杯子或抽屉。策略需要保留物体被遮挡之前的绑定关系，跟踪后续交换，或累计多次交互的次数和先后。作者假设，对事件进行显式监督可帮助策略使用稠密图像历史。这里有两个可分离的难题，即证据是否仍然可见、模型能否用好证据。[正文 §3.1–3.2，图 2](https://arxiv.org/html/2612.03534v1#S3)<!--ref:kim2026lc--><!--anchor:section:3.2-->

**3　架构。** 图中上下两行共用 Qwen3.5-4B 主干，保存点位于两行交界处。

```text
本回合俯视序列 → 视觉编码与时间标记 → 追加至历史 → 保存 conv、GDN 状态及 KV 长度
                                                  ↓
临时腕图、指令、本体状态、K 个推理槽 → 同一主干 → 子任务 → OAT 离散动作组
                                      └→ 推理词预测    ↓ 解码为 H × 10
下一帧 ← 真实执行并恢复到保存点 ←──────────────────────┘
```

**4　表示。** 输入可记作 $x_t=(V_{\le t}^{top},I_t^{left},I_t^{right},\ell,q_t)$。俯视图按 2 Hz 采样，$288\times512$，每帧折算 72 个视觉 token，每张当前腕图 120 个。仅视觉部分的长度约 $72F+240$，不含文字和分隔符。论文记录视频中时间戳与位置索引的处理，但未给出可核验的逐轴位置编号代码。俯视历史承载视觉上的动作后果，历史腕图、历次 $q_t$、已生成的动作、终局奖惩和显式状态差分均不进入这个长期前缀。增量历史的存储形式为视觉特征及模型状态，不能由此推断可从缓存还原原始像素。[图 3、§3.3、附录 D 表 4](https://arxiv.org/html/2612.03534v1#A4)<!--ref:kim2026lc--><!--anchor:section:D-->

| 真机策略 | 俯视帧上限 / 推理槽 $K$ | 连续块形状 | OAT 组大小和码本 | 全参训练 |
|---|---:|---|---|---|
| 杯子 | 120 / 128 | $30\times10$，1 秒 | 1、1、2、4、8、16，每块 32 token，FSQ 8×8×8×8 | 4,000 更新，学习率 $5\times10^{-6}$，warmup 500，2×H200 |
| 抽屉 | 272 / 224 | $45\times10$，1.5 秒 | 1、1、2、4、8，每块 16 token，FSQ 8×8×6×5 | 20,000 更新，学习率 $10^{-5}$，warmup 20，4×H100 |

10 维动作为末端平移增量 3 维、旋转增量 6 维、绝对夹爪位置 1 维。动作 tokenizer 单独拟合，训练策略时冻结。末端增量是命令的坐标表示，不能充当执行后观测的状态转移标签。

**5　生命周期。** 回合从任务提示和首批俯视观测开始。新俯视帧完成时序 patch 后进入持久前缀，保存点为 $C_t=(S_t^{conv},S_t^{GDN},n_t^{KV})$。临时后缀读取该前缀，预测动作。发送动作后，恢复两个定长状态副本，将各全注意力层的 KV 截到 $n_t^{KV}$，再追加新的观测。旧 KV 本身无需整体复制。只截 KV 会让 GDN 残留本轮临时输入，只恢复 GDN 又会留下额外可寻址 KV。两项都是对混合主干保持相同前缀语义的必要条件。跨回合清理的具体实现不可核。[§3.3 与图 3](https://arxiv.org/html/2612.03534v1#S3.SS3)<!--ref:kim2026lc--><!--anchor:section:3.3-->

**6　训练。** 设 $C(y\mid x)$ 为逐 token 负对数似然之和，$r,u,A$ 分别为事件叙述、子任务、离散动作块，$P_K$ 为预留位置。用下式重写论文式 (2)–(6)，拼接由逗号表示。

$$
\begin{aligned}
L_s &= C(u,A\mid x),\\
L_n &= C(r,u,A\mid x),\\
L_p &= -\sum_{k=1}^{K}\log p_\theta(r_k\mid x,P_K)+C(u,A\mid x,P_K),\\
\mathbb E L_{\rm full} &= (L_s+L_n+L_p)/3 .
\end{aligned}
$$

完整模型每次等概率采一种监督，子任务版只用 $L_s$，叙述增强版等概率用 $L_s,L_n$。训练期的叙述来自独立 LLM 标注，RoboMME 则串联带时间戳的已有子任务标签。$L_p$ 的第 $k$ 项没有条件 $r_{<k}$。动作看到的是槽位置的上下文表示。论文统一用自回归交叉熵描述动作训练，推理又明确写了分组预测。组内训练 mask 是否严格匹配部署因子分解，无法从占位仓库确认。三种变体均离线微调主干全部层，batch 64，梯度范数裁剪 1.0。未核实优化器、独立验证集选模准则或总 GPU 小时。损失直接监督解释和行为，没有为某次写入分配未来回合回报。[§3.2、§5 Simulation Results、附录 D](https://arxiv.org/html/2612.03534v1#S3.SS2)<!--ref:kim2026lc--><!--anchor:section:3.2-->

**7　推理。** 完整版在一次前向中同时预测 $K$ 个推理词，**预测出的词不回填**。子任务依次生成，动作组间依赖前组，组内并行。杯子和抽屉的动作部分分别需要 6、5 次顺序预测。另两个变体在推理时都不输出推理段。因此它支持共享主干的语言与离散动作生成，也清楚地区别于严格逐词的「推理词 → 动作词」自回归轨迹。缓存更新不涉及测试期梯度。[§3.2–3.3](https://arxiv.org/html/2612.03534v1#S3.SS3)<!--ref:kim2026lc--><!--anchor:section:3.3-->

**8　结果与分母。** 作者报告杯子训练 92 条五次交换序列，离线分别用 150 条五次和 100 条六次交换留出序列，真机分别取 30 条。抽屉训练 90 个示范，离线 58 个示范扩展为 528 个查询，真机 15 种配置各做两个独立单查询试次。真机平均成功率涵盖三组各 30 次，不能把 528 个相关查询当作 528 次独立闭环操作。[§4 Evaluation、附录 B–C](https://arxiv.org/html/2612.03534v1#S4)<!--ref:kim2026lc--><!--anchor:section:4-->

| 证据 | 论文原值 | 支持的最强解释 |
|---|---|---|
| [图 5、§5 Q1](https://arxiv.org/html/2612.03534v1#S5) | 完整版 74.4%，叙述增强 53.3%，仅子任务 51.1%，外部最强 SimpleMemVLA 44.4%，MemER 33.3%，π0.7 24.4% | 同底座完整训练与解码组合比仅子任务高 23.3 个百分点。仅增加训练叙述的增量为 2.2 点 |
| [图 6、§5 Q2](https://arxiv.org/html/2612.03534v1#S5) | 单 H100，258k 视觉 token 381 ms，百万 token 824 ms，后者全重算 370.6 s | 已有历史上的一次决策用时。按每帧 72 token、2 Hz 折算约 1.9 小时，按项目页 1 Hz 约 3.9 小时 |
| [§5 Simulation Results](https://arxiv.org/html/2612.03534v1#S5) | RoboMME 16 任务，离散动作 25.5%，增加 stop-gradient 的连续专家变体 43.2% | 同一类历史读取方案可被动作表示限制。连续专家分数不能归给离散解码器 |
| [§3.2、§5 Q3](https://arxiv.org/html/2612.03534v1#S5) | 视觉示范排序，仅子任务版由 3 个物体的 100% 到 5 个物体的 90%，MemER 分别为 100%、80% | 支持示范上下文条件化；这组结果没有使用并行推理 |

**9　评议。** 这里最有辨识度的技术是对混合主干两个状态通道实施一致回滚，以及把推理监督与推理词回填分开。作者在 §6 承认并行词序可能混乱，任务时长远短于最大上下文。主比较还改变了推理计算量、损失混合和动作接口，表 5 的外部方法更新数也各异。训练与真机观察单位不完全一致，所读结果未提供足以复核跨种子显著性的统计量。因此不能将 23.3 点全解释成可读推理文本的因果效应，或把百万 token 的时延换算为数小时可靠操作。[局限与训练预算](https://arxiv.org/html/2612.03534v1#S6)<!--ref:kim2026lc--><!--anchor:section:6-->

<a id="n2"></a>

## N2 · SimpleMemVLA 的原生窗口与独立动作专家

**1　文献与代码。** Cheng Yin、Wang Xu、Junpeng Yang、Sikyuen Tam、Hanyu Liu、Yuan Yao、Xiangrui Zeng、Junbo Cui、Yequan Wang、Zhouping Yin、Yankai Lin，作者单位包括华中科技大学、中关村学院、清华大学、ModelBest、北京大学、中国人民大学、北京智源人工智能研究院。[SimpleMemVLA: A Simple but Effective Native-Video Memory for Vision-Language-Action Models](https://arxiv.org/abs/2609.05533v2)<!--ref:yin2026simple--><!--anchor:section:Abstract-->，2026-09-02 [v1](https://arxiv.org/html/2609.05533v1)，09-25 [v2](https://arxiv.org/html/2609.05533v2)。v2 有专门真机小节及附录 B，v1 的滑窗附录 E 在 v2 为 F。本文采用 v2。作者的 [ICLR 2027 接收标识](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/README.md#L1-L7) 可见，[OpenReview](https://openreview.net/forum?id=xGJ6uaLtDn) 返回验证页，故仅记录作者声明，未独立核验会议决定或定稿。另见 [OpenBMB 项目介绍](https://openbmb.cn/en/papers/simplememvla-native-visual-context-robot-memory)、[训练数据卡](https://huggingface.co/datasets/yinchenghust/robomme_lerobot)。

**源码快照。** [OpenBMB/SimpleMemVLA](https://github.com/OpenBMB/SimpleMemVLA) `4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e`，2026-12-22。有主方法训练和仿真评测路径及[安装、数据、权重链接](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/README.md#L406-L487)。RMBench 与 RoboMME 仿真栈的依赖要求不同。未下载权重与场景，未核实附录 SWA、三套对照方法及真机控制的完整重现入口。

**2　问题。** 写入时不知道将来关心哪个颜色、位置或第几次操作。策略延迟到读出时才在整段采样历史中寻找证据。它仍然预先选择相机、采样步长、空间分辨率与窗口长度。这里的 native 表示沿用预训练主干的视频入口，绝不等同于无损保存所有观测。[§3.1–3.2](https://arxiv.org/html/2609.05533v2#S3)<!--ref:yin2026simple--><!--anchor:section:3.2-->

**3　架构。**

```text
历史主相机 → 两帧 temporal patch + 明文时间戳 ┐
腕部当前图、指令、机体说明 ───────────────────→ Qwen3.5-4B → AR 子任务 g
                                                               ↓ 取 g 所在区间
本体状态 q → 归一化与投影 ────────────────→ [隐状态 + 词嵌入，状态，带噪动作块]
                                                    ↓ DiT 速度场 + Euler 积分
新观测 ← 执行块前若干步 ← 反归一化 ←────────────── H × d_a 连续动作
```

主干只用自然语言给出一个子任务。动作专家不直接读取数千个历史 token。它使用该句在视觉历史条件下形成的向量，因此**文字相同不保证动作相同**。[式 (3)–(4)、图 8](https://arxiv.org/html/2609.05533v2#S3.SS3)<!--ref:yin2026simple--><!--anchor:section:3.3-->

**4　表示。** 设相机频率 $f_c$，视频采样率 $f_v$，采样步长为 $\operatorname{round}(f_c/f_v)$，窗口上限约 $K=T_w f_v$ 帧。实际步长取整会使物理时间跨度与名义窗口略有出入。程序向上补齐偶数帧，最少两帧，主相机与腕图分别使用 video 与 image 模态。历史帧保留可重读像素和可缓存的视觉特征，训练与推理均取当前本体状态，不输入历次动作向量、显式结果判定或状态差分表。[§3.2 与附录 A 表 8](https://arxiv.org/html/2609.05533v2#A1)<!--ref:yin2026simple--><!--anchor:section:A-->

| 仿真套件 | 历史秒数 × fps / 步长 | 动作 $H\times d_a$ | 论文训练墙钟，128×H100 |
|---|---|---|---:|
| RMBench | 60 × 2 / 8 | 30 × 14 | 23 h |
| RoboMME | 60 × 2 / 10 | 30 × 8 | 20 h |
| MIKASA-Robo | 3 × 20 / 1 | 16 × 8 | 16 h |
| RoboMemArena | 126 × 1 / 20 | 16 × 7 | 28 h |
| LIBERO | 30 × 2 / 10 | 16 × 7 | 14 h |

**5　生命周期。** 基础版本按窗口起点重标时间，移动窗口后，同一图像在新窗口里的文字标签可能改变。ViT patch 可以复用，但旧 KV 未必等于新窗口前缀。作者在动作执行期间预填下一窗口中已经可以确定的部分。新观测到达时，后缀才包含最后一个 temporal patch、腕图和任务信息。执行后只更新观测，不对模型参数求梯度。[§3.4、附录 F](https://arxiv.org/html/2609.05533v2#A6)<!--ref:yin2026simple--><!--anchor:section:F-->

附录 F 的 SWA 是另一套训练与部署语义。使用 episode 绝对时间，32 层中仅 8 个 softmax 层施加 $L=5{,}888$ token 的滑窗，24 个线性层自本回合第一帧持续递推。每单元约 88–90 个 token，包括 80 个视觉 token。训练按 episode 与时间相位打包，共享主干流，每样本分叉 8 个监督锚点。推理按单元驱逐超窗 KV，决策分支使用完成后丢弃。超窗事件即使已无直接可寻址的 KV，也可能通过递归状态影响当前输出；同样不能保证这种影响足以恢复某个具体事件。SWA 流式等价性的参照物是**使用相同掩码与时间戳的 SWA 全量计算**，不能换成基础版本。

**6　训练方法与源码。** 每个仿真套件单独训练跨任务模型。监督来自云端 VLM 离线标注的逐帧子任务和演示动作。以 $g^*$ 为教师强制响应，$C$ 为它的条件表示，归一化动作 $\bar A$、高斯噪声 $\epsilon$ 与时间 $\tau$ 构成

$$
A^\tau=(1-\tau)\bar A+\tau\epsilon,\qquad
L=\lambda_s\,\mathrm{CE}(g^*)+\lambda_a\,\mathrm{MSE}_{mask}\big(v_\phi(A^\tau,\tau,C),\epsilon-\bar A\big).
$$

这里没有对记忆写入单独的强化学习奖励。作者在附录 A 写 AdamW、cosine、梯度裁剪，主干/专家学习率分别 $10^{-5}$ 和 $5\times10^{-5}$。**仓库启动脚本的主干默认值为 $5\times10^{-6}$，仅为文中一半**。脚本允许覆盖，所读材料不能还原各次运行的实际参数。论文的算力表也不等于单机默认设置。仿真以留出种子或固定测试 episode 计分；所读材料没有完整的各套件验证集选模记录。[附录 A](https://arxiv.org/html/2609.05533v2#A1)<!--ref:yin2026simple--><!--anchor:section:A-->

| 可追溯路径 | 代码实际操作 |
|---|---|
| [scripts/train.sh 14–68](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/scripts/train.sh#L14-L68) 和 [95–123](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/scripts/train.sh#L95-L123)，[configs/sft_params.py](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/configs/sft_params.py#L15-L30) | 前两套件默认 60k 更新、其余 30k，warmup 1,000，默认一机八卡，主干可训练，两个损失均为 1，$\tau\sim\mathrm{Beta}(1.5,1)$。DiT 为 16 层、16 头、宽 2,048 |
| [train.py 的 train](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/train.py#L66-L138) → [TrainRunner](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/training/sft_runner.py#L30-L42) → [SimpleMemVLATrainer](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/training/sft_trainer.py#L87-L137) | 实例化处理器、数据集和 `SimpleMemVLAForActionPrediction.from_backbone`。主干与专家分别按是否衰减分组优化，[逐步重设学习率](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/training/sft_trainer.py#L162-L197) |
| [RoboMME 规格](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/benchmarks/robomme.py#L22-L43) → [SimpleMemVLADataset](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/data/dataset.py#L106-L149) | 训练读取 LeRobot v3，前视图有历史，腕图只取当前。使用 `subtask_online_index`，跳过 `is_video_demo` 的监督锚点。这个过滤不等于删除历史中的条件示范 |
| [messages.py](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/data/messages.py#L14-L27) 和 [dataset.py](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/data/dataset.py#L290-L342) | 按同一偶数规则构造 clip，读取当前状态与动作块。用 episode 尾部的 padding 标志扩为 $[H,d_a]$ 有效掩码，防止填充动作变成训练标签 |
| [collator.py](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/data/collator.py#L6-L53)，[modeling_simplememvla.py](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/model/modeling_simplememvla.py#L166-L252) | 最后一个关闭思考标记之后跳过空白，响应区外标签为 −100。主干通过 `get_rope_index` 生成三轴位置。移位交叉熵只投影有效位置。条件向量与词嵌入分别为 $[B,m_{\max},d]$，位置为 $[3,B,m_{\max}]$ |
| [forward](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/model/modeling_simplememvla.py#L277-L326)，[masked_flow_matching_loss](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/model/modeling_simplememvla.py#L39-L53) | 从 `labels.ne(-100)` 收集条件，构造带噪动作与速度目标。每通道先按有效时间步数平均，再按活跃通道和 batch 聚合 |
| [DiTActionHead](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/model/dit_action_head.py#L333-L442) 和 [sample](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/simplememvla/model/dit_action_head.py#L443-L484) | 融合具体为 $\mathrm{normalize}(W_h h)+W_e e+b_{type}$，再拼状态与动作，三轴位置接在有效条件最大编号之后。Euler 更新为 $A\gets A-\Delta t\,v_\phi$ |

**7　推理与计时审计。** [RMBenchPolicy](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/policy.py#L32-L109) 加载配置、单个或分片 safetensors 和统计量。[reset、observe 和采样位置](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/policy.py#L190-L248) 分别管帧缓存、占位帧、prompt 与视觉特征。默认评测使用 [BatchedEvalPolicy](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/batched_policy.py#L61-L157)，跨决策重用视觉特征，本轮建立语言缓存以逐词生成子任务。另一个分支须开启 [PIPELINED](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/scripts/eval_rmbench.sh#L11-L60)，默认值为 0。[build_policy](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/eval_success.py#L138-L190) 按开关创建不同类。

- [PipelinedKVRunner._build_prefix](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/pipelined_policy.py#L70-L109) 把视觉特征填进嵌入，再调用语言模型建立新的 `past_key_values`。是否命中要比较 patch 键、前缀长度、token ID 和位置 ID。没有命中就重建。此处使用主干给出的缓存对象，所读外层没有逐层回滚 GDN 的实现。
- [step 120–199](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/pipelined_policy.py#L120-L199) 在记录起点前处理缺失视频特征。记录 `critical` 后继续构建下一步前缀并同步，再返回结果。[generate_batch](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/pipelined_policy.py#L309-L327) 逐环境调用这个方法，[评测循环](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/eval_success.py#L348-L364) 收到返回值后才调用 `pool.step`。因此代码能分别计出关键路径和可移到后台的工作量，这条仿真路径本身不足以实证硬件上完全重叠。
- [分支恢复与采样](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/pipelined_policy.py#L253-L300) 从生成区收集隐状态、调用动作头，默认 10 次 Euler 更新。重置时也清理每个环境自己的 runner。[仿真错误处理](https://github.com/OpenBMB/SimpleMemVLA/blob/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e/rmbench_sim/eval_success.py#L306-L375) 把 reset 或 step 错误排除出成功率分母。外部复核时应区分计划种子数与有效评测数，无法据此推断论文发生过多少错误。

**8　实验与反事实。**

| 来源 | 作者报告 | 如何解释 |
|---|---|---|
| [表 1、附录 F 表 13](https://arxiv.org/html/2609.05533v2#A6) | RMBench 每任务 100 个留出种子，9 项可比任务平均 94.0%，MemoryWAM 83.0%，SWA 91.0%。Battery 从 90% 降至 71% | 10 项中 Place-Mat 不计均分，外部多数为单任务专家。SWA 同时改变训练与时间戳，不能把 3 点损失全归因于驱逐 |
| [表 2、§4.4、附录 A](https://arxiv.org/html/2609.05533v2#S4.SS4) | RoboMME 16 项，每项 50 回合。原生 88.3%，8 帧检索 31.5%，64 token 压缩 22.6%，16 token 递归状态 20.6%。表内 FrameSamp+Modul 为 44.5% | 同栈重建有助隔离接口；检索版还丢失时间戳与次序，递归版仅展开四次决策反传。有效信息和计算预算并未匹配 |
| [§4.5、§4.7](https://arxiv.org/html/2609.05533v2#S4.SS5) | 替换红块被覆盖的位置会改变选择；删去一次已完成的 PickXtimes 会多做一次；同目标替换与不含关键证据的遮挡作为对照 | 当前观测固定时，某些历史片段能改变决策。换隐状态比换词嵌入更能改变所选目标；所示案例不等同于所有任务的平均效应 |
| [图 7](https://arxiv.org/html/2609.05533v2#S4.SS6) | H100、bf16、batch 1，60 秒约 5.6k token，1.02 s → 0.68 s，单帧约 0.65 s。人工 45 分钟输入约 245k token，32.1 s → 1.18 s | 这是决策路径测量。长输入的吞吐和历史有效性另需证据 |
| [表 7、附录 B](https://arxiv.org/html/2609.05533v2#A2) | 真机双臂 Piper，Cover Blocks 180 示范、35/60 成功；Put Back Block 308 示范、28/40 成功 | 25 Hz，预测 30 步、执行前 16 步，执行段为 0.64 秒。不能把另一配置的 0.68 秒当成这台真机的控制周期；该表没有匹配的无记忆真机对照 |

**9　评议。** 隐状态替换与同位置无关片段对照，比排行榜更直接支持「动作受过去视觉内容影响」。作者在 §4.3 报告抓取失败，即使策略仍能找准目标，低层控制也会失败。§5 将结论限于已测主干、基准和比较接口。主表未给出跨独立训练种子的显著性结论。示范全片产生的子任务标签存在利用后见信息的可能，但没有证据证明运行时读到了未来帧。N1 的 §5 用私人通信讨论 N2 的额外数据，本调研仅能核实 N2 的公开训练入口、数据卡及回放示范锚点过滤，无法核定训练语料的全部来源，故不据此判定泄漏，也不授予严格同数据预算下的跨论文排名。

### N1 与 N2 的直接比较

**N1 · Preprint · Code Not Yet Released。** 截止日只见 arXiv v1。未核实正式发表、作者真机语料或策略权重发布。官方仓库只有占位 README，不能独立复现。

**N2 · Preprint · Code Partially Available。** 截止日按可核实的 arXiv 状态分类，作者的会议信息另列于上文。[v1 §3](https://arxiv.org/html/2609.05533v1#S3) 与 [v2 §3](https://arxiv.org/html/2609.05533v2#S3) 均采用带时间戳的原生视频、子任务隐状态与词嵌入、流匹配专家及前缀预填，未见核心接口替换。已核到 [RMBench](https://huggingface.co/yinchenghust/simplememvla_rmbench/tree/main) 和 [RoboMME](https://huggingface.co/yinchenghust/simplememvla_robomme/tree/main) 各有 12.7 GB 的模型文件，及 [1.58 GB](https://huggingface.co/datasets/yinchenghust/rmbench_lerobot/tree/main) 和 [9.71 GB](https://huggingface.co/datasets/yinchenghust/robomme_lerobot/tree/main) 的对应 LeRobot 数据目录。主方法仿真训练与闭环评测可追踪。完整实验的发布范围仍有上文所列缺口，未下载或独立复现。

| 决策点 | LongContextVLA | SimpleMemVLA |
|---|---|---|
| 暂缓选择历史证据的办法 | 俯视图及其混合前缀逐次追加，保留每帧的空间 token | 利用原生视频处理器将连续帧分成带时间戳的时间 patch，窗口长度受任务规格约束 |
| 如何训练策略使用历史 | 叙述和并行推理监督，检查有无推理的真机成功率 | 子任务和动作联合损失，另用换历史、换隐状态区分模型在用什么 |
| 历史表示通向动作的路径 | 共用主干的临时推理槽与子任务 → 组间自回归的离散 OAT 码。仿真另有连续头 | 主干生成子任务 → 保留词嵌入和上下文隐状态 → 独立连续专家 |
| 何时重用旧计算 | 一次决策结束要恢复视觉前缀，清除临时后缀的循环影响 | 普通模式预填下轮共享前缀。时间或位置改变时失效，另外训练的 SWA 改变注意力范围 |
| 能回答的架构问题 | 同一主干可以处理稠密记忆与动作码。未隔离所有压缩内容和预算差异 | 同一套件的若干外部记忆对照更弱，但各自保留的时间信息和训练展开不同 |

专用编码器能限制动作端读取长度，也能纳入几何、事件和回报等先验。代价是写入时决定将来可见的信息。N1、N2 让动作条件在决策时重新访问较稠密的视觉证据，但计算和存储预算仍随可见前缀变化。两者的 RoboMME 数字来自不同动作表示、训练配方和数据路径，不能用两篇总分相减来估计压缩代价。

**N1 的延迟与存储量分开看。** [图 6、§5 Q2](https://arxiv.org/html/2612.03534v1#S5)<!--ref:kim2026lc--><!--anchor:section:5--> 仅给出计时，未见逐点峰值显存或实测 FLOPs。按 [Qwen3.5-4B 原始配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) 的 32 层、每 4 层一次全注意力、4 个 KV 头、头宽 256，假设 batch 1、每元素 2 字节、不复制 GQA 头，纯全注意力 K/V 每词元 $2\times8\times4\times256\times2=32768$ 字节。下表第三列为该条件下的估算，未计模型权重、历史视觉特征、24 层线性注意力的循环与卷积状态、分配器和临时张量。

| 已保留历史 | H100 单次决策，作者测量 | 仅按视觉位置推算 K/V |
|---|---:|---:|
| 当前图、无历史 / 14 张俯视图 | 227 / 258 ms | 省略短前缀估算 |
| 129k / 258k | 312 / 381 ms | 3.94 / 7.87 GiB |
| 516k / 约 100 万 | 538 / 824 ms | 15.75 / 30.52 GiB |

全重算在 16k 已需 1.47 s，在百万位置需 370.6 s。缓存路径在百万位置的子任务与动作解码仍占 430 ms，决策预填 238 ms，历史更新 103 ms。对全注意力层，长度为 $n$ 的历史若有 $m$ 个新查询，其注意力配对规模仍为 $O(mn+m^2)$，缓存节省了对旧位置重复前向的成本。基础配置原始位置上限为 262,144。更长的计时来自论文测试，未核实其位置扩展、数值质量及长时闭环行为。

<a id="n3"></a>

## N3 · MemVLN（Liu 等）的分辨率金字塔与单词动作

**1　文献与代码。** Yuqi Liu、Shengju Qian、Tianyuan Qu、Mingxian Lin、Zixuan Wang、Xin Wang、Bei Yu、Jiaya Jia，香港中文大学、LIGHTSPEED、香港大学、香港科技大学。[MemVLN: Episodic and Procedural Memory for Vision-and-Language Navigation](https://arxiv.org/abs/2607.23504v1)<!--ref:liu2026memvln--><!--anchor:section:Abstract-->，2026-07-26，arXiv v1。未确认会议版本、官方项目页、作者仓库或 checkpoint。GitHub 的同名检索会命中下文 N4 以及不同的 [MemoryVLN](https://github.com/ZGCA-HMI-Lab/MemVLN) 和 [MuJoCo 演示](https://github.com/yushouer/MEMVLN)。均不能作为本篇的源码证据。

**2　问题。** 路线级地标和精确局部避障所需的分辨率不同。作者还发现文本描述一个简单的转向会引入多次顺序解码，于是同时改变视觉输入预算和输出动作词表。[§3.1–3.3](https://arxiv.org/html/2607.23504v1#S3)<!--ref:liu2026memvln--><!--anchor:section:3.2-->

**3　架构。**

```text
第一视角 RGB 序列 → 基于帧龄选择与像素重采样 → Qwen3-VL 视觉编码器
任务指令 ────────────────────────────────→ 语言主干 → 单个中层动作 token
下一张 RGB ← Habitat 执行 ← 停止、前进或转向及其幅度 ───────────────┘
```

**4　表示。** 令第 $i$ 帧的年龄为 $a_i$，式 (1) 的本质是按两个时间边界为它选择 $r(a_i)\in\{512,256,128\}$，再将图像缩放成 $r(a_i)\times r(a_i)\times3$。旧图的空间细节被主动丢弃，像素侧缩放保留规则网格，使后续 M-RoPE 和 DeepStack 可以沿用原有视觉拓扑。帧龄是选帧规则，论文没有给出足以复原的逐帧时间 ID 或显式位姿库。假设 patch 密度与合并规则不变，$4+8/4+32/16=8$，即 4 近、8 中、32 远帧的像素预算等价于 8 张近帧。该换算不含分隔符和 patch 对齐开销。[式 (1)、表 4](https://arxiv.org/html/2607.23504v1#S3.SS2)<!--ref:liu2026memvln--><!--anchor:section:3.2-->

**5　生命周期。** 单次路径从空历史增长。策略每步先按时距选出子集并降采样，经主干注意力与指令整合后输出动作，由仿真器返回新图像。所谓 procedural memory 指预编的 10 种动作及其模型内映射。论文未描述在线写入技能、记录动作成功率、失败验证、显式状态转移库或跨路径索引；完整像素缓冲是否常驻、旧帧是否重复编码也无法由论文确定。

**6　训练。** 根据 [§3.4、§4.1 和附录 B](https://arxiv.org/html/2607.23504v1#S3.SS4)<!--ref:liu2026memvln--><!--anchor:section:3.4-->，以 $-T^{-1}\sum_t\log p_\theta(a_t^*\mid F_t,\mathcal I)$ 监督中层动作。一般消融使用标准 R2R、RxR 训练划分；完整版另有 EnvDrop 增广、416k 个 ScaleVLN 样本对、557k 人类导航轨迹与 278k DAgger 数据。主干为 Qwen3-VL-4B 或 8B。1 epoch，batch 128，峰值学习率 $10^{-5}$、3% warmup、余弦调度，完整训练约 27 小时，8×H200。所读章节未确认优化器、主干冻结范围或 LoRA 配置。论文给出单动作 SFT，无辅助理由标签或未来写入效用损失。DAgger 数据用于训练，不能据此认定部署时在线微调。

**7　推理。** 借用原词表中的单个词元表示停止、前进 25/50/75 cm、左转或右转 15°/30°/45°。单次前向即可选出中层命令，不生成逐词解释。输出可看作自回归模型的一步分类。表 1 展示 1/5/10 token 对应 70/199/360 ms，未核实跨决策 KV 复用或 episode 清除代码。14 FPS 来自特定导航解码评测，不能直接换成低层运动控制频率。[§3.3、附录 E 表 8](https://arxiv.org/html/2607.23504v1#A5)<!--ref:liu2026memvln--><!--anchor:section:E-->

**8　实验。** 直接拆开摘要所称的 5.8/9.7 点增益，可见它同时包含动作、历史和训练数据三种变化。以下均为 4B 在 Habitat 的 VLN-CE Val-Unseen，单位为成功率百分比。[表 2–6](https://arxiv.org/html/2607.23504v1#S4.SS3)<!--ref:liu2026memvln--><!--anchor:section:4.3-->

| 改变的因素 | R2R | RxR | 读法 |
|---|---:|---:|---|
| 8 帧均匀采样，文本动作 | 50.8 | 56.8 | 表 3，2 FPS |
| 同样 8 帧，单词动作 | 52.6 | 58.9 | 表 3，14 FPS，分别 +1.8、+2.1 点 |
| 单词动作，加 4/8/32 金字塔 | 53.8 | 60.4 | 表 4，分别再 +1.2、+1.5 点 |
| 上述结构，加全部数据 | 56.6 | 66.5 | 表 6，分别再 +2.8、+6.1 点 |
| 文中另列的 StreamVLN-7B | 56.9 | 52.9 | 表 2，R2R 上略高于完整 4B，训练条件不同 |

**9　评议。** 匹配 token 预算的表 4 最适合评价视觉记忆。表 5 把高分辨率分给早期帧时，R2R/RxR 降至 43.8/46.8，说明这种分配对该任务重要。仅凭注意力权重不能判断旧帧是否可以删去。相同 held-out split 用于比较多组金字塔与数据配置，缺乏独立最终测试与跨种子显著性证据，不能把小差值泛化到其他任务。附录 A 指出 GPU 和边缘部署限制，附录 C 给出仅 R2R 训练的 RxR SR 38.4%，对比 NaVILA-8B 为 34.3%。后者测得的是训练所得策略的跨数据集泛化。可移植性最强的是对规则网格的视觉预算分配，离散宏动作需要依赖特定导航动作空间。[附录 A–C](https://arxiv.org/html/2607.23504v1#A3)<!--ref:liu2026memvln--><!--anchor:section:C-->

<a id="n4"></a>

## N4 · MemVLN（Wang 等）的有界特征库与空间查询

**1　文献与代码。** Yan Wang、Jiangyong Huang、Siyuan Huang、Baoxiong Jia，BIGAI 通用人工智能全国重点实验室、北京大学。[MemVLN: Streaming Episodic Memory for Vision-Language Navigation](https://arxiv.org/abs/2610.35066v2)<!--ref:wang2026memvln--><!--anchor:section:Abstract-->，2026-10-26 v1，10-27 v2。以下采用 v2，抽查 [v1 附录 C.3](https://arxiv.org/html/2610.35066v1#A3.SS3) 的主要真机数字相同，未逐字对比全部版本，未核实会议定稿。[项目页](https://memvln.github.io/) · [MemVLN/MemVLN](https://github.com/MemVLN/MemVLN) `48eeaa9620b217f51559eeb94918a7c788de36f0`（10-27）。有仿真训练、评测、真机端与后训练入口。[README](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/README.md#L89-L168) 说明导航权重还需冻结的 Qwen 与 StreamVGGT，数据下载有准入条件，另需场景。作者也明确[历史软件环境未完全保留](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/README.md#L493-L503)。

**2　问题。** 最近的几帧足以支撑局部运动，却未必能区分「已经经过入口」与「还没到入口」。该研究将短程空间感知与路径回忆拆开，用回合特征库补充前者，再通过遮蔽局部观察的复述任务让记忆读出具有路线语义。读出查询对指令不敏感，真正按语言解释证据的模块是下游 LLM。[§3.1–3.3](https://arxiv.org/html/2610.35066v2#S3)<!--ref:wang2026memvln--><!--anchor:section:3.2-->

**3　架构。**

```text
当前 RGB → Qwen3-VL 视觉编码 → 融合前的当前特征 + 步号 + 相对位姿
                        │                      ↓ 按回合写入，超限合并邻帧
局部最多 16 帧 → 视觉与冻结 StreamVGGT      特征库 → ToMe + 时空编码
                        ↓ 几何适配器            ↓ 两层交叉注意力 ← 300 个可学习查询
                 历史 / 当前局部 token         300 个 memory tokens
                         └───────────────┬──────┘
                   指令 → Qwen3-VL-4B 语言模型 → 导航动作文本 → 环境
                                             └→ 离散动作积分得到下次相对位姿
```

**4　表示与张量。** [附录 A、B](https://arxiv.org/html/2610.35066v2#A1)<!--ref:wang2026memvln--><!--anchor:section:A--> 与 [模型配置](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/configs/llm/qwen3-4b-mem.yaml#L8-L38) 给出 $d=2560$，默认上限 100 帧，每帧目标 100 个压缩 token，ToMe 与 perceiver 各两层、16 头。原库元素为 $(t,z_t,f_t)$，$f_t$ 是视觉特征，不含融合后的几何特征。相对位姿来自离散命令推算，没有保存可监督的真实接触结果。对论文式 (3)–(6) 可写为

$$
U_i=\mathrm{ToMe}(f_i)+e_{\rm time}(i)+e_{\rm pose}(z_i),\quad
m_t=\mathrm{CrossAttn}\big(Q+e_{\rm time}(t)+e_{\rm pose}(z_t),U_{\le t},U_{\le t}\big).
$$

$Q$ 的初始形状为 $[1,300,2560]$，扩展到 batch，读出 $[B,300,2560]$。配置下读出侧每条轨迹最多约 10,000 个压缩键值位置。**300 是语言模型收到的记忆 token 数，不是整套系统存储的 token 数。** 附录 B 的一个 16 帧样例中，局部视觉已有 2,700 token，基线总输入 2,819，增加 300 个读出和 7 个提示或特殊 token 后为 3,126。

**5　生命周期与实现。** 这里尤其要区分三个对象，即按回合保留的原视觉特征、压缩并绑定时空信息后的缓存、每次重新生成的查询输出。

| 模块与行号 | 静态检查所得 |
|---|---|
| [MemVLNAgent.build_mem_modules](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memvln_agent.py#L146-L163)，[处理器初始化](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/qwen/processing_qwen3_vl.py#L445-L457) 与 [占位展开](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/qwen/processing_qwen3_vl.py#L588-L591) | 注册三类记忆特殊词元，展开 300 个占位。占位是传递浮点向量的位置，不需要把记忆量化为词表 ID |
| [Qwen3VLModel_Mem_VGGT.forward](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/qwen/modeling_qwen3_vl_mem_vggt.py#L189-L224) | 先复制原图特征，再将几何嵌入融合到局部分支。默认 `memory_merge_vggt_feat=false`，将融合前的当前特征交给记忆库。返回向量按 `masked_scatter` 覆盖记忆占位嵌入 |
| [ToMeMemoryBank._memory_consolidate](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/memory_module.py#L187-L253) | 按 episode、时刻存有序字典，同一时刻不重复写，特征以 `detach().clone()` 保存。超限时默认 FRME 选择逐 patch 平均余弦最相似的相邻帧，等权平均两帧特征，保留早帧时间和位姿，删除晚帧。FIFO 另可配置 |
| [时空缓存同步](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/memory_module.py#L256-L322)，[训练读出](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/memory_module.py#L337-L462) | 推理按 dirty、removed 时刻增量更新，训练参考路径先收集原特征再批量 ToMe。原始字典特征与经过时空处理的特征可同时驻留，不能按 100×100 直接估算全部显存 |
| [位置编码](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/position_embedding.py#L61-L98)，[时间编码](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/time_embedding.py#L44-L55) | 三维输入 $[x,y,\mathrm{yaw}]$ 经角度转换按 $x,y,\sin\theta,\cos\theta$ 排列后映射。论文列举 cos 在前。默认正弦时间表长 500，索引被截在 0–499，超过该范围的时刻仅靠此表无法区分 |
| [读出与清理](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/memory_module.py#L337-L378)，[检索层](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memory/memory_module.py#L464-L509) | 当前帧写入后读出。不在本次活跃集合中的回合会被删除。每次从可训练查询展开，添加当前时空编码，按 padding mask 读取全部有效位置。返回的是交叉注意力结果，末尾门控融合只出现在注释中 |

**6　训练与复现边界。** [§3.3、附录 A 表 5–7、式 (9)](https://arxiv.org/html/2610.35066v2#S3.SS3)<!--ref:wang2026memvln--><!--anchor:section:3.3--> 使用 R2R/RxR 官方训练轨迹 10,819/19,996 条。同行动方向最多三步合并为中层命令。摘要任务将原指令作为生成目标，并以 FGR2R 子指令和路点对齐构造局部目标；摘要时遮住局部图像 token，迫使网络依靠记忆通道。仿真报告 Val-Unseen，未把它作为独立隐藏测试集。两类损失均为输出 token 交叉熵，条件分别为 $(m_t,\mathcal H_t,\mathcal T)$ 和 $(m_t,\text{摘要提示})$。没有单独的写入价值奖励。

训练冻结原视觉与 StreamVGGT-1B，语言模型用 LoRA，rank 128、alpha 256，记忆与几何适配器从头训练。作者报告可训练量约 1B，bf16，每卡 1、全局 8，1 epoch，8×A100 80G 约两天，AdamW，学习率 $2\times10^{-5}$，衰减 0.05，warmup 400 步，随后 cosine。代码中的 [LoRA 目标与梯度钩子](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memvln_agent.py#L104-L145) 还开放几何融合系数，并对 token embedding 的末三行以外梯度置零。静态检查可确定梯度路径，不能据此保证所有优化器下其他行权值逐位不变。

- [launch.py](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/launch.py#L6-L66) → [run.py](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/run.py#L14-L32) → [MemVLNTrainer](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/trainer/memvln_trainer.py#L556-L588)。[任务混合](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/configs/task/sft_r2r_rxr_w_traj_sum.yaml#L1-L32) 使用四种训练来源，[VideoDistributedSampler](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/data/video_sampler.py#L27-L67) 把同一回合的 clip 按时刻排序。这个顺序对会清除非活跃 episode 的记忆库尤为重要。
- [data/build.py](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/data/build.py#L26-L56) 按最后一次 assistant 消息起点屏蔽输入标签，依赖硬编码 ID 151644 与偏移 3。[sft_forward](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memvln_agent.py#L347-L371) 通过数据源名称识别摘要任务，[融合主干](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/qwen/modeling_qwen3_vl_mem_vggt.py#L299-L365) 按配置把对应视觉位置的 attention mask 置零。默认摘要/导航遮蔽率为 1/0。模型使用 Qwen 的 RoPE 计算文本与视觉位置，记忆内容本身另有上述时空编码。
- 真机后训练按论文式 (9) 使用 $\sum_i w_i L_i/\sum_i w_i$，纠正的非停止动作权重 3，接受动作 0.5，停止 2。[数据文件](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/data/datasets.py#L724-L785) 读取记录位姿、请求、模型预测和实际执行动作，[构造训练项](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/data/datasets.py#L798-L847) 保留下一位置与标签；[取样](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/data/datasets.py#L109-L156) 送入模型时只带当前位姿和所需监督等字段。代码注释明确指出，合并后片段的起点若非真正的推理行，日志模型动作可能与当前状态错位。由此判断纠正标签的噪声需要单独审视。
- **一个可复查的条件性差异。** [后训练配置](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/configs/task/posttrain_realworld_weighted_bc.yaml#L4-L23) 引用 [默认每卡 batch 1](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/configs/default.yaml#L25-L31)，且 [realworld.yaml](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/configs/realworld.yaml#L34-L50) 的训练 batch 也是 1。[compute_ce_loss](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memvln_agent.py#L321-L345) 在每次本地 forward 内先将逐样本加权损失除以该批权重和，再由 trainer 反传。若每批只有一个样本且 $w>0$，则 $wL/w=L$。梯度累积无法重新引入已消掉的权重。故沿用这些默认值不足以确认不同纠正权重实际生效。未获论文历史运行的完整解析配置，不能据此断言作者当时使用了这个批量或其结果无效。

**7　推理。** [eval_release.yaml](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/configs/eval_release.yaml#L22-L52) 取最近 16 帧，`max_act_hist=0`，启用时空缓存，关闭 fast Habitat。[split_eval/run_eval_split.py](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/split_eval/run_eval_split.py#L66-L109) 在构造基础模型后以 `strict=False` 加载增量权重。需按[发布说明](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/README.md#L433-L455) 核对缺失键和英文 RxR guide 范围。[generate](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memvln_agent.py#L378-L405) 生成文字命令，命令集合的幅度与 N3 相近，但走语言解码，未展示统一的低层动作码与推理词流。语言模型生成缓存、几何编码器缓存与记忆字典各有作用，后两者可在 [reset_episode_state](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/model/memvln_agent.py#L205-L268) 一次清空。

[真机 agent](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/realworld/agent.py#L72-L101) 每个前进原子按 25 cm、转向按 15° 积分，模型所用位姿因而可能受打滑或碰撞影响。[step_with_metadata](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/realworld/agent.py#L134-L210) 在动作队列未空时追加 RGB、推进估计位姿并提前返回，不触发新的主干前向。这里不能假定每个低层动作都对应一次独立记忆写入。该客户端还在回合内持续维护 RGB 列表，模型记忆库的固定容量不能用来证明整个服务进程常量内存。[G1 客户端](https://github.com/MemVLN/MemVLN/blob/48eeaa9620b217f51559eeb94918a7c788de36f0/realworld/g1_vln_client.py#L628-L641) 分开运行规划和低层控制线程。推理时不更新策略参数。

**8　实验。** [表 1–3](https://arxiv.org/html/2610.35066v2#S4.SS2)<!--ref:wang2026memvln--><!--anchor:section:4.2--> 给出精确的对照。下表为 VLN-CE Val-Unseen，SR 是成功率，SPL 是按路径效率加权的成功率，单位为百分比。

| 变体 | R2R SR | R2R SPL | RxR SR | RxR SPL |
|---|---:|---:|---:|---:|
| 同文基线 | 43.9 | 40.9 | 48.8 | 43.9 |
| + 记忆 | 45.6 | 41.6 | 53.3 | 45.9 |
| + 几何 | 49.2 | 45.2 | 56.3 | 49.7 |
| + 记忆和几何 | 49.7 | 45.8 | 56.1 | 49.4 |
| + 记忆、几何和摘要 | 55.0 | 50.5 | 55.4 | 48.4 |
| JanusVLN，论文列出的同类外部对照 | 52.8 | 49.2 | 51.4 | 44.3 |

- [附录 C.1 表 9](https://arxiv.org/html/2610.35066v2#A3.SS1) 的零容量对照仍有几何与摘要，R2R 50.9%，RxR 54.9%。默认 100 帧、300 读出后分别 +4.1 和 +0.5 点。将读出加至 600 时反降至 45.1%/50.4%。容量影响并不单调。
- [附录 B 表 8](https://arxiv.org/html/2610.35066v2#A2) 的 RTX 4090 固定输入回放共 102 个决策各重复两次。基础版/完整版平均 503.2/691.0 ms，P95 为 550.0/779.8 ms，进程峰值显存 11.69/21.54 GiB。完整高层策略约 1.45 Hz，独立 PID 控制约 30 Hz。全模型增加了几何模型和记忆，不能把全部时延差归给记忆。
- [真机 G1 附录 C.3 表 11](https://arxiv.org/html/2610.35066v2#A3.SS3) 在同一场景录制 30 个回合，其中 24 个做离线后训练，6 个留出指令各重复 5 次。基础、仅加记忆、完整版、后训练分别成功 5、9、12、14 次。后两者碰撞率均为 46.7%。第 4 条要求找到右侧第二扇门，四种策略均未成功。

**9　评议。** R2R 支持完整系统的增益，RxR 的 SR 和 SPL 却是仅几何变体最高，完整系统的优势落在更低导航误差和更高路线匹配度。将完整系统减去基础模型，不能得到记忆的独立作用。真机后训练只多成功两次，且两条指令改善、两条变差；六条独特指令不足以证明跨场景稳定提升。§6 已指出不看指令的合并与检索会丢失证据。源码进一步表明两帧平均后沿用早帧时间与位姿，连续合并会产生偏向某些观测的非均匀权重。这是可解释的表示误差来源，无法从现有结果归因某次具体失败。[局限](https://arxiv.org/html/2610.35066v2#S6)<!--ref:wang2026memvln--><!--anchor:section:6-->

<a id="n5"></a>

## N5 · 四个层级策略对照

### 从 MemER 看写入标签、推理代码和论文版本

**1　版本辨析。** Ajay Sridhar、Jennifer Pan、Satvik Sharma、Chelsea Finn，Stanford University。[MemER: Scaling Up Memory for Robot Control via Experience Retrieval](https://arxiv.org/abs/2510.20328v1)<!--ref:sridhar2025memer--><!--anchor:section:Abstract-->，2025-10-23 v1，正式收录于 [ICLR 2026，题录为 Scaling up Memory for Robotic Control via Experience Retrieval](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9da515b1ad19d032a7398f00f5ff9b0c-Abstract-Conference.html)。论文集摘要与 v1 的高层是 Qwen2.5-VL-7B-Instruct，[项目页摘要](https://jen-pan.github.io/memer/) 却标成 3B。[memer-policy/memer](https://github.com/memer-policy/memer) 的公开示例是 Qwen3-VL-4B-Instruct。三个标识不能混用。以下实验据 v1，代码据 `fb6dbd0e37a8dd76c965ff3f1344f9b448b61911`（2026-03-31）。

**2–4　问题、模块与表示。** 当关键事件稀疏、固定近窗会漏掉最初状态时，由同一高层模型在读历史后预测下一子任务和要保留的近期帧位置。低层执行器只接收子任务、当前视觉与本体状态。记忆保留可回看的 RGB 图及时间索引，高层看每相机最近 $N=8$ 帧与实践中至多 8 帧代表图，用图像顺序定位事件。未见额外三维位姿库或显式动作后果标签。[§3.2–3.3](https://arxiv.org/html/2510.20328v1#S3.SS2)<!--ref:sridhar2025memer--><!--anchor:section:3.2-->

```text
任务 + 最近帧 R + 历史关键帧 K → 高层 Qwen → 子任务 → π0.5 + 当前图与 q → 动作块
                    ↑                     └→ 候选帧位置 J → 时间聚类 → K'
                    └───────────────────────────────────────────────┘
```

**5　生命周期。** [MemERDeploymentPolicy.reset / step](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/memer_eval/deploy.py#L92-L166) 新建帧列表与记忆对象。每次调用可送多帧，最后一帧时执行一次预测。解析成功才把模型提名的相对位置映射到绝对帧号。[cluster_candidate_indices、EpisodicMemory](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/memer_eval/memory.py#L21-L89) 保留重复投票，按相邻索引差做一维单链聚类，取下中位数，截取最近若干代表，再排除仍在窗口的索引。[默认配置](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/memer_eval/deploy.py#L24-L34) 与[换算函数](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/memer_eval/rollout.py#L306-L342) 给出合并距离 $5\times5=25$ 个原始帧间隔。可见记忆受限，底层帧列表与投票列表仍会增长。它按时间合并相近提名，没有在每次读出时按指令做向量近邻搜索。

**6　训练。** 人工根据子任务类型设定在片段开始、结束或不选帧的规则，自动生成关键帧监督。[§3.3、附录 A 表 4–5](https://arxiv.org/html/2510.20328v1#A1)<!--ref:sridhar2025memer--><!--anchor:section:A--> 中三个任务联合训练高低层，每任务 50 条长示范并有额外低层干预样例。高层冻结视觉与投影，微调语言部分，AdamW、cosine、5% warmup、batch 256、4,500 步、96 H200 GPU 小时。部署高层权重为 $0.2\theta_{pre}+0.8\theta_{ft}$。低层从 DROID 预训练的 π0.5 出发，AdamW、cosine、3.3% warmup、batch 128、18,000 步、48 H200 GPU 小时。未核实原始峰值学习率、独立验证选模和完整损失实现。

公开 [build_qwen_example](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/scripts/generate_sft_data.py#L754-L831) 用被选历史和近期图片构造训练输入，目标为子任务标签及一基相对位置的 JSON。预测 horizon 可令子任务标签前移到未来，输入图片的上界仍是当前步。[4B 参考命令](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/TRAINING_QWEN3VL.md#L37-L75) 外接 Qwen 的 `train_qwen.py`，仅用 50 条 dusting 示范，2×B200、学习率 $6\times10^{-5}$、上限 1,500 步。不能将它的配方代入论文 7B 结果。

**7–8　推理与结果。** [§4 表 1](https://arxiv.org/html/2510.20328v1#S4)<!--ref:sridhar2025memer--><!--anchor:section:4--> 的高层约 1 Hz、低层重规划约 2 Hz，低层每次给出 15 步、15 Hz 动作，执行前 8 步。每项真机 20 轮，Object Search 每轮取 3 物，MemER 取对 59/60，32 帧长历史 47/60，8 帧近历史 38/60。Counting 累计错误勺数分别为 1、12、26。不同指标不能直接相加。[QwenStructuredPredictor](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/memer_eval/inference.py#L162-L283) 可加载模型并生成结构化输出，[离线 rollout](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/memer_eval/rollout.py#L554-L579) 计算逐步子任务准确率；[README 的 94.21%](https://github.com/memer-policy/memer/blob/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911/README.md#L238-L260) 是公开 4B 在 10 条、6,162 步 dusting 离线记录的参考值。仓库将低层训练交给外部实现，无法单靠该数值确认论文真机复现。

**9　评议。** 这里可迁移的是「从同一模型输出候选位置与子任务，并按时间去重」。若连续发生两个近似事件，时间聚类可能将它们合成一次，若提名遗漏则后续无法再读。论文 §5 指出累积清理、调度和单一机体限制。人工确定关键帧规则、针对执行器能力筛选测试物体及单任务开源配方均影响外推。现有结果支持回合内视图回忆对这组真实任务有用，未确认跨随机种子显著性或新回合的持久策略改进。

### RAEM 给写入分配后续回报

Deshu Chen 等，[RAEM: Retrieval-Aware Episodic Memory with Hindsight Credit Assignment for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.12668v2)<!--ref:chen2026raem--><!--anchor:section:Abstract-->，2026-12-08 首发，12-11 v2。相比 MemER 的时间聚类，RAEM 引入语义聚类、显式释放和容量上限。RoboMME 高层为 Qwen3-VL-4B，RoboMemArena 和 RoboCerebra 为 8B；低层前两套使用冻结 π0.5，后者使用冻结 OpenVLA-7B。语言主干先 SFT，分段 PPO 阶段用 LoRA。视觉编码器与索引保持冻结。写入的是图像，文本标签与视觉向量用于索引。候选先按语义中心过滤，再按文本和视觉余弦以 0.6/0.4 混合排序，最多读取 10 张，保留上限 50 张。读查询用指令、上一子任务和当前观测，避免输入尚未预测的下一子任务。[§3.1、§5.1、附录 A](https://arxiv.org/html/2612.12668v2#S3)<!--ref:chen2026raem--><!--anchor:section:3.1-->

高层动作包括选子任务、写入候选和释放 ID。若后续片段 $s$ 调取过的不同帧集合为 $D_s$，成功指示为 $Z_s$，则写入帧 $m$ 可事后获得 $\sum_{s:m\in D_s}\beta Z_s/|D_s|$，每步另扣 $c|M_t|$，默认 $\beta=1,c=0.01$。正奖励在成功片段的检索集合内均分，防止多取帧无上限地提高总信用。它奖励的是「被成功片段取过」，共现但无用的帧仍可分得信用。[§3.2 式 (1)–(2)、附录 D 表 8](https://arxiv.org/html/2612.12668v2#S3.SS2)<!--ref:chen2026raem--><!--anchor:section:3.2-->

[表 2](https://arxiv.org/html/2612.12668v2#S5.SS2)<!--ref:chen2026raem--><!--anchor:section:5.2--> 中 RoboMME GroundedSG 的 SFT、仅片段奖励、再加记忆奖励分别为 53.81±1.90%、56.50±2.51%、60.00±1.77%。由 4 个随机种子各自最后 3 个 checkpoint 汇总，12 次运行不对应 12 个独立种子。MemER 为 42.38±0.33%。[附录 G 表 10](https://arxiv.org/html/2612.12668v2#A7) 又给出 RoboMemArena 上 SFT 模型移去排名前五帧后 TSR 从 39.60% 降至 33.85%。这是检索内容有用的额外证据，仍不能证明每帧边际贡献相等。这里的延迟效用跨**子任务片段**，没有证明新机器人回合从上回合库中获益。

### DrillMem 把检索的终止条件交给独立读者

Haoyue Zhang 等，[DrillMem: Progressive Retrieval over Hierarchical Memory for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.06747v1)<!--ref:zhang2026drill--><!--anchor:section:Abstract-->，2026-12-04 v1。[§3.2–3.3、§4.1、表 2(b)](https://arxiv.org/html/2612.06747v1#S3)<!--ref:zhang2026drill--><!--anchor:section:3.3--> 中事件记录可逐层展开。L1 含意图、时段和观察结果，L2 含物体状态变化、动作及关键帧，L3 保留事件视频与动作转移。工作记忆区分已确认、由动作推断、仍待核实的进度。基于 Qwen3.5-4B 的 OmniJev-4B 负责判断证据是否充分及是否要下钻。RoboMME 里的实际高层规划器是 Qwen3-VL-4B SimpleSG，执行器为冻结 π0.5。部署时均不更新参数。该套件合计 800 次，DrillMem 181 次成功（22.6%），FIFO 截断的 Full Context 为 165 次（20.6%），直接工具检索为 119 次（14.9%）。Counting 子项反低于 Full Context（37.5% 比 42.5%）。额外读者换来灵活访问，但视频归档仍要付存储成本，且此处 Full Context 有截断。

### EventSync 对写入「已完成」设置独立门槛

Jingjiao Zhao 等，[EventSync: Event-Driven Memory Updates for History-Dependent Manipulation](https://arxiv.org/abs/2610.27917v1)<!--ref:zhao2026eventsync--><!--anchor:section:Abstract-->，2026-10-20 v1。[§III、§IV 表 II、IV](https://arxiv.org/html/2610.27917v1)<!--ref:zhao2026eventsync--><!--anchor:section:IV--> 中 Qwen3-VL-4B-Instruct 以 rank 16 LoRA 训练两个 epoch，结合任务计划、已完成子目标、历史图像和当前图像给出带坐标子目标，独立 π0.5 执行。冻结 DINOv2 视觉特征与末端运动轨迹由轻量监测器融合，重复事件还使用 GRU；监测到完成才将子目标追加进文本历史。固定有历史的低层执行器时，RoboMME 上完整监测器 64.5%，去掉轨迹 62.5%，换微调 VLM 监测 61.4%。真机 SwingXTimes 加监测后从 0/10 到 9/10，UnmaskCube 与 SequencePickPlace 在有无监测时都为 7/10。它直接检验了哪些任务需要完成证据。识别一次动作尚未完成与检索上次失败并改进下次策略，属于不同的效用尺度。

<a id="g05"></a>

## N6 · G0.5 的视觉短窗、推理词元与动作词元

**1　文献与代码。** Yicheng Liu、Zibin Dong、Baijun Ye 等，Galaxea Team，[G0.5: One Autoregressive Stream for Robot Reasoning and Action](https://arxiv.org/abs/2608.11739v1)<!--ref:liu2026g05--><!--anchor:section:Abstract-->，2026-08-12，arXiv v1。[项目页](https://opengalaxea.github.io/G05/) · [官方仓库](https://github.com/OpenGalaxea/GalaxeaVLA) · [检查点目录](https://huggingface.co/OpenGalaxea/G05) · [仓库发布说明](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/README.md#L18-L28)。静态核查固定在 `89f2322b4ad016e192437adc1a2c253b05bab246`。作者公开了微调、推理、动作编解码和多个任务入口。下文分别给出论文预训练、公开 R1Lite 微调示例和可选服务路径。三者默认行为有实质差异。

**2　问题。** 机械臂遮挡和移动底盘带来短时部分可观测性。增加视觉历史有助于区分刚拿起物体、抓取失败与尚未尝试。把所有历史 patch 直接送入自回归解码器又会增加计算。G0.5 将跨帧融合放进视觉编码器，并让解码器在生成动作前选用子任务、目标框、二维轨迹或动作提示等中间监督。这两个机制分别控制**能看见什么**和**如何把观察转成动作**。[§3.1–3.3，图 2–3](https://arxiv.org/html/2608.11739v1#S3)<!--ref:liu2026g05--><!--anchor:section:3-->

**3　论文主路径与可选分支。**

```text
每相机短窗 RGB → ViT 空间与跨帧融合 → 只留末帧视觉 token ┐
连续状态嵌入 + 机型标记 + 指令 ──────────────────────────┴→ Qwen3.5-2B
  条件段 | EOC | 可选子任务、框、轨迹或提示 | EOV | 部件标记与离散码
                                             ├→ AR 续写 → ActionCodec 解码 → 动作块
                                             └→ 可选 FM 专家 → 连续动作块
```

**4　表示与计算。** 设每路相机有 $T$ 帧，每帧 $P$ 个空间 patch。源码的 [factorized 分支](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/qwen35/vision.py#L359-L418) 对加时间编码的特征投影一次，按固定 patch 位置跨时间计算 $V'=\mathrm{softmax}(Q_t K_t^\top/\sqrt d+M_{\mathrm{causal}})V_t$。再以[二维 RoPE 处理的原始 Q、K 和混合后的值](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/qwen35/vision.py#L465-L472)在每帧内做空间注意力，最后才做输出投影。由这两个注意力轴可推得每层每路分数矩阵的元素数为 $O(PT^2+TP^2)$。该估算不含编码器其余层、投影或解码器，短窗增长仍有成本。

[层号与门控](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/qwen35/vision.py#L560-L578) 和 [forward](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/qwen35/vision.py#L734-L889) 显示，时间坐标从 $-(T-1)$ 到 0，可选压缩到预训练跨度。最终选取每个视频的末帧。若按论文每 4 层一次、[公开的 24 层视觉规格](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/model/g05.yaml#L205-L225) 并在最后一层舍弃历史，融合位于第 4、8、12、16、20、24 层。按三路 256²、patch 16、空间合并 2 算，每路剩 64 个视觉 token，共 192 个、宽 2,048。此处的计数只含图像，不含各时刻本体状态占位、分隔符和文本。视觉 token 数相同也可能对应单帧输入。

[§3.1、§4](https://arxiv.org/html/2608.11739v1#S3.SS1)<!--ref:liu2026g05--><!--anchor:section:3.1--> 把动作按部件对齐到 27 维，对活动部件做残差向量量化（RVQ），量化器另有时间对比训练。论文描述每轮每个活动控制组输出标记和 8 个码，静止部件可省略。[R1Lite 配方](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/task/r1lite.yaml#L22-L41) 的左右控制组各 9 维、两夹爪各 1 维、下肢 7 维，夹爪另走规则二值化，残差轮数为 2、码本大小 4,096。这里的 27 是统一动作槽位宽度，不能据此推算真机自由度或固定的语言序列长度。

**5　生命周期。** [数据集采样](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data/base_lerobot_dataset.py#L391-L434) 读取时间偏移 $[-(T-1)s/f,\dots,-s/f,0]$ 的图像与状态，$s$ 为步幅、$f$ 为源频率。仅在多帧且 `temporal_freq>0` 时进入[视觉记忆路径](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_model_qwen35.py#L205-L263)。训练时同一个丢弃标志控制整批历史并在分布式进程间广播。丢帧时只留末帧，并在嵌入散射之后、生成注意力掩码和位置之前，将[历史本体状态也改为 padding](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_model_qwen35.py#L361-L405)。论文报告整段历史丢弃概率 30%，代码缺参时为 0。[§5.3.2](https://arxiv.org/html/2608.11739v1#S5.SS3)<!--ref:liu2026g05--><!--anchor:section:5.3.2-->

部署有两种不同的写入规则。[普通服务](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/scripts/serve_policy.py#L262-L303) 用同一时刻输入扩展时间轴。[多帧服务](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/scripts/serve_policy_mem.py#L322-L380) 为各相机和状态键维护长度由处理器决定的双端队列，只在动作块需要重算时写入。[首次重复填满、随后追加、reset 清空](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/scripts/serve_policy_mem.py#L418-L469)。因此若每次执行 $m$ 步才请求新块、控制频率为 $f_c$，稳态覆盖约 $(T-1)m/f_c$ 秒，忽略通信和执行抖动。训练步幅和执行步幅不一致会改变模型感知到的时间尺度。服务端没有按关键事件做长期归档。

**6　监督与优化。** [§3 式 (1)、§4](https://arxiv.org/html/2608.11739v1#S4)<!--ref:liu2026g05--><!--anchor:section:4--> 用 14 种机体与网络及具身 VQA 单阶段混训，排除 DROID，后者另做后训练。规则切分加多模态模型生成语言标签，跟踪生成目标框，正运动学与投影生成末端二维轨迹。每条机器人样本从 8 种格式中加权抽取一种，含无推理格式，子任务文本获更高权重。主干只在生成段 $\mathcal G$ 上优化 $-\sum_{i\in\mathcal G}\log p(x_i\mid x_{<i})$。视觉塔开放训练，AdamW、预热、恒定、余弦衰减。未核实基础预训练总步数、峰值学习率、硬件、精确混合权重和另加 FM 专家的完整训练过程。

| 静态核查 | 源码所能支持的结论 |
|---|---|
| [GalaxeaCoTProcessor](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data_processor/processor/galaxea_cot_processor.py#L125-L139) → [样本模板](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data_processor/processor/samples_builder.py#L265-L300) 与 [MixedSamplesBuilder](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data_processor/processor/samples_builder.py#L891-L912) | 未指定 builder 时用无 CoT 基类。混合器按有标签且可用的候选加权抽一个，推理时用指定评测模板，否则退回基类。仅凭处理器类名不能判定开启推理监督 |
| [MemoryCoTBuilder 与 MemorySubtaskCoTBuilder](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/data_processor/processor/samples_builder.py#L668-L737) | 仓库另有输入旧文本并输出 `memory_update` 或子任务加更新文本的模板。所查默认服务没有把输出自动写成下一步文本记忆的闭环。也未核实这两个模板用于论文预训练 |
| [finetune.py](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/scripts/finetune.py#L1183-L1205) → [forward_train](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_policy.py#L633-L699) → [encode_train](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/io/input_preprocessor.py#L929-L987) → [ARHelper.cal_ce_loss](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/helpers/ar_helper.py#L191-L263) | 前后两段分别编码，拼接后截断并传回边界。下一个词元损失忽略 −100，按有效位置平均。只启用连续控制且无 CoT 时跳过交叉熵 |
| [控制符切分](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/io/input_preprocessor.py#L794-L905) → [Qwen3.5 前向](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_model_qwen35.py#L411-L495) → [专家前缀缓存](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_model_qwen35.py#L543-L573) | 训练按 EOV 划分，因此专家可获得已标注的推理段，动作真值后缀在边界外。全注意力缓存按位置切片。需要循环状态时优先取边界快照，[GatedDeltaNet](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/qwen35/gated_deltanet.py#L436-L467) 对满足条件的前缀额外执行一次递推。该实现说明混合主干不能仅截短 K/V 就假定循环状态自动回滚 |
| [基础配置](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/model/g05.yaml#L173-L255) 和 [FMHelper](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/helpers/fm_helper.py#L284-L312) | 专家可选只读前缀 K/V、只接循环状态或两者。这里默认 `cross_attn_only`，且 `joint_training=false` 在流损失路径分离前缀缓存梯度。双头开启时有 CE 和 FM 两项，与论文明示的基础预训练单目标分开理解 |

[R1Lite 任务](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/task/r1lite.yaml#L42-L88) 配合[数据](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/data/r1lite.yaml#L1-L10)和[基础模型](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/model/g05.yaml#L220-L255)定义单帧、无显式 CoT、同时启用离散与连续头的微调，动作块 $[B,32,27]$，配置 batch 8、10 epoch、学习率 $4\times10^{-5}$、视觉倍率 0.1、预热 200 步、权重衰减 0.03，每样本 4 个流噪声样本。**仅覆盖 [g05_mem.yaml](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/model/g05_mem.yaml#L1-L38) 仍不足以启用多帧**。它继承时间层频率为零的基础配置，覆盖专家层型与检查点位置。[服务文档](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/docs/deployment/serve_policy_mem.md#L5-L14) 示例为 6 帧，所引预训练配置未见于这次提交的公开配置树。不能将 6 帧直接写成论文全部实验所用长度。

**7　推理和执行接口。** [prefill](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_policy.py#L754-L779) 按 AR 模式读取 EOC 前内容。[forward_inference](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_policy.py#L1021-L1056) 在 `predict_cot` 开启时先生成到 EOV，再传更新后的状态生成动作。[generate_action](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/g05_policy.py#L892-L974) 中连续头先写 `action`，离散码经 `decode_ar` 后写 `ar_action`，仅在前者为空时才把后者作为 `action`。[PolicyInferencer](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/inferencer.py#L148-L161) 后处理实际读取 `action`。因此上述双头示例到执行端的是 FM 输出。比较之下，[libero_ar](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/task/libero_ar.yaml#L30-L37) 和 [libero](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/configs/task/libero.yaml#L27-L34) 分别只启用离散和连续路径。FM [在多步 Euler 更新间重用条件缓存](https://github.com/OpenGalaxea/GalaxeaVLA/blob/89f2322b4ad016e192437adc1a2c253b05bab246/src/g05/models/g05/helpers/fm_helper.py#L432-L475)，这部分重用限于当前动作块。

**8　实验能分清什么。** 作者称常规评测使用无 CoT 格式。下表第二至四行来自专门开关推理的实验，不能将其增益归入视觉记忆。

| 条件与原始来源 | 结果与比较边界 |
|---|---|
| [§5.3 表 4](https://arxiv.org/html/2608.11739v1#S5.SS3)<!--ref:liu2026g05--><!--anchor:section:5.3-->，BEHAVIOR，50 任务各 10 实例，单检查点策略评测两轮取均值 | 单帧后训练 4 epoch 后 G0.5 为 0.3136，π0.5 为 0.2626。分数按目标谓词完成程度给部分分。没有配对的去视觉记忆预训练对照，0.0510 的差不能全记到时序预训练或在线读历史上 |
| [§5.6 图 11](https://arxiv.org/html/2608.11739v1#S5.SS6)<!--ref:liu2026g05--><!--anchor:section:5.6-->，R1-Lite，同检查点，Air Fryer，每格 5 次，阶段指令由外部给定 | 开启子任务和框推理后，AR 进度由 2.4 到 3.8，FM 由 2.1 到 2.7，满分 5 |
| [§5.6，Cook Bacon](https://arxiv.org/html/2608.11739v1#S5.SS6)，相同协议 | AR 从 1.5 到 3.4，FM 从 1.2 到 2.0。按「5 次整数阶段数取均值」应为 0.2 的倍数，1.5 以及上行的 2.1、2.7 需要额外聚合规则才能解释，沿用原文数字，未自行修正 |
| [§5.6，PP Bench](https://arxiv.org/html/2608.11739v1#S5.SS6)，单阶段，64 次 | 指令遵循率 AR 65.6% → 67.2%，FM 59.4% → 60.9%，各约多 1 次。没有足够证据断定单阶段存在稳定收益 |

**9　评议。** G0.5 给出了能直接接入统一自回归流的两个独立接口。历史影响末帧表示，所需的解码器图像位置数不随窗长增加，但模型不能按需重读已经删除的旧帧。显式推理位于动作之前，允许动作对其直接做因果注意力，但增加了串行解码量。论文 §5.6 推测 FM 只读池化摘要，公开实现则可以读取前缀 K/V，未核实实验使用哪一版。两头分开闭环运行，后续所见图像与实际生成的推理文本会分叉。现有证据支持部分分阶段操作中推理开关与执行进度相关，尚不能据此推断统一流天然更擅长长时记忆，也未验证跨回合经验积累。

## 审计范围与交叉索引

| 材料 | 实际核查 | 解释边界 |
|---|---|---|
| N1 | arXiv v1 §3–6、附录 B/C 的划分说明与 D、项目页、GitHub 历史及 README | 无训练或推理源码，未逐条重查所有杯序与抽屉配置的交集 |
| N2 | v2 §3–5、表 1–2、7–8、13、附录 A/B/F，v1 目录和 SWA 段，OpenBMB、数据卡；固定提交下训练入口、处理器调用、动作头、RMBench 两种推理路径 | 未核真机驱动、历史训练数据全集、未执行权重及仿真。OpenReview 访问受限 |
| N3 | v1 §3–4、表 1–8、附录 A–C/E；按题名、作者和仓库名消歧 | 未定位作者实现，不用同名仓库填补 |
| N4 | v2 §3–4、6、附录 A–C，v1 真机表，项目页；固定提交的配置、采样、嵌入、状态管理、训练、评测及 G1 客户端 | 未实测时序同步、数值等价性及纠正权重生效情况，未核具体历史运行配置 |
| MemER | v1 §3–5、附录 A，会议题录、项目页、公开 4B 配方、导出与高层部署路径 | 未用公开配方替代原文模型，无独立执行或低层复现 |
| RAEM / DrillMem / EventSync | 原始预印本的上列方法、实现细节与指定实验表，补充机制对照 | 未做仓库级审计，不认定其实现可直接运行 |
| N6 | v1 §3–4、§5.3、§5.6，固定提交的视觉塔、GDN 边界状态、样本模板、损失、R1Lite 与两份 LIBERO 配置、动作解码和两种服务路径 | 未核完整预训练配置、论文 FM 版本、图 11 评分聚合及真机部署时的覆盖参数 |

检索以截止日为上界。先用论文短名、完整标题、作者名和 GitHub 名称查找来源，再用 `Qwen3-VL`、`Qwen3.5-4B` 与 `RoboMME`、`history`、`episodic`、`manipulation` 组合进行 arXiv 正文检索，沿论文给出的项目页和官方仓库追到具体提交。GitHub 连接器用于直接核对目录、文件和提交。所引代码位置均为固定提交上的静态观察。出现模型名、训练默认值、样本分母或计时定义差异时分别列出。此处以同一主干在不同决策接口上的比较为选择标准，无法据此估计全部机器人记忆工作的发表分布或平均效应。
