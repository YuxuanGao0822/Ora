# 视觉历史与预测模型｜从保留证据到更新世界状态

[主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [矩阵](MEMORY_ARCHITECTURE_MATRIX.md) · [论文与源码](MEMORY_PAPER_CODE_INDEX.md)

本卷选一个前端压缩器和一个有独立记忆记录的世界动作模型做逐项拆解。另用选帧、跨会话问答和潜在状态模型作对照。指标均来自作者，源码只做静态阅读。下文的“未核”包括检查范围内无法确定，不能推成作者未做。

<a id="ma"></a>
## V1　MA-LMM ｜压缩发生在进入大语言模型之前

**1　身份。** Bo He、Hengduo Li、Young Kyun Jang、Menglin Jia、Xuefei Cao、Ashish Shah、Abhinav Shrivastava、Ser-Nam Lim，马里兰大学帕克分校、Meta、UCF。[MA-LMM: Memory-Augmented Large Multimodal Model for Long-Term Video Understanding](https://arxiv.org/abs/2404.05726v2) <!--ref:malmm--><!--anchor:section:Abstract-->，首发 2024-04-08，以下按 04-24 v2 §3–4、附录 D–E。[CVPR 2024 出版稿](https://openaccess.thecvf.com/content/CVPR2024/papers/He_MA-LMM_Memory-Augmented_Large_Multimodal_Model_for_Long-Term_Video_Understanding_CVPR_2024_paper.pdf) · [项目](https://boheumd.github.io/MA-LMM/) · [官方源码 ffe9fa9e89757e4433012029f19286c3c280ab1d](https://github.com/boheumd/MA-LMM/tree/ffe9fa9e89757e4433012029f19286c3c280ab1d)。公开训练、模型和评估路径，依赖外部权重和数据，可运行性未测。

**2　问题。** 一百帧各产生 32 个 query，直接拼接需要 3,200 个视觉前缀位置。若任务相关信息可由每步少量 query 从历史特征中读出，语言模型只需最后 32 个。关键假设是相邻同位置相似性足以判定冗余。这针对视频条件生成，记忆价值由当前视频的标签决定。

**3　数据流。**

~~~text
帧 x_t → 冻结 EVA-CLIP ViT-G/14 → 视觉特征 + 帧位置 → 视觉库 ── K,V ─┐
                                                                    ↓
学习的 query 与文本 → Q-Former 各层 self-attention → cross-attention
                        ↑          ↓                         ↓
                     各层 query 历史库               最后一步 query
                 两库分别作超长合并                    ↓ Linear
                                                 冻结 Vicuna-7B → 文本
~~~

**4　表示。** 设 $F_t=V(x_t)+PE(t)$。实现的例子为每帧 $[B,257,1408]$，视觉库 $[B,T,P,C]$，query 库在各层缓存进入注意力的隐藏态 $[B,T,N,D]$。32 指学习的 query 数，启用指令输入时要核对实际隐藏序列长。历史项经投影形成 K/V，当前项给出 Q。空间靠 patch 序及视觉编码器，时间靠帧位置加法。无动作、结果或转移字段，不可还原像素。

**5　写、读、更新。** 分别在视觉位置或 query 槽 $j$ 上取 $i_j=\arg\max_i \cos(F_{i,j},F_{i+1,j})$，两槽原有计数 $c,d$，合并向量 $(c F_i+d F_{i+1})/(c+d)$，新计数 $c+d$。前面的融合帧不会因再次合并而与单帧等权。**每个空间位置可以选不同的时间对**，压缩后的同一行可能不对应任何真实一帧。对于移动物体，前景、背景和文字可能失去同时出现的证据。此为从索引运算得出的限制，论文未直接测这个错误率。

**6　训练。** [v2 §3.3、附录 D 表11](https://arxiv.org/html/2404.05726v2#S3) <!--ref:malmm--><!--anchor:section:3--> 描述冻结两端，以 InstructBLIP 初始化 Q-Former，按视频和任务问题监督目标文本 $-\sum_i\log p(w_i\mid w_{<i},V)$。代码还声明了投影和图像时间嵌入，不能从论文简称推出只有注意力参数进入优化器。长视频分类用 LVU 七项、Breakfast、COIN。LVU 每视频 1 fps 采 100 帧，224 分辨率，库长 20。4×A100，AdamW $(0.9,0.999)$，衰减 0.05，余弦，$10^{-4}$，总 batch 64，20 epochs。无独立写入价值损失、强化奖励或推理期梯度。样本数与逐样本去重未核，GPU 小时未核。

**7　推理。** 逐帧预填视觉库与分层 query 库，最后一次投影拼到文本前，分类生成用 beam 5。历史写入时 detach，视频末清理。没有将库当成 Vicuna 的跨请求 KV。视频长度增加，语言前缀有界，视觉编码次数仍随帧数增加。提前中断、变长并批或同一模块并发多流时，依靠模块属性和计数清理的路径需要额外隔离，未观察到实际串流事故。

**8　证据。** [v2 §4，表6、8](https://arxiv.org/html/2404.05726v2#S4) <!--ref:malmm--><!--anchor:section:4--> 的分类成绩如下，单位均为准确率百分数。

|对照|LVU|Breakfast|COIN|
|---|---:|---:|---:|
|无双库|48.3|74.6|72.3|
|仅视觉库|61.5|91.8|92.4|
|仅 query 库|58.0|81.4|88.5|
|双库 + 相似合并|63.0|93.0|93.2|
|FIFO，表8|61.3|88.5|90.4|

**9　判断。** 相对仅视觉库，第二个库只再提高 1.5、1.2、0.8 个百分点。不能把相对无库的整段增益都归给 query 写入。表8的 FIFO 与合并都是 100 帧、32 token、作者报告 GPU 占用 19.1，故对合并算法的证据更直接。上述表未据多种子方差作显著性判断。附录 E 明示顺序处理时间增加。对动作流的可迁移单位是前端压缩算子，独立 Q-Former 层级缓存依赖此模型结构。该结果没有检验遮挡后精确接触位置或跨任务动作成功。

**源码核对。**

|入口与定位|实际数据流及差异|
|---|---|
|[LVU 启动脚本 L1–29](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/run_scripts/lvu/train.sh#L1-L29) · [YAML L32–78](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/projects/malmm/cls_lvu.yaml#L32-L78) · [train.py L129–136](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/train.py#L129-L136)|脚本选 relationship，history 100、stride 20，覆盖 YAML 的 $10^{-5}$ 为 $10^{-4}$。任务工厂构造数据集和模型，runner 训练。配置分 train/val/test。单脚本不能直接代表全部七项平均。|
|[Blip2VicunaInstruct_MALMM L55–112](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2_vicuna_instruct.py#L55-L112) · [forward L159–210](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2_vicuna_instruct.py#L159-L210)|冻结设置、逐帧加 image_pe、历史拼接再展平读库、写入断梯度。|
|[MBBertSelfAttention L75–81](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2.py#L75-L81) · [L168–184](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2.py#L168-L184) · [memory_bank_compress L352–392](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2.py#L352-L392)|历史 K/V 与当前 K/V 沿序列拼接。按代表帧计数识别末帧，超长则沿维 1 做 cosine、max、gather、scatter_add。|
|[目标掩码 L281–310](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2_vicuna_instruct.py#L281-L310) · [generate L362–449](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/lavis/models/blip2_models/blip2_vicuna_instruct.py#L362-L449) · [test.sh L1–32](https://github.com/boheumd/MA-LMM/blob/ffe9fa9e89757e4433012029f19286c3c280ab1d/run_scripts/lvu/test.sh#L1-L32)|标签排除 padding、问题与 query，取 LLM loss。测试脚本仍走 train.py，传 resume_ckpt_path。不能据另一个 evaluate.py 文件名认定测试路径。|

<a id="v2"></a>
## V2　对照与评测｜把选择、感知和跨会话聚合拆开

- **不知道未来问题时选什么。** [SVMemAgent: A Streaming Video Memory Agent for Query-Agnostic Online Frame Selection，2609.18540v1，§3–4，表2、4](https://arxiv.org/html/2609.18540v1) <!--ref:svmem--><!--anchor:section:4--> 用 DINOv3-Base 加语义和时间分支，先判断是否丢弃，保留时再选替换槽。伪标签阶段用二分类和槽分类损失，GRPO 阶段借助回答 token 的平均对数概率。训练预算 16 帧，测试贪心。Qwen3-VL-8B 上 VideoMME、LongVideoBench、EgoSchema、RVS-Ego 平均 63.4，严格在线的 reservoir 为 62.2，FIFO 为 58.5，冷启动无 GRPO 为 62.6。在 RVS-Ego 上与 Flash-VStream 同为 58.8。保留原图有利于重新读细节，但尚未提问时，重要性只能对训练问题分布取期望。
- **能否只记描述。** [MemLens: Benchmarking Multimodal Long-Term Memory in Large Vision-Language Models，2605.14906v1，§3–4，表3及图2](https://arxiv.org/html/2605.14906v1) <!--ref:memlens--><!--anchor:section:3.4--> 有 789 题和 32K 到 256K 四种长度。634 道图像必要或有帮助的题，直接给证据、去掉干扰时，GPT-5.4 准确率从有图 93.13 降到无图 1.74。这测的是**证据缺失**。在完整检索场景的 32K 档，跨 3–8 个会话聚合的最高分为 Kimi-K2.5 的 44.06。两组样本、模型和分母均不同，不能相减来估算检索损失。跨会话答题也没有策略写入后再执行的环节。

<a id="map"></a>
## W1　MaP-WAM ｜记忆给规划器，视觉计划给执行器

**1　身份。** Sizhe Zhao、Haozhe Xie、Weiyu Zhao、Chenchu Zhang、Huan Wang、Chenyang Wang、Qinglin Liu、Shengping Zhang，哈尔滨工业大学及其威海青岛研究院、NTU、山东大学。[Memory as Plans: World-Action Modeling with Memory-Grounded Planning，2609.11561v1](https://arxiv.org/abs/2609.11561v1) <!--ref:mapwam--><!--anchor:section:Abstract-->，2026-09-10 预印本。[项目](https://sizhezhao.github.io/projects/MaP-WAM/) · [aipixel/MaP-WAM，3ff1472f8421ea8658fe2879a2920368c4b4d2c0，README L21–25](https://github.com/aipixel/MaP-WAM/blob/3ff1472f8421ea8658fe2879a2920368c4b4d2c0/README.md#L21-L25)。根目录及发布清单只证实说明文档，训练、推理和权重未勾选。下述机制均为论文层面。

**2　问题。** 当下一步要依赖已遮挡的颜色与位置，文本可能丢失细节，逐帧前缀又抬高控制成本。作者假设可将历史价值集中在段切换时，段内执行器只接收当前计划和局部状态。这要求分段可预测且计划足够细。

**3　接口。**

~~~text
已完成段 (指令, 实测八帧) + 初帧
    ├─ 初帧与段末帧 → Qwen3.5-4B → 下一段语言
    └─ 全部稀疏帧 + 下一段语言 → Wan2.2-5B CWM → 视觉计划
                                      ↓
当前观测、本体、进度 → WAP 视频/动作/进度分支 → 动作块、进度
        ↑                                      ↓ 执行
        └── 实测图与邻近计划帧对齐 ← 环境反馈 ── 达阈值 → 写实测段
~~~

**4–5　表示与生命周期。** [§3.2–3.4、附录 B–D](https://arxiv.org/html/2609.11561v1#S3) <!--ref:mapwam--><!--anchor:section:3.4-->。存 $C_i=(l_i,G_i)$，每段等分八份，取每份末帧，$G_i\in\mathbb R^{H\times W\times 3\times8}$。规划第 $k$ 段时，初始帧加历史有 $1+8(k-1)$ 帧，经 VAE 变为 $1+2(k-1)$ 个时间位置。计划中的未来帧与已观察证据有相似的数据类型，写入时**以真实执行图替换生成图**。存储稀疏时空证据，未在该记录中存完整动作、奖励或显式状态差。以最近一批动作的预测进度均值判定是否过阈值 0.95。下一块的条件进度另取最近两个进度参考帧，比 RGB 平均绝对差，将更像当前观测的帧进度与当前估值平均。判为完成不等于独立成功验证。

**6　训练。** [§4.1–4.3、附录 A、F 表3](https://arxiv.org/html/2609.11561v1#S4) <!--ref:mapwam--><!--anchor:section:4.1-->。RMBench 每任务 50 条示教，规划器多任务训练，WAP 按任务单训。两级规划均以全局指令为条件。训练用标注边界，WAP 条件为真值计划，进度加均匀噪声 $[-0.1,0.1]$ 后截断。语言计划监督微调，CWM 条件流匹配，WAP 目标为视频、动作、进度三个等权流匹配项。对线性路径 $x_s=(1-s)x_0+s x_1$，速度目标可写为 $x_1-x_0$，路径反向时符号随之改变。动作和进度共享噪声时间，视频独立。动作专家 1.02B、隐宽 1024，进度专家 207M、隐宽 256。没有针对下回合效用的奖励。

|8×A800 80GB，AdamW、余弦、学习率均为 $10^{-4}$|每卡 batch|梯度累积|epochs|衰减|参数口径|
|---|---:|---:|---:|---:|---|
|VLM|4|2|8|0.1|LoRA rank 32、alpha 64|
|CWM|1|8|100|0.01|表中无 LoRA，冻结细目未核|
|WAP|8|8|40–100|0.01|专家按视频权重插值初始化，冻结细目未核|

**7　推理。** 回合由首帧开始。CWM 段间因果掩码允许前缀 KV 缓存，WAP 缓存固定计划，动作训练跨度 32，推理 10 次去噪，执行前 8 步。更新进度和记录，无部署时参数学习证据。作者称 WAP 约 827 ms/块，附录 H 在单卡 A800、BF16、batch 1，预热 5 次均值测 100 次，**排除了**预填、提示编码、传输及 VAE，且没有将段切换的规划计入固定执行器。该时间无法与整机实时控制期限直接比较。

**8　结果。** [表1–2、图3–5、附录 H](https://arxiv.org/html/2609.11561v1#S4.SS4) <!--ref:mapwam--><!--anchor:section:4.4-->。仿真 9 项全局 seed 0，各 100 次，83.3% 对 LingBot-VA 77.1%，但 Observe and Pick Up 仍只有 19%，Rearrange Blocks 为 66% 对 LingBot-VA 的 100%。Blocks Ranking、Cover Blocks、Press Button 三项进度消融平均 96.7% 对无校准 73.7%，其中 Press Button 反为 96% 对 98%。Franka 实机两任务各收集 50 条训练轨迹、各测 50 次，Find Button 88%、Press Buttons 68%，后者文中基线均为零。验证划分、独立训练种子的置信区间未核。

**9　判断。** 去掉视觉历史会改变物体身份与位置预测，进度校准还可减少计数漂移。表2隔离的是进度设计，不能用 23 个百分点量化写入收益。训练使用真值分段和计划，部署需预测，边界错位可能污染后续记录。固定执行器成本依赖有独立规划器与执行器，单流模型只能借鉴证据与预测分开记账的语义。数据并未检验跨回合策略改善。

<a id="dreamer"></a>
## W2　以 DreamerV3 检查“记住”与“预测”的分界

[Hafner 等，Mastering Diverse Domains through World Models，2301.04104，World model、Actor critic、Experience replay](https://arxiv.org/html/2301.04104) <!--ref:dreamer--><!--anchor:section:World%20model--> 的三个时间方向不同。

~~~text
回放序列 (观测、动作、奖励等) → 学习世界模型参数
在线上一状态 + 已执行动作 → h_t → 先验 p(z_t | h_t)
实测 x_t + h_t → 后验 q(z_t | x_t,h_t) → 在线行为
从回放后验起步 → 纯模型想象 → actor / critic 学习
~~~

- **过滤。** $h_t=f(h_{t-1},z_{t-1},a_{t-1})$，先验只见过去，后验融合本次观测。状态用于预测，即便无法从状态恢复旧帧也可能足够。与 MaP-WAM 的共同点是避免把预测直接当成新观测。
- **学习。** 重建、奖励、延续预测和两个方向不同的梯度路径。动态项 $D_{KL}(\mathrm{sg}(q)\Vert p)$，表征项 $D_{KL}(q\Vert\mathrm{sg}(p))$，sg 停梯度。critic 同时接收想象和回放价值损失，文中权重分别为 1 和 0.3。执行时无需从 replay 中按相似度查找一个成功案例。
- **源码。** [danijar/dreamerv3，e01491fad6434b2245a3b8ca201dd7faedcc458c，RSSM L45–135](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/rssm.py#L45-L135) 的 initial/observe/_observe 在 reset 时屏蔽旧状态及动作，imagine 使用模型，loss 对两 KL 分别加 free nats 下限。[Agent L115–214](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py#L115-L214) 从策略路径到训练时选择 imagination 起点，另见 [L312–337 回放上下文](https://github.com/danijar/dreamerv3/blob/e01491fad6434b2245a3b8ca201dd7faedcc458c/dreamerv3/agent.py#L312-L337)。跨回合留存的是训练数据及学习到的参数，不能据此标注“测试时直接读取过去失败回合”。此处只取机制对照，不将当前仓库默认值追认成论文历史配置。

### 阅读记录

检索词包括 MA-LMM、streaming query-agnostic frame selection、multimodal cross-session memory、memory-grounded world-action、Dreamer RSSM。V1/W1 核对原文方法、结果和附录及所链仓库，V2 查方法与结果，W2 查模型、学习与代码。未检查外部数据授权和数据文件逐项划分，未加载模型。比较所需的时延口径、训练条件及未证实行为见各节。

<a id="worldmemory"></a>
## W3　WorldMemory ｜过去可重建、未来可预测、动作会改变，三种命题分别检验

**1　身份。** Jiahao Liu、Yupeng Zheng、Chaoyue Li、Yuhang Zheng、Zhongpu Xia、Haoran Li、Dongbin Zhao，中科院自动化所、国科大、NUS、Anyverse Dynamics。[WorldMemory: Unifying Recall and Prediction in World Action Models，2612.18403v2](https://arxiv.org/pdf/2612.18403v2) <!--ref:worldmemory--><!--anchor:section:3-->，2026-12-11 首发，12-14 v2 预印本。HTML 题头出现匿名占位，身份依 [arXiv 元数据](https://arxiv.org/abs/2612.18403v2)、v2 PDF 首页和[署名项目页](https://liujiahao2077.github.io/WorldMemory.github.io/)交叉确认。[官方代码 ef15573d65bf8eb2996ab86fd43f260bccad0ca1](https://github.com/liujiahao2077/WorldMemory/tree/ef15573d65bf8eb2996ab86fd43f260bccad0ca1) · [权重页](https://huggingface.co/liujiahao2077/WorldMemory)。

**2　问题。** 当前动作损失只在决策真正需要旧信息时约束状态。作者改用过去片段的条件生成形成稠密监督。关键竞争解释是模型只是多见了最近动作，或仅靠首帧匹配。本研究值得拆解之处是分别给了动作、记忆、回忆监督与首帧的增量，以及推理时状态干预。

**3　模型。**

~~~text
多视图 → 冻结 Wan 与 Phoenix 特征 ─┬→ World DiT ← 初帧锚、M_(t−1)
语言、机器人状态、最近动作 ───────┘       ↓ 倒数第二块生成候选
                                     门控更新 M_t → 下一决策
                                         ├→ 历史带噪片段复原（训练）
                                         ├→ 未来视觉去噪
                                         └→ Action DiT 读记忆与视觉 → 连续动作
~~~

**4–5　表示与更新。** [§3.1–3.3、附录 B](https://arxiv.org/html/2612.18403v2#S3) <!--ref:worldmemory--><!--anchor:section:3.1-->。World/Action DiT 各 30 层，宽度 3072/1024。主相机初帧 64 锚 token，历史状态 $[B,128,3072]$，以 BF16 存，单样本约 0.75 MiB，不含锚、临时 KV 与工作空间。每视角 256² 图，两个 $16\times16\times48$ 特征沿通道拼，按 $2\times2$ patch 化。读条件另含语言、本体和已执行动作，动作输入有时间元数据，结果由后续观测体现，无独立成功或失败标签。过去五帧编码为两个时间切片，查询带时间和旋转位置。门 $g_i=\sigma(G([\mathrm{LN}(M_{t-1,i}),\mathrm{LN}(C_{t,i})]))$，$M_t=M_{t-1}+g\odot(C_t-M_{t-1})$。首步直接取候选，后续门初值 0.1。记忆不读取带噪目标，动作和未来路径也不读回忆查询，部署删去该分支。

**6　训练。** 历史、未来、动作各做一次有效标签归一化的 flow matching。$z_\sigma=(1-\sigma)z+\sigma\epsilon$，目标 $\epsilon-z$，三个加权 MSE 等系数相加。轨迹内依时间先累积上下文再计损失，跨决策截断梯度，换回合清记忆与首帧。InternData-A1 约 3,500 小时，计划 batch 1024、46,646 步，RMBench 九任务各 50 条示教、每项 100 次评估，RoboMemArena 26 项各 100 条训练、50 次评估。后训练日程 batch 256、50K 步，AdamW $(0.9,0.95)$、衰减 0.01、峰值 $5\times10^{-5}$、5% 预热后余弦至 $5\times10^{-7}$，视觉编码与 UMT5 冻结。真实训练迭代和验证集选择未复核。

**7　推理。** 每决策先写一次并缓存上下文 K/V，再固定记忆完成去噪，仿真 10 步、实机 4 步。附录 B.2 实机每 16 个控制步更新，32 步块中把排队的 12 步固定，向队列追加 16 步。新执行结果不在发出指令的时刻写成成功。推理只更新状态。固定存量并不保证任何给定平台的截止期限。

**8　结果。** [§4 表1–6、图4–5](https://arxiv.org/html/2612.18403v2#S4) <!--ref:worldmemory--><!--anchor:section:4.4-->。RMBench 无记忆预训练的递增消融为 34.33 → 加动作历史 52.33 → 加门控 59.33 → 加历史回忆 81.22 → 加首帧 85.22%。有预训练为 86.67%，表中 MemoryWAM 83.0% 为逐任务训练。RoboMemArena 全任务成功率从无预训练 75.85 到 82.46%，Astra (Codex) 67.31%。四项真机每策略每项 30 次，均值 70.83% 对 π0.6-Mem 40.83%。这些表没有给出可据以判断跨训练种子稳定性的成对结果。

**9　判断。** §4.4 固定观察和去噪噪声交换状态，使揭盖位置对调。重复跨任务交换使 Cover Blocks、Swap T 成功率相对下降 88.89%、70.45%，清零相对下降 84.85%、65.91%。这比线性探针更能说明动作依赖记忆。异任务移植会引入分布偏移，不能由损失的幅度推算正确记忆的收益。表4的检索、TTT 和压缩是作者在该 WAM 上的改造，不能代表这些方法各自最强配置。历史回忆的 +21.89 个百分点是在固定增量顺序下测得，也不能独立于动作历史解释。表中换回合清空，跨任务交换是诊断性破坏。

|固定提交的代码|核查到的行为|
|---|---|
|[README L43–85](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/README.md#L43-L85) · [checkpoints.py L35–44](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/checkpoints.py#L35-L44)|公开的是下载、两基准后训练和评估入口。WorldActionModel 严格载入，训练与推理权重转换不同。没有以此核验 InternData-A1 全预训练或真机部署链。|
|[models/world.py L63–139](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/models/world.py#L63-L139) · [models/memory.py L11–38](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/models/memory.py#L11-L38)|generated_mask 禁止未来和动作读取历史查询。GatedMemoryUpdate 接两个宽向量，256 隐层、SiLU、每槽一个标量，FP32 混合后转回，reset 直接取 candidate。|
|[BatchBuilder L46–160](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/batching.py#L46-L160) · [train.py L94–149](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/train.py#L94-L149) · [losses.py L17–59](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/losses.py#L17-L59)|首帧、最近动作、预填和历史采样分开。training_step 返回 detach 的 BF16 状态，每条流分别回填。三种掩码对应三种目标，有效坐标数跨卡归一化。|
|[Policy L17–87](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/inference.py#L17-L87) · [act L151–231](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/inference.py#L151-L231) · [prepare_context L602–676](https://github.com/liujiahao2077/WorldMemory/blob/ef15573d65bf8eb2996ab86fd43f260bccad0ca1/src/world_memory/models/world.py#L602-L676)|reset 清状态。record_action 接收提交的控制和执行前测量，接口本身不能确认已按物理预期完成。推理历史查询长度为零，反复调用 denoise 后提交 cache.memory。|

## W4　同名近邻的任务边界

- [WorldMem: Long-term Consistent World Simulation with Memory，2504.12369v3，方法及 Minecraft 评测](https://arxiv.org/html/2504.12369v3) <!--ref:worldmem--><!--anchor:section:3--> 存生成帧的潜在 token、姿态和时间，用视场重叠等做贪心选取，再通过 cross-attention 注入。重访时的一致性要求生成内容能自洽。一个错误生成的物体也可能一直自洽，故不能凭一致性当作实测事实。
- [Mem-World: Memory-Augmented Action-Conditioned World Models for Persistent Robot Manipulation，2606.18960v3，§4 表2、图5](https://arxiv.org/html/2606.18960v3) <!--ref:memworld--><!--anchor:section:4--> 用腕部视角的 4D surfel 索引估计未来相机可见性，按几何贡献选历史视图。第三视角 PSNR 从按间隔取帧 22.58 提到 24.78。作者另报告 π0.5 增训生成的成功轨迹后三项真机均值由 58% 至 72%。后者还改变数据、筛选和训练预算，属于合成数据后训练证据，无法分离在线记忆的边际作用。

**增补审计。** W3 查署名 PDF、HTML 方法、主表、附录和所列实现，W4 仅核原文方法及相关结果，不把模拟器生成回放和真实策略经验合并。
