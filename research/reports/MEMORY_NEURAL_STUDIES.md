# 神经记忆专题｜历史是怎样进入下一步计算的

[主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [索引](MEMORY_PAPER_CODE_INDEX.md) · [矩阵](MEMORY_ARCHITECTURE_MATRIX.md)

**阅读约定。** 本卷按每条信息还能否被单独寻址排列。图中箭头为数据依赖，无独立模块时只画运算。$B,L,H,d$ 分别表示批量、段长、头数、每头宽度。除显式说明，以下语言模型都不保存机器人动作、实测后果、物理转移或空间坐标，不以未来操作奖励训练，也没有实机或跨会话读写证据。每张卡按身份、问题、架构、表示、生命周期、训练、推理、实验、判断组织。公开仓库一律按链接固定版本做静态检查，未确认安装、运行或数值复现。未列的逐样本划分、硬件时数、显著性或独立官网均未核实，数值依各自论文版本，不在异构表间比较名次。

<a id="gdn"></a>
## N1　Gated DeltaNet ｜固定空间中怎样更新一个已有绑定

**身份与问题。** Songlin Yang、Jan Kautz、Ali Hatamizadeh，MIT CSAIL、NVIDIA。[Gated Delta Networks: Improving Mamba2 with Delta Rule，2412.06464v3](https://arxiv.org/abs/2412.06464v3) <!--ref:gdn--><!--anchor:section:Abstract-->，2024-12-09 首发，2025-03-06 v3 为 ICLR 2025 定稿。[NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921) 即公开实现。统一衰减可以遗忘整段，若只想修订某个键的内容，全局遗忘会伤及其它关联。delta rule 让新写入取决于已有预测的残差。

~~~text
h_t → Q/K/V 投影 → 短因果卷积、SiLU、Q/K 归一化 → q_t,k_t,v_t
  ├→ 衰减 α_t、更新强度 β_t          ↓
  └→ 输出门                    状态 S_(t−1) → S_t → S_t q_t → 归一化、门控、投影
可选混合堆叠 H1 加滑窗注意力，H2 再含 Mamba2
~~~

**表示和生命周期。** [论文 §3 式10、§4 表4](https://arxiv.org/html/2412.06464v3#S3) <!--ref:gdn--><!--anchor:section:3-->。按列向量记，$S\in\mathbb R^{d_v\times d_k}$，每个头

$$
\bar S_t=\alpha_t S_{t-1},\qquad
S_t=\bar S_t+\beta_t(v_t-\bar S_t k_t)k_t^\top,\qquad o_t=S_t q_t .
$$

若 $\|k_t\|=1$ 且 $\beta_t=1$，写后 $S_t k_t=v_t$。对正交键，修订项的贡献为零，但仍有 $\alpha_t$ 衰减。对相关键，误差会以键内积的比例传递。因而“有门”并不保证独立存取。更新是解析递推，普通前向只改序列状态，无需调用优化器。按步顺序及短卷积保存局部次序，没有逐项时间索引或原始证据。

**训练。** 1.3B 模型，全模型下一 token 预训练，FineWeb-Edu 100B tokens，Llama 2 tokenizer 32K，长度 4K，混合版滑窗 2K。AdamW，峰值 $4\times10^{-4}$，1B token warmup 后余弦，batch 0.5M tokens，衰减 0.1，裁剪 1。作者用单 H100 测吞吐，不能据此给总训练卡时。与 TTT 区分的依据是执行运算，论文把它解释为在线优化不意味着部署时训练主干。

**推理与仓库。** 固定 [b53d6d3a161267432a79c1c04af69fa52bddc921](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/README.md#L41-L70)。[模型选择](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/lit_gpt/model.py#L280-L295) → [GatedDeltaNet.forward L132–199](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/lit_gpt/gated_delta_net.py#L132-L199) 将 $[B,L,D]$ 投影为多头，计算 log 衰减、sigmoid 更新门，传入旧矩阵。缓存包括 Q/K/V 短卷积状态和矩阵。具体实现可转置矩阵布局。独立序列应换用新缓存，框架重置未做动态检查。

- **可核查的限制。** L141 对 $L=1$ 选择 `fused_recurrent`，L189–192 只处理 `chunk`，其余抛 NotImplementedError。在这个文件中不能把单步解码算作已实现。训练用分块内核与 Ora 的专用解码后端属于不同代码路径。
- [pretrain.py L104–116](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/pretrain.py#L104-L116) 设 AdamW 与恢复，[L141–190](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/pretrain.py#L141-L190) 左移目标、融合交叉熵和梯度累积，[L244–301](https://github.com/NVlabs/GatedDeltaNet/blob/b53d6d3a161267432a79c1c04af69fa52bddc921/pretrain.py#L244-L301) 包含多长度验证与数据入口。未跑外部评估工具。

**结果与判断。** 六项 2K 截断检索平均分，DeltaNet 26.2，Mamba2 29.8，纯 GDN 30.6，Transformer++ 37.0，Samba 37.3，H1 39.0，H2 40.1。纯 GDN 在 FDA 23.7 低于 Mamba2 25.3。相对强递归基线的 0.8 分不足以认定覆盖全部检索需求，混合版同时改变层型。表3常识均分 H1 56.40 略高于 H2 56.18，排序也随指标改变。可迁移的是固定大小残差写入的计算性质，原文 H1/H2 均不能充当 Qwen3.5 的结构图。

<a id="titans"></a>
## N2　Titans ｜“持续存在”的参数与“测试时改变”的权重

**身份与问题。** Ali Behrouz、Peilin Zhong、Vahab Mirrokni，Google Research。[Titans: Learning to Memorize at Test Time，2501.00663v1](https://arxiv.org/abs/2501.00663v1) <!--ref:titans--><!--anchor:section:Abstract--> 首投日期为 2024-12-31，[Google 书目列 NeurIPS 2025](https://research.google/pubs/titans-learning-to-memorize-at-test-time-2/)。**Peer-reviewed / Published** · **Official Implementation Not Verified**。[正式会议稿，第 3–8、34 页](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf) 保留惊讶度、遗忘与三种组合，附录 G.1 还列出 GPT2 + MAC + MAL 与 ARMT 的长序列比较。正式稿表 2 增列 Gated DeltaNet-H2 等对照，提取到的 W 栏只到 8K，以下 16K 三元组严格指 v1。未核到由这些作者发布、与该版本对应的完整训练及推理仓库。问题是怎样用非线性映射压缩长历史，同时避免单次突变把后续相关片段排除在记忆外。

~~~text
段 S_t → q → 旧神经记忆 M 读出 h → [静态前缀 P, h, S_t] → 段内因果注意力 → y → 与新记忆读出相乘得到 o
               ↑                                                       ↓
               └──────── 键值关联损失、动量、遗忘 ←───────────────────────┘
MAC 如上。MAG 并联滑窗注意力与记忆并门控。MAL 让记忆作串行层。
~~~

**表示与写入。** [§3 式8–18、§4 式22–25](https://arxiv.org/html/2501.00663v1#S3) <!--ref:titans--><!--anchor:section:3-->。令 $M:\mathbb R^{d_k}\to \mathbb R^{d_v}$ 为线性映射或 MLP，$U$ 与其可写参数同形，$P\in\mathbb R^{N_p\times d}$ 为训练得到、测试固定的前缀。把写入样本的投影记为 $(k_t,v_t)$。

$$
\ell_t=\|M_{t-1}(k_t)-v_t\|_2^2,\quad
U_t=\eta_t U_{t-1}-\theta_t\nabla_M\ell_t,\quad
M_t=(1-\alpha_t)M_{t-1}+U_t .
$$

读为 $M(q)$ 的前向，写需要内层梯度。$\eta$ 控制过往梯度影响，$\theta$ 控制当前步幅，$\alpha$ 控制旧权重衰减。清掉旧权重但留下动量仍可把旧信息写回来。MAC 用注意力输出更新记忆，段内读写顺序有因果意义。块内共同参考起始参数求梯度可并行，不等价于每个 token 都用刚更新的参数求梯度。无从某个键直接恢复整段原始历史的保证。

**训练与推理。** FineWeb-Edu，170M/340M/400M 各训 15B tokens，760M 训 30B。外层语言建模学习投影、门、记忆相关参数与注意力，AdamW、$4\times10^{-4}$、余弦、衰减 0.1、0.5M tokens/batch、4K 长度、Llama 2 32K 词表。内层关联误差既用于训练前向也用于新序列。开始新独立序列需要明确 $M,U$ 初值，不能用静态 $P$ 推出动态状态会跨用户继承。没有已核实的跨会话存盘与回滚策略。局部注意力开销随窗口，神经记忆需额外梯度计算和状态带宽。

**实验证据。** [§5.3 表2、§5.4 图6、§5 消融](https://arxiv.org/html/2501.00663v1#S5) <!--ref:titans--><!--anchor:section:5.3-->，RULER 单针 16K，按 PK/N/W 顺序，TTT 为 88.4/4.4/0.0，Titans 纯记忆 LMM 为 96.2/80.2/80.6，MAC 为 98.4/97.4/95.2。MAG 在 N 为 98.6，高过 MAC。BABILong 分 few-shot 和微调两种协议，不能把后者当零样本。论文还消融深度、动量、衰减和卷积。对挑战性检索的结果强于“更新会学到跨任务策略”的证据。频繁出现的无关噪声也可产生高关联误差。惊讶度与下游效用之间缺少等价关系，无法由单针分数推出真实操作收益。

<a id="ttt"></a>
## N3　TTT ｜把每个样本的隐藏状态写成小模型

**身份。** Yu Sun、Xinhao Li、Karan Dalal、Jiarui Xu、Arjun Vikram、Genghan Zhang、Yann Dubois、Xinlei Chen、Xiaolong Wang、Sanmi Koyejo、Tatsunori Hashimoto、Carlos Guestrin，Stanford、UCSD、UC Berkeley、Meta AI。[Learning to (Learn at Test Time): RNNs with Expressive Hidden States，2407.04620v4](https://arxiv.org/abs/2407.04620v4) <!--ref:ttt--><!--anchor:section:Abstract-->，2024-07-05 首发，2025-08-31 v4 更新相关工作与局限，作者称实验在 v1 已完成。[ICML 2025](https://proceedings.mlr.press/v267/sun25h.html)。

**问题、结构和状态。** 递归状态能否成为一个学习器，让训练过程本身选择自监督任务和读出方式？

~~~text
x → K,V 视图 → 小模型由 K 预测同一输入的 V 视图 → 更新序列私有 W
└→ Q 视图 ───────────────────────────────────→ f_W(Q) → 残差主干 → LM
外层 CE 对投影、初值与学习率反向传播，内层以关联误差更新 W
~~~

[§2.4–2.7，图7、表1](https://arxiv.org/html/2407.04620v4#S2) <!--ref:ttt--><!--anchor:section:2.7-->。每头线性状态为 $d\times d$ 或两层扩张至 $4d$ 的 MLP，含偏置等。简式 $W_t=W_{t-1}-\eta(x_t)\nabla_W\|f_W(Kx_t)-Vx_t\|^2$，读 $f_{W_t}(Qx_t)$。$f(u)=u+\mathrm{LN}(f_{\rm res}(u))$，所以实现里的目标出现 $Vx-Kx$。$W_0$ 共享学习，状态按序列分配。小批 16 共享起点算梯度，通过三角依赖让位置只见其前缀。没有像素库、逐 token 历史 KV 或外部检索。

**训练和部署。** [附录 C 表3](https://arxiv.org/html/2407.04620v4#A3) <!--ref:ttt--><!--anchor:section:C--> 用 Pile 和 Books3，125M 至 1.3B，0.5M token/batch。125M 配方 4,800 步、峰值 $3\times10^{-3}$、2.5B tokens，1.3B 为 50,000 步、$10^{-3}$、26B。AdamW $(0.9,0.95)$，衰减 0.1，10% 线性预热，余弦终值 $10^{-5}$。内层基础步幅 Linear 1、MLP 0.1，再乘学习门。推理更新内层状态，外层权重保留。解码还需保存批内未完成的累积量，重置只清单个矩阵可能不足。

**代码核查。** 两个官方仓库职责不同。

- [JAX 6f529b124c7fb5879b33c06926408b15add1d82f，ttt/train.py L17–97](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/train.py#L17-L97) 从 LMDataModule 接数据，make_train_step_fn 对目标与 loss_masks 做交叉熵，jax.value_and_grad 更新外层。[读我](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/README.md#L41-L66) 列数据及分片依赖。
- [PyTorch cd831db10c8c9a0f6340f02da5613316a8a92b67，TTTCache](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L515-L599) · [TTTLinear](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L918-L1066) · [TTTMLP](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L1072-L1264) · [TTTForCausalLM](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L1579-L1641)。初始头矩阵复制为 $[B,H,d,d]$，L970–975 计算残差目标和解析 LN 反向，L1003–1005 累积梯度，L1063 写 cache。内层有梯度语义，无需通用优化器逐 token 更新全模型。此模型定义不能代替另一仓库的训练过程。

**结果和判断。** 表1同为 125M，改进线性注意力与等价重写 PPL 都是 15.23，加入可学初值单独为 15.27，LN 与残差后 14.05，小批更新 12.35，学习率门 11.99，换 Mamba 主干后 11.09。该顺序消融不能把全差额归于 TTT。§3.1 指出更大计算预算下 TTT-MLP 每参数优势可被额外 FLOPs 抵消。对控制的启示限于状态与更新成本，在线重建较好仍可能只学到输入纹理。

<a id="mt"></a>
## N4　Memorizing Transformers ｜显式保存少数层的可寻址历史

**身份与问题。** Yuhuai Wu、Markus N. Rabe、DeLesley Hutchins、Christian Szegedy，Google。[Memorizing Transformers，2203.08913v1](https://arxiv.org/abs/2203.08913v1) <!--ref:mt--><!--anchor:section:Abstract-->，2022-03-16，ICLR 2022 spotlight。文内第一次出现的定义可能很远，局部窗口看不到，更新全部权重又昂贵。

~~~text
同一 q ─┬→ 当前段 + XL 局部注意力 ─┐
        └→ 历史 K/V 近邻 → 重算注意力 ─┴→ 每头门控相加 → 后续层 → 下个 token
                       ↑ 段结束后追加当前 K/V，旧条目环形覆盖
~~~

**表示和生命周期。** [§3–4，式1–2、表4](https://arxiv.org/html/2203.08913v1#S3) <!--ref:mt--><!--anchor:section:3-->。12 层，宽 1024，8 头每头 128，默认第 9 层检索。逻辑库存 $[B,H,M,d]$ 各一份 K/V，每个 query 取近似 top-32 后再 softmax。$o=\sigma(b_h)o_{\rm mem}+(1-\sigma(b_h))o_{\rm local}$，同一头的门与当前内容无关。局部 T5 相对偏置，远端候选无位置偏置。段按文档顺序，batch 内文档用独立库，新文档清除。跨训练步缓存断梯度，归一化 Q/K 缓和旧表征与新网络之间的尺度偏移。保留投影值而非原文。

**训练及推理。** C4 长文、PG-19、arXiv 数学、按仓库组织的 GitHub 文件、Isabelle。32K SentencePiece，下一 token 训练，Adafactor 学习率 1.0，预热千步后平方根衰减，每批 $2^{17}$ tokens，32 TPU cores。主表标注 500K 步，§4.2 对 Isabelle 明说 100K 步因过拟合停止，故不据表题将其写成统一 500K。部署读写库，无权重更新。§4.2 约 200M 模型 TPUv3 训练步耗时从 0.2 s 升至 8K 库 0.25 s、65K 库 0.6 s，不能当端到端推理时延。

**源码与结果。** [Google Research Meliad cc1aef50bdcda007e7ea15be9b9a89b95996d17a 说明](https://github.com/google-research/meliad/blob/cc1aef50bdcda007e7ea15be9b9a89b95996d17a/README.md#L46-L59) 明确描述该变体。此为公开框架快照，没证实与原实验逐行一致。[MemoryManager](https://github.com/google-research/meliad/blob/cc1aef50bdcda007e7ea15be9b9a89b95996d17a/transformer/memory/memory_factory.py#L81-L124) 实例化 [MemoryOnTpu](https://github.com/google-research/meliad/blob/cc1aef50bdcda007e7ea15be9b9a89b95996d17a/transformer/memory/memory_layer.py#L363-L427)，写入对 K/V 停梯度，库容量须整除写入长度，指针取模，topk_retrieval 对查询停梯度，reset 按布尔数组选库。[候选近似选择](https://github.com/google-research/meliad/blob/cc1aef50bdcda007e7ea15be9b9a89b95996d17a/transformer/memory/memory_layer.py#L268-L300) 采用分组，不是全库严格 top-k。[训练入口](https://github.com/google-research/meliad/blob/cc1aef50bdcda007e7ea15be9b9a89b95996d17a/transformer/ht_main.py#L32-L60) 从 gin 配置启动，历史实验绑定及 checkpoint 未独立确认。

表4保持 2048 局部长度和同长 XL cache，额外 65K 库令 arXiv PPL 2.42→2.26、PG-19 11.88→11.37、GitHub 2.10→1.80。§3.2 报告大库从头训有时不如小库预训再扩大。内容查找对定义重现有直接意义，但检索相似键不保证当前物理状态仍相容。把一层旧 K/V 接给另一个模型还面临表示漂移与位置偏置差异。

<a id="infini"></a>
## N5　Infini-attention ｜同一批 K/V 的两种用途

**身份与问题。** Tsendsuren Munkhdalai、Manaal Faruqui、Siddharth Gopal，Google。[Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention，2404.07143v2](https://arxiv.org/abs/2404.07143v2) <!--ref:infini--><!--anchor:section:Abstract-->，首发 2024-04-10，08-09 v2 加背景与实现细节。所查版本按预印本引用，未核官方完整仓库。目标是使超长输入的层状态有界，保留段内精细依赖。

~~~text
当前段 Q,K,V → 段内因果 dot-product attention ─┐
       Q → 读 (M,z) 的归一化线性关联 ─────────┴→ 每头学习门 → 下一层
     K,V → 读后累积，或只累积关联残差 → 下段的 (M,z)
~~~

**表示、训练和推理。** [§3.1.2 式7–9、§4 表2–3](https://arxiv.org/html/2404.07143v2#S3) <!--ref:infini--><!--anchor:section:3.1.2-->。每头 $M\in\mathbb R^{d_k\times d_v},z\in\mathbb R^{d_k}$，记 $R(Q)=\phi(Q)M/(\phi(Q)z)$，逐行除。线性版写 $\phi(K)^\top V$，delta 版写 $\phi(K)^\top(V-R(K))$ 加到 $M$，$z$ 累加键特征。独立流从空统计开始，读前一段状态，再更新。没有保留原始条目的时间倒排索引，分段决定何时从精确转为压缩。推理不需要梯度。各层段内为 $O(L^2 d)$，状态不随段数增加，但按层和头复制。

PG-19、Arxiv-math，小模型 12 层×8 头×128，段长 2048，训练长度 32768 即展开 16 段。另一个 passkey 试验在 1B 模型替换注意力、以 4K 输入继续预训练 30K 步、batch 64，再用 5K 任务微调 400 步。[附录 A](https://arxiv.org/html/2404.07143v2#A1) 的长文 LM 用 Adafactor，学习率 0.01、线性预热 1000 步后余弦、batch 64，每段做梯度检查点。大模型继续预训练和微调学习率为 $10^{-4}$，具体冻结范围未核。PG-19 PPL 线性 9.65、delta 9.67，Arxiv-math 2.24、2.23。表列 Memorizing Transformers 11.37、2.26，记忆容量与训练展开不同，无法据此认定同算力优势。

**关键反例。** 1M 长度 delta 的开头/中间/末尾口令 token 准确率，零样本 7/6/97，微调后 100/100/100。数字描述特定格式经监督后的能力，无法推广到任意旧帧、组合推理或跨回合经验。近乎相同的 PPL 也说明是否加残差写要看指标。

<a id="rmt"></a>
## N6　Recurrent Memory Transformer ｜读写位置可以显式监督到什么程度

**身份与问题。** Aydar Bulatov、Yurii Kuratov、Mikhail S. Burtsev，MIPT、AIRI。[Recurrent Memory Transformer，2207.06881v2](https://arxiv.org/abs/2207.06881v2) <!--ref:rmt--><!--anchor:section:Abstract-->，2022-07-14 首发，12-08 v2，NeurIPS 2022。把每层历史移成少数跨段 token，能否靠任务损失学会保留有用信息？

~~~text
[读槽 M_(s−1), 数据段 X_s, 写槽] → 共享 Transformer → 数据 logits + 末尾写槽 M_s
           ↑                                                              ↓
           └───────────────────── 下一段读入 ────────────────────────────────┘
~~~

**表示与生命周期。** $M_s\in\mathbb R^{m\times B\times D}$。起始槽可训练，之后由上段输出覆盖。前后两组槽在输入时复制同一份记忆。读槽在数据之前，写槽能看完数据，不能让数据反向读到写槽而漏未来。一次段计算约用 $L+2m$ 个位置，可另挂 XL 缓存。没有显式的相似检索或可逐条删除的原始证据。段间按选择的反向传播深度学习，部署只递推激活，不改初始参数。

**训练与代码。** [方法与表2](https://arxiv.org/html/2207.06881v2) <!--ref:rmt--><!--anchor:section:4--> 的 WikiText-103 为 16 层、10 头、宽 410，enwik8 为 12 层、8 头、宽 512。Adam 起始 $2.5\times10^{-4}$，线性日程分别 200K、400K 步。LM 与复制、逆序等合成任务分开。没有额外 reward。[booydar/LM-RMT，e2895080868afc390386220f2b68a56c4a218126](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/README.md#L31-L49) 是这篇的仓库。源自 Transformer-XL，勿和后续百万长度实验混用。

- [初始化、拼接、掩码](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/mem_transformer.py#L635-L699) 和 [forward L777–813](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/mem_transformer.py#L777-L813) 证明 `mem_at_end` 模式下返回末 $m$ 个隐藏态，与数据 loss 分开。
- [train.py L427–440](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/train.py#L427-L440) 评估按 batch 复制初值并循环回填，[L461–516](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/train.py#L461-L516) 先 detach，再按 `mem_backprop_depth` 取历史段参与训练。仅保留状态不意味着损失能穿过全部历史。权重恢复见 [L290–304](https://github.com/booydar/LM-RMT/blob/e2895080868afc390386220f2b68a56c4a218126/pytorch/train.py#L290-L304)。

**结果与判断。** WikiText-103 段长 150，XL 75 槽 $24.68\pm0.01$，RMT 25 槽 BPTT-2 为 $24.85\pm0.31$，两者 75+5 为 $24.47\pm0.05$。表2报告标准差。README 的 23.99 对应表内 **XL 150 + RMT 10**，还应计入 [附录 A.5 表5](https://arxiv.org/html/2207.06881v2#A1.SS5) 的双倍训练步数 400K 和系数 0.01 的记忆槽辅助损失。两个组合配置均用 BPTT-3，不能当作纯 RMT。显式槽节省历史条数，代价包含额外位置、训练展开和分段等待。每层缓存与最后一层读写槽的“一个 token”字节数不同。

<a id="n7"></a>
## N7–N8　边界对照｜复用旧激活与学习常驻参数

|项目|Transformer-XL|Persistent Memory|
|---|---|---|
|来源|Zihang Dai、Zhilin Yang、Yiming Yang、Jaime Carbonell、Quoc V. Le、Ruslan Salakhutdinov，[1901.02860v3](https://arxiv.org/abs/1901.02860v3) <!--ref:txl--><!--anchor:section:Abstract-->，2019-01-09→06-02，[ACL 2019](https://aclanthology.org/P19-1285/)|Sainbayar Sukhbaatar、Edouard Grave、Guillaume Lample、Herve Jegou、Armand Joulin，FAIR，[Augmenting Self-attention with Persistent Memory，1907.01470v1](https://arxiv.org/abs/1907.01470v1) <!--ref:persistent--><!--anchor:section:Abstract-->，2019-07-02|
|问题及图|段边界切断依赖。上一段各层隐藏态 → stop gradient → 与本段拼接生成 K/V ← 本段 Q → 相对位置注意力|把前馈知识改作可寻址向量。训练共享 K/V + 输入 K/V → 统一注意力 ← 当前 Q|
|存读更新|每层缓存 $[M,B,D]$，相对位置解决重复段坐标歧义，截断尾部保留最近状态。新流应清空|每头持有与样本无关的参数槽。训练反传更新，推理仅读。词级配置 36 层、8 头、2048 持久向量|
|训练和结果|[§3–4 表2](https://arxiv.org/html/1901.02860v3#S4) <!--ref:txl--><!--anchor:section:4-->，enwik8 12 层 41M 为 1.06 bpc，对 44M 12 层 Transformer 1.11。另一个 WT103 base 配置为 Adam $2.5\times10^{-4}$、200K 步|[方法及表2](https://arxiv.org/html/1907.01470v1) <!--ref:persistent--><!--anchor:section:3-->，text8 大模型加 adaptive span 为 114M、1.08 bpc，对 209M Transformer + adaptive span 1.07。勿将参数节省读成准确率提升|
|源码及限制|[kimiyoung/transformer-xl，44781ed21dbaec88b280f74d9ae2877f52b492a5](https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/pytorch/mem_transformer.py#L619-L673) 逐层拼隐藏态并 detach，见 [注意力](https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/pytorch/mem_transformer.py#L216-L237)、[WT103 脚本](https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/pytorch/run_wt103_base.sh#L3-L25)、[训练与载入](https://github.com/kimiyoung/transformer-xl/blob/44781ed21dbaec88b280f74d9ae2877f52b492a5/pytorch/train.py#L265-L330)。不同于直接储存已投影 K/V|未核对该文的官方可运行版本。术语 **Neural Persistent Memory** 未唯一指向一篇论文，此处和 Titans 的 persistent 均指固定参数语义，不冒充同名论文|

### 阅读与复核边界

以完整标题、neural persistent memory、associative memory、test-time learning、linear attention、hybrid recurrent 为检索词，核 arXiv 版本、可得官方发表记录及上链代码。N1–N6 阅读方法、主表和可得训练说明，N7–N8 做节选对照。GitHub 的固定提交均为取证快照。没有对照每个历史 release 的依赖锁，未跑环境、单测、吞吐或正确性实验，亦未用非官方移植替作者作实现保证。
