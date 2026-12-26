# 具身记忆专题 | 机器人究竟记住了什么

[主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [架构矩阵](MEMORY_ARCHITECTURE_MATRIX.md) · [GMP](#gmp) · [MEM](#mem) · [EventVLA](#eventvla) · [EvoMem-VLA](#evomem) · [ReflexMem](#reflexmem) · [SKIM](#skim) · [IOM](#iom) · [SimpleARM](#simplearm) · [EM-WAM](#emwam) · [版本与发布审计](#audit-robot)

**区分一次动作没做好、一次尝试失败和一次任务结束。** 一次尝试（trial）后物体可被摆回原位，潜在物理参数与策略历史仍在。一次任务（episode）结束后，只有显式保留下来的记录或参数变化才可能影响另一回合。把训练过的控制器换到新任务，和让新任务读到旧任务的记录，又是不同的证据。

| 可直接检验的命题 | 报告中最接近的证据 | 范围限制 |
|---|---|---|
| 当前状态相似时，先前动作有助于识别未知动力学 | [GMP，图 7、9](https://arxiv.org/html/2604.18933v2#S4) | 同一 episode 内，物性固定。训练示范已包含试探策略 |
| 过去失败的上下文能帮助切换策略 | [MEM，§IV-B](https://arxiv.org/html/2603.03596v2#S4) | 人类纠正数据，两种具体故障 |
| 视觉事件原图或有向变化 token 可以弥补遮挡 | [EventVLA，表 4](https://arxiv.org/html/2606.20092v3#S5) 和 [EvoMem-VLA，表 3](https://arxiv.org/html/2610.05418v1#S4) | 在线事件选择和离线标签质量共同决定可见证据 |
| 写入前核验能减少虚假完成记录 | [ReflexMem，附录 C 表 6](https://arxiv.org/html/2611.38435v1) | 受感知程序、验证器及执行器覆盖范围限制 |
| 学到的筛选规则可以跨任务使用 | [SKIM，表 II](https://arxiv.org/html/2612.39037v1#S4) | 迁移的是筛选策略。若有既往经验，评测前已经固定 |
| 在下一次遇见相同物体时减少探测 | [IOM，表 III](https://arxiv.org/html/2607.23702v1#S4) | 明确跨回合，要求实例可辨且隐藏属性稳定 |
| 记住身份和当下定位可以分开 | [SimpleARM，表 8、11](https://arxiv.org/html/2609.36595v1#A4) | 有类型的状态需要工具识别，感知错误可能一直保留 |
| 可预测的任务进度与意外的局部变化需要不同的读取路径 | [EM-WAM，表 3–5](https://arxiv.org/html/2611.35690v1#S5) | 双路径在部分任务上有收益，随机写入本身也能带来增益 |

以下各节的编号对应同一技术模板。正文定位以各节链接的版本为准。图是依照论文或明确标出的源码重画的数据流。公式用等价简写，省略 batch 维时会给出单样本形状。结果均为作者报告，读图近似值用「约」标记。**所有仓库证据均为静态阅读，均未实跑或验证复现。**「未核实」表示在本次核对范围内缺少可据以填写的材料。没有专门列出梯度分配、LoRA、学习率、硬件、数据划分或显著性检验的地方均按未核实处理。

<a id="gmp"></a>

## 1. GMP | 先判断何时读取，再决定读取哪段交互

**1 · 版本与实现。** [Gated Memory Policy: In-Context Memorization and Adaptation](https://arxiv.org/abs/2604.18933)，Yihuai Gao、Jeff Jinyun Liu、Shuang Li、Shuran Song，Stanford。2026-04-21 v1 题名为 *Gated Memory Policy*，本文据 [08-03 v2，§3–5、§8](https://arxiv.org/html/2604.18933v2)。[项目页](https://gated-memory-policy.github.io/) · [官方仓库](https://github.com/real-stanford/gated-memory-policy) 标注 CoRL 2026，出版终稿未另核。训练、仿真、部署和模型链接均可定位，依赖和权重可用性未实测。

**2 · 问题。** 同一幅图像有时足以选动作，有时需要先前推物体的速度及其最终位移。长窗给后者提供辨识条件，也给前者增加拟合示范时序的机会。GMP 把「当前是否需要历史」变成一个可离线标注的预测问题。架构为视觉运动 Diffusion Policy，无语言主干。

**3 · 架构。**

~~~text
当前图像 + 本体状态 ─→ 独立门网络 ─→ μ ──────────────┐
当前条件 + 带噪未来动作 ─→ DiT 块 ─→ 查询 Z ──┐       │
历史图像 → SigLIP2 + MAP ┐                     │       ↓
历史动作 → 加噪 + 投影  ─┴→ 滑窗 M → CrossAttn(Z,M) × μ + Z → DDIM → 连续动作
                             ↑                                      │
                             └── 缓存本次视觉特征及各去噪步的预测动作 ──┘
~~~

**4 · 表示。** 论文 §3.2 把每段 $h$ 个历史动作映射成 $h$ 个 token，段首图像经多头注意力池化（MAP）成为 1 个 token。按单视角、同段长计，$n$ 段给出 $M∈ℝ^{n(h+1)×d}$，动作部分 $Z∈ℝ^{h×d}$。实现还可含条件与扩散步 token。段内位置和段间时间分开编码。空间 patch 已池化，无可重新裁剪的原图。后续图像间接呈现结果，没有显式成功位、独立 verifier 或监督的物理状态差分。

**5 · 生命周期。** 缓存随推理滑动。读门 $μ=𝟙[σ(ϕ(I_t,P_t))>0.5]$ 控制 $Z'=Z+μ·\mathrm{CrossAttn}(Z,M,M)$。当读门关闭时仍可留下历史供后续读取。跨 trial 的关键在于前次交互仍在窗内。Iterative Pushing 把六次推方块操作编入**同一个** episode，每次重新摆放，摩擦系数保持不变，成功要求最后三次全部命中。模型没有维护跨独立任务的永久经验库。[图 7、§8.3](https://arxiv.org/html/2604.18933v2#S8)

**6 · 训练。** 以干净动作为目标，$L=\mathbb{E}\lVert A^0-\phi_\theta(A^k,I_t,P_t,k,M)\rVert_2^2$。论文在扩散步 $k$ 使用比未来动作干净一步的历史动作。校准阶段，训练子集分别拟合无记忆和全开模型，在留出集对每步采样，比较动作段误差。§8.7 描述有记忆每回合 500 批、无记忆 20,000 样本，经 20 步平滑后，若 $δ_{off}>10δ_{on}$ 标 1。二元交叉熵训练读门，然后冻结读门、在全量训练数据重训策略。这个留出集参与学习，不能当作最终测试集。§8.2 用同回合重叠片段重用视觉特征。Iterative Pushing 用 500 个启发式示范回合，含依赖真值摩擦的速度搜索。§8.9 给出该任务五阶段 H100 GPU 时依次为 1.2、6.7、6.4、1.3、31.2，合计 46.8 GPU 时。论文没有用未来任务回报训练读门。

**7 · 推理。** 测试用 DDIM，不更新参数。训练的加噪操作和上线后的带噪历史来源有区别。第 $k$ 次去噪读取过去各段相应步的**模型输出**。若动作被截断、低层执行器改变轨迹，所读内容不保证等于真实关节运动。历史视觉信息来自传感器，两者的对齐依赖控制时钟。§8.1 的长窗特例冻结视觉编码器、训练 500 个 Match Color 回合，6,000 帧和 6,000 动作时成功率 99.0 ± 1.0%，RTX 5090 八步去噪用 0.16 秒。这个数属于特例，不能当作一般闭环频率。

**8 · 结果。** [仿真推方块原图数据](https://github.com/gated-memory-policy/gated-memory-policy.github.io/blob/bc8d3f5d8f83ff77981804868c510e723538749b/assets/charts/cross_trial/pushing/success_rate.svg#L167-L182) 中 GMP 97%，长历史 PTP 32%，长历史 DP 28%。[真机抛物原图数据](https://github.com/gated-memory-policy/gated-memory-policy.github.io/blob/bc8d3f5d8f83ff77981804868c510e723538749b/assets/charts/cross_trial/casting/success_rate.svg#L125-L131) 中 GMP 95%，长历史 DP 20%，无历史 DP 5%，两种摩擦面各 10 回合，每回合 3 次且末两次都需成功。仿真按 §8.3 每个 checkpoint 100 回合、每个种子取最佳、3 种子报均值和标准差。图 12 和图 14 分别考察联合学门及历史噪声，§8.8 指出单一正则强度可导致门常开或常闭。

**9 · 判断。** 贡献在于用两个教师的误差差距校准历史需求，并验证同一物性下反复尝试的闭环收益。注意力峰值不能单独鉴定因果。作者在 §5 指出有限窗会丢远端线索。另一个影响量化归因的细节是 §8.3 给 GMP 240 步、给长历史基线 120 步，理由是更长会降低基线得分。因此整套方法的比较有意义，但 65 个百分点的差值同时包含可见历史、校准、噪声等因素。门控思想可迁移，跨去噪步的动作缓存依赖扩散接口。

**把三个基准分开读。** [§4、图 4–11、§8.3–8.5](https://arxiv.org/html/2604.18933v2#S4) 的任务不同，模型选择预算也不同。

|基准|任务、比较与解释|
|---|---|
|MemMimic|Match Color 和两种 Place Back 要回忆单次执行中的早期信息。Iterative Pushing、Flinging、Casting 需用相同潜在物性下的多次交互估计后续动作。摘要报告相对长窗基线平均提升 30.1%，未把这个汇总数解释成门本身的收益。Match Color、Iterative Pushing 中分别有 73%、58% 的时间关门，远端证据常只在少数决策点需要。|
|RoboMimic|Tool Hang 熟练示范、Transport 熟练/多人、Square 熟练/多人五组，按此顺序 GMP 约为 79/87/69/98/88%，无历史 DP 82/95/73/98/90%，长历史 DP 42/93/58/86/69%。[项目绘图源文件 L48–65](https://github.com/gated-memory-policy/gated-memory-policy.github.io/blob/bc8d3f5d8f83ff77981804868c510e723538749b/scripts/plot_robomimic.py#L48-L65) 注明这些值从图中读出。400 epochs，每 20 轮保存、每个检查点 100 回合取最佳。门控缓解个别任务的下降，Transport 熟练示范上仍低于两个 DP。|
|MIKASA-Robo|ShellGameTouch、InterceptMedium、RememberColor3/5/9 上，[官网图表](https://github.com/gated-memory-policy/gated-memory-policy.github.io/blob/bc8d3f5d8f83ff77981804868c510e723538749b/assets/charts/mikasa_benchmark.svg#L398-L465) 分别为 GMP 98/83/80/61/17%，MemoryVLA 88/24/44/30/20%。简单平均 67.8% 对 41.2%，差 26.6 个百分点，九色反而低 3 点。基线引自他文。GMP 每任务 250 条 PPO 示范，128² 输入，转成绝对关节目标，500 epochs、每 20 轮存档、每档 100 回合，还试选预测和执行跨度。附录明确说此类任务无门版也可表现良好。|

扩大窗口同时增加了示范中的偶然相关性和部署时可偏离示范的维度。历史动作训练时出自示范，部署时来自模型自身，偏差会随动作段被重新读入。作者的扩散加噪降低对过于干净的前缀的依赖，Always-On / Always-Off 留出误差则检验该时刻读历史能否减少动作误差。这个代理标签仍可能受两位教师各自欠拟合程度影响。作者未用在线未来回报标注最优开启时机。

### 源码核验 | GMP

检查提交 `c23bb40566a9eec2f90a570deb67ec71868e0820`，下列链接均固定该版本。[安装说明](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/README.md#L1-L21) 指向 Linux、NVIDIA 和 conda。各文件均位于 `imitation-learning-policies/`。[门的具体层次 L40–79](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/models/common/memory_gate.py#L40-L79) 是图像聚合向量和可选本体输入，三个隐层宽度依次为 $d_g,d_g/2,d_g/4$，每层 ReLU 和 dropout 0.05，最后映为标量再做 Sigmoid。

| 环节 | 可核对的具体路径与行为 |
|---|---|
| 数据和训练 | [MultiTrajDataset.__getitem__](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/datasets/multi_traj_dataset.py#L223-L250) 在同一 episode 采样多段并堆叠，标记越界片段。[train_memory_gate](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/scripts/train_memory_gate.py#L22-L54) 和 [train_policy.main](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/scripts/train_policy.py#L87-L103) 分别通过 Hydra 生成 workspace 后调用 train。[base_trainer.yaml](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/configs/workspace/trainer/base_trainer.yaml#L4-L15) 配 AdamW、$3×10^{-4}$、cosine、2,000 步 warmup，[门配置](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/configs/workspace/trainer/memory_gate_trainer.yaml#L18-L31) 覆盖为 $10^{-4}$、1,000 步、21 epochs。均是配置值，不能推定每张论文表都用默认值。|
| 标签差异 | [generate_gate_labels.py](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/scripts/generate_gate_labels.py#L99-L114) 的命令行默认池大小是 200 和 50,000，滑窗 5。参数口径也有「池大小」和「批数」之别。不能把默认命令当作 §8.7 数值的复现。|
| 门训练与读取 | [MemoryGate](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/models/common/memory_gate.py#L64-L109) 用 MLP、Sigmoid，支持 BCE 或 MSE。冻结路径可读入独立 checkpoint。[get_gate_value / compute_loss](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/models/common/memory_gate.py#L117-L187) 从图像特征和可选本体向量输出 [B]，先截低值，再由策略做二值判定。|
| 表示、注入与损失 | [MemoryTransformer](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/models/denoising_networks/memory_transformer.py#L425-L455) 投影并拼接为 [B,n,h+1,d] 的单图情形，叠加时间嵌入。[MemoryTransformerBlock.forward](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/models/denoising_networks/memory_transformer.py#L157-L188) 对历史注意力结果门控。[训练加噪](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/policies/history_denoising_policy.py#L617-L625) 使用调度器，[compute_loss](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/policies/history_denoising_policy.py#L799-L829) 计算动作 MSE 并可屏蔽错误片段。|
| 预测与清空 | [PolicyServer._load_ckpt](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/envs/policy_server.py#L160-L179) 加载整套权重、调用 eval 与 reset、载入归一化器。[predict_single_traj](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/policies/history_denoising_policy.py#L206-L225) 只在无梯度、二值门、batch 为 1、门关闭且不记录历史注意力的条件下跳过历史注意力计算。[按 episode_idx 读取](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/policies/history_denoising_policy.py#L284-L314)，[更新动作和图像队列](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/policies/history_denoising_policy.py#L339-L402)，[reset](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/imitation_learning/policies/history_denoising_policy.py#L877-L881) 清空字典。缓存的对象是视觉特征和动作。|
| 容易误读的入口 | [train_sim.sh](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/shell_scripts/train_sim.sh#L23-L24) 示例默认启用无门的 memory transformer，[gated 分支](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/imitation-learning-policies/shell_scripts/train_sim.sh#L143-L145) 才传门 checkpoint。即使一条训练命令能跑通，也不能由此断定训练了论文主模型。|

<a id="mem"></a>

## 2. MEM | 让语义进度与最近运动各保留合适的细节

**1 · 版本与实现。** [MEM: Multi-Scale Embodied Memory for Vision Language Action Models](https://arxiv.org/abs/2603.03596)，Marcel Torne、Karl Pertsch、Homer Walke、Kyle Vedder、Suraj Nair、Brian Ichter、Allen Z. Ren、Haohuan Wang、Jiaming Tang、Kyle Stachowicz、Karan Dhabalia、Michael Equi、Quan Vuong、Jost Tobias Springenberg、Sergey Levine、Chelsea Finn、Danny Driess。Physical Intelligence、Stanford、UC Berkeley、MIT。2026-03-04 v1，取 [03-08 v2 PDF，§III–V、附录 B/C](https://arxiv.org/pdf/2603.03596v2)。[官方说明](https://www.pi.website/research/memory)。未确认正式出版版本或可复现该工作的官方仓库。下列图号依 PDF，HTML 图号有偏移。

**2 · 问题。** 判断洗过哪些餐具需要长期进度，分辨洗刷时间或抓空时的高度需要近期运动。统一保存全部历史会让低层控制每次都承担长序列代价。

**3 · 架构。**

~~~text
目标 g + 过去摘要 m_t + 观测 → 高层语言策略 → 下一子任务 ℓ、更新摘要 m' ↺
                                                ↓ ℓ
多视角短窗 → 时空分离 ViT → 当前时刻 patch ─┐
本体短窗 → 逐状态线性投影 ────────────────────┴→ Gemma3-4B → FAST 训练头
                                                        └→ 860M flow expert → 动作段
~~~

**4 · 表示。** 用 $K$ 表示输入帧总数、$n$ 表示每帧 patch 数。每视角 $[K,n,d]→[n,d]$，另有 $K$ 个本体 token。ViT 每隔 4 层引入同一 patch 索引上的因果时间注意力，帧内仍做双向空间注意力，固定正弦时间编码满足 $e(0)=0$。复用预训练投影，新增注意力模式本身不加参数。联合时空注意力代价 $O(K²n²)$ 降为 $O(Kn²+nK²)$。上层丢弃旧时刻 patch 后，主干只能读到已融入当前表征的历史。原图仍可存在输入窗内，较远的历史只剩文本，缺少可逐帧回溯的长期动作序列。[§III-C、附录 C](https://arxiv.org/html/2603.03596v2)

**5 · 生命周期。** §III-A 的分解可写成 $π_{HL}(ℓ',m'|o_t,m_t,g)·π_{LL}(a_{t:t+H}|o_{t-K+1:t},ℓ',g)$。§III-B 对高层另写了短窗观测。两处都把摘要更新交给高层，以子任务连接低层。离线用子任务序列和成败标志提示 LLM，生成保留未来所需信息的摘要转移。执行时高层读取自身旧摘要并预测下一版。抓取失败可以不改「已完成」进度，低层依然能从近期视频看出抓空。论文没有把线上结果验证器列为独立模块。

**6 · 训练。** π₀.₆-MEM 从 Gemma3-4B 初始化，预训练混合遥操、策略轨迹、人类纠正、图文及视频语言任务。最多 4 路相机，448² 像素，每秒采一帧，预训练 5 帧过去加当前，后训练最长设为 18 帧、覆盖 54 秒。高层拟合子任务与摘要，动作训练同时使用 FAST 离散预测和 860M flow matching 专家，阻断专家到 VLM 的梯度。抓筷子和开冰箱保留失败上下文并监督纠正策略。无跨任务效用 RL 目标的证据。训练代价、各损失系数及精确参数冻结范围未核实。

**7 · 推理。** 逐步重写语言摘要，低层从视频窗生成连续动作，真机用训练或推理阶段的 real-time chunking 异步执行。[PDF 图 3](https://arxiv.org/pdf/2603.03596v2#page=4) 在单 H100、4 路输入上比较延迟，按图估读，约 20 帧时视频编码器路线接近 0.2 秒，逐帧编码再送主干约 2 秒。在所读材料中无法核实 KV 复用、重置 API、摘要初始串、线上尾延迟。§V 将跨回合持续学习列为后续问题。

**8 · 结果。** [PDF 图 6、7](https://arxiv.org/pdf/2603.03596v2#page=6) 报均值与标准误，每策略每任务或食谱 10 次。42 种食谱训练，取其中 5 种在新厨房和物体上评测。按图 6 估读，食谱准备和厨房清洁的平均**进度**约 90%，无记忆 π₀.₆ 约 30%，仅文本约 75%。任务进度按取对物品或完成子任务计分。图 7 中开冰箱的**成功率**由无记忆约 10% 提高至约 90%，需至多 4 次抓握打开。二者都在纠正数据上微调。§IV-C 另在同主干上比较平均池化、仅本体和只做后训练的视频方案，此组分析关闭了长程语言记忆。

**9 · 判断。** 同骨干和纠正数据下的对比支持利用短期历史改变再抓策略。按作者 §IV-A 的解释，简单拼接指令会放大部署时重复失败与示范一次成功之间的偏移。摘要能丢掉冗余，也可能丢弃下一次需要的反例。食谱评测支持新环境里的熟悉流程，不覆盖全新任务程序。时空注意力可在视觉编码器层迁移。专家梯度隔离、FAST 辅助目标和子任务接口不能直接用来推断同一因果流中推理与动作 token 的行为。

**15 分钟指完整任务。** [作者稿图 4、§III–IV](https://www.pi.website/download/Mem.pdf) 将完整备餐、厨房清洁等长流程与局部动作分开。低层的短窗能判断一次失败具体发生在哪里，却无法单凭眼前的台面知道几分钟前已收好哪些东西。高层语言摘要能跨越多个短窗保存这类已完成事实，但若只记“抓取失败”，无法区分夹得太高和向侧面滑脱。长任务持续时间不能换算为视频编码器的历史覆盖长度。

### 实现参照 | EventVLA 仓库中的 MEM 式视频编码器

这是同名机制的第三方变体，不能当成 Physical Intelligence 的 π₀.₆-MEM 源码或其真机结果的复现。所读提交是下节的 EventVLA `a4e02f741f78ab01eb76f6a0bc6685f72f60ed24`。

- [Pi05MEM.__init__](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/Pi05MEM.py#L32-L58) 在 π₀.₅ 的 PaliGemma 视觉塔上安装 `Pi05MemVisionTower`，默认 4 帧、步距 10、每 4 层加时间注意力，历史状态 token 默认关闭。开启时 [embed_prefix](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/Pi05MEM.py#L197-L233) 将 [B,T,状态维] 的投影接在图像 token 后、语言前。
- [TemporalPositionEncoding](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/modules/vlm/pi05_mem_video_encoder.py#L13-L42) 的正弦表末行显式清零。[causal_temporal_attention](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/modules/vlm/pi05_mem_video_encoder.py#L45-L85) 把 [B,T,N,D] 转成 [B×N,T,D]，复用空间注意力的 Q/K/V 和输出投影，开启因果掩码，转回后残差相加。
- [Pi05MemVisionTower.forward](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/modules/vlm/pi05_mem_video_encoder.py#L149-L209) 单帧走原视觉塔。多帧时先做空间层，再在指定层后做时间注意力，末端只取最新帧的 [B,N,D]。这条代码路径可解释主干 token 数如何保持不变。它不能核实原论文的高层摘要写入、联合训练或专家梯度隔离。

<a id="eventvla"></a>

## 3. EventVLA | 先预测可能出现证据的时刻，再等待相机

**1 · 版本与实现。** [EventVLA: Event-Driven Visual Evidence Memory for Long-Horizon Vision-Language-Action Policies](https://arxiv.org/abs/2606.20092)，Ganlin Yang、Zhangzheng Tu、Yuqiang Yang、Sitong Mao、Junyi Dong、Tianxing Chen、Jiaqi Peng、Jing Xiong、Jiafei Cao、Jifeng Dai、Wengang Zhou、Yao Mu、Tai Wang。中国科大、上海人工智能实验室、上海交大、大连理工、华为、港大、清华、北大。[项目](https://ganlin-yang.github.io/EventVLA.github.io/) · [仓库](https://github.com/Sage-PhysicalAI/EventVLA)。2026-06-18 v1、06-29 v2、09-29 [v3，本文依据 §3–6、附录 A–C](https://arxiv.org/html/2606.20092v3)。作者 README 报告 CoRL 2026 接收，未核实会录版本。另一篇 [EventVLA: Where Actions Meet the World](https://arxiv.org/abs/2612.29910) 研究夹爪事件辅助空间监督，名称相同、机制不同，此处不计入。

**2 · 问题。** 夹爪打开遮挡物又合上，中间露出的颜色可能只在一个预测动作段内可见。只在每段开头判断是否写入，甚至采不到这个事件。Keyframe Evidence Memory（KEM）把「何时采集」和「采到什么」分开。

**3 · 架构。**

~~~text
初始 + 近帧 + 当前图像 ───┐
有限关键帧队列 ──────────┼→ Qwen3-VL + 动作查询 → [H,d] ┬→ 残差 MLP → [H,14]
指令 ────────────────────┘                             └→ KEM → [H] 概率
      ↑                                                      ↓
      └───── 实际到达计划时刻才存主视角图像 ← 客户端 ← 峰值、冷却、挂起事件
~~~

这是仿真分支。真机用 π₀.₅，不能把上图的 Qwen 动作头外推到真机。

**4 · 表示。** 论文公式 1–4 的记忆为锚帧集合和事件集合。仿真锚点为 0、$t-30$、$t-15$，连同当前帧输入。事件来自过去实际采得的图像，保留视觉空间结构，客户端记录视角、时间和置信度，不存整条轨迹或动作结果标签。$p=σ(\mathrm{MLP}(Z))∈[0,1]^H$，$Z∈ℝ^{H×d}$ 源于动作查询。预测哪一帧值得保留，未显式预测物体下一状态。论文所谓「因果效用」的直接监督是时间标签，没有反事实未来收益标签。

**5 · 生命周期。** 论文附录 A 对达到 0.55 阈值的峰做一维非极大值抑制（NMS），半径 8，写入冷却 10 步，最多保留 5 帧，超出后先进先出。命中时保存可重编码图像。下一次推理把选中帧送回视觉编码器并由自注意力读取。无需近邻检索或独立视觉记忆网络。线上精确触发、容量与部署端的差异见下表。

**6 · 训练。** RoboTwin-MeM 8 个任务，附录表 5 各列 50 个 episode，任务平均长度 430–1,544 步。附录 A.3 以每任务 2–3 条人工标注训练示范为提示，由 Qwen3-VL-235B-A22B-Instruct-FP8 标注其余训练视频（8 张 A800 用于标注）。训练和评测布局与指令独立随机，评测不传标签或事件个数。令 $u_i$ 为偏移 $i$ 到最近标注事件的距离，$u_i≤R$ 时 $y_i=(1+\cos(πu_i/R))/2$，否则 0。论文式 6–7 写作 $L=L_{act}+0.1·H^{-1}∑_i\mathrm{BCE}(p_i,y_i)$，由全教师记忆线性退火到预测记忆。离线看完整视频可产生未来标签，控制时仍须严格按观测时间截断。

| 论文配置（附录 B，表 6–8） | 主干和输入 | 优化与动作 | 记忆 |
|---|---|---|---|
| RMBench | Qwen3-VL-4B-Instruct，224² | OFT，50×14，AdamW 80k 步，主干/头 $10^{-5}/10^{-4}$，每卡 4 | 主结果仅锚帧 |
| RoboTwin-MeM | 同上 | 端到端同训练预算，KEM 头 $10^{-4}$ | 锚帧及 KEM |
| 真机 ARX ACONE | PaliGemma / π₀.₅，224² | 50×32，AdamW 60k 步，全局 batch 32，2k 预热，$5×10^{-5}$ 余弦降到 $5×10^{-6}$，bf16 | 0、$t-60$、$t-40$、$t-20$ 及 KEM |

**7 · 推理。** 仿真评测按段构造图像和动作查询，无测试时优化。论文表 11 的单 A100、batch 1 真机模型推理为 0.42 秒/段，约 7 GB。πMEM 为 1.08 秒/段，MemER 为 1.43 秒/段，二者约 24 GB。计时覆盖生成动作段所需模型组件，不能据此判断端到端传输与电机响应。重置的实际调用见下面的客户端代码。

**8 · 结果。** 数字为闭环成功率（%）。[正文表 1、2、4 与附录表 10](https://arxiv.org/html/2606.20092v3#S5) 提供了比摘要均值更有辨识力的对照。

| 条件 | 仅锚帧 VA | 仅 KEM | VA + KEM | Oracle 帧 | 可比较的其他结果 |
|---|---:|---:|---:|---:|---|
| RMBench | 67.8 | 30.3 | 66.7 | 67.4 | Mem-0 42.0，MemoryVLA（QwenOFT）41.7 |
| RoboTwin-MeM | 18.0 | 50.7 | 75.2 | 76.3 | 同容量视觉变化 44.6，定期 34.2，反应式 28.9 |
| RoboMME | 16.4 | 28.3 | 32.1 | 40.5 | 表 4 所列消融协议，不能与其他执行器的总分直接排名 |
| 真机 | 25.0 | 53.6 | 78.8 | 81.8 | 表 11 中 πMEM 37.5、MemER 32.3 |

真机主结果 4 任务各 20 次，分别 90%、90%、60%、75%。表 4 的受控消融按作者说明另涉及多个配置和种子。RoboTwin-MeM 固定动作预测 50 步，把事件前瞻从 1 步增至 50 步，28.2% 升至 75.2%。移除 NMS 为 53.4%，容量减到 2 为 32.0%，硬标签为 48.8%。这些差异均为论文点估计。

**9 · 判断。** 同预算比较支持在必须记住中途揭示信息的任务中前瞻采集。RMBench 多加 KEM 反而低 1.1 个百分点，现有结果不足以断定该小差异稳定。作者 §6 指出高事件密度导致早期证据被挤出、未评估对未见任务的迁移。帧调度能迁移至多种动作接口，前提是能在预测段中途获得与偏移对齐的观测。即便保留原图，事件漏检也无法事后恢复。对一个潜在记忆库实现的 24.9% 消融，不足以证明所有潜在表征劣于原图。

### 源码核验 | EventVLA

检查提交 `a4e02f741f78ab01eb76f6a0bc6685f72f60ed24`。[发布清单](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/README.md#L19-L23) 列出仿真训练/评测，真机推理和微调模型未勾选。[安装](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/README.md#L88-L121) 分开模型与仿真环境。[RMBench 评测](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/README.md#L261-L294) 指定 `raw_anchors_only`。下列路径对应 RoboTwin-Mem 样例，仓库名中的 Mem 和论文 MeM 指同一套代码。

| 追踪位置 | 静态可确认的行为 |
|---|---|
| 跨 batch 的先后关系 | [数据配置](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/train_files/eventvla_robotwin_mem.yaml#L97-L111) 启用顺序采样且步距 50。[SequentialEpisodeBatchSampler](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/dataloader/sequence_sampler.py#L391-L422) 把完整轨迹分到稳定的 batch 槽。[_build_sparse_anchors](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/dataloader/sequence_sampler.py#L117-L154) 以 0、随机第二个采样点和后续固定步距构造训练时刻。它约束哪一时刻做预测，与每个时刻观察哪些历史图像是两层选择。|
| 时间与位置 | [Qwen3-VL 分派](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/modules/vlm/__init__.py#L10-L14) 进入 [_QWen3_VL_Interface](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/modules/vlm/QWen3.py#L64-L121)。开启图像角色文本时，根据元数据在组间插入普通锚图和历史事件图的类型提示，再走处理器的对话模板。该函数没有把 source_timestep 数值作为物理时间位置编码传给模型。[_forward_qwen_without_memory](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L562-L570) 虽名称含 without_memory，前向时图像已由上游组装。未核实由主干缓存跨步历史 KV。|
| 数据防前视 | [LeRobotMixtureDataset._build_chunk_keyframe_supervision](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/dataloader/gr00t_lerobot/datasets.py#L2357-L2400) 用 `step + [0,…,H−1]` 构造未来标签，最小未来偏移默认 1。[_build_visible_keyframe_image_memory](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/dataloader/gr00t_lerobot/datasets.py#L2560-L2589) 教师图像仅从当前或更早时刻取，最近优先截断。这只核实了该支路的时间边界，未验证整条数据管线无泄漏。|
| 输入如何进主干 | [EventVLA.forward](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1089-L1142) 把事件图追加在锚帧列表后，再建 Qwen 输入，列表并非全局时间重排。[_build_vla_prompts](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1501-L1506) 在指令后重复占位符，[_gather_action_token_embeddings](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1926-L1959) 取最后 H 个匹配位置并恢复位置顺序，[B,L,d]→[B,H,d]。|
| 动作头是什么 | 虽然 [YAML](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/train_files/eventvla_robotwin_mem.yaml#L11-L30) 留有 `DiT-B`，[实际导入与构造](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L28-L58) 指向 [get_action_model → L1RegressionActionHead](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/modules/action_model/MLP_ActionHeader.py#L57-L111)。逐查询用两块残差 MLP 回归 [B,H,14]，占位符不代表自回归生成的动作码。|
| 监督及参数更新 | [KEM](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L299-L309) 使用 LayerNorm、两层 Linear、GELU。[逐步打分](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1154-L1168) 和 [_compute_keyframe_loss](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1525-L1552) 对有标注样本做带正类权重的 logits BCE。[动作 L1 加权求和](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1244-L1251) 后 [VLATrainer](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/training/train_eventvla.py#L832-L849) 对 total_loss 反传，[main](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/training/train_eventvla.py#L942-L965) 组装训练数据和模型。|
| 检查点与在线状态 | [模型服务](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/deployment/model_server/server_policy.py#L13-L39) 通过 [baseframework.from_pretrained](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/base_framework.py#L83-L151) 读取配置、统计和权重，筛键后非严格加载。[predict_action](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1356-L1374) 在仅请求更新时明确指向评测接口存图。[ModelClient.reset](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/eval_files/model2robotwin_mem_interface.py#L267-L295) 清空图像、待写事件、动作并请求服务端重置，若远端调用失败只记录警告。|
| 峰值与写入 | [_select_chunk_event_candidates](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1603-L1649) 按置信度排序并压制近邻。[_select_inference_chunk_event](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1731-L1773) 每个槽遇首个可接受候选就退出。[客户端挂起、更新及到时写入](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/eval_files/model2robotwin_mem_interface.py#L675-L771) 要求相对步数恰好命中。开启提交后重规划时，返回条件还限定已提交次数小于 4。[_commit_keyframe_image_memory](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/eval_files/model2robotwin_mem_interface.py#L541-L577) 缩放主视角图，写时间、视角和置信度，同步重复替换，超限取队尾。|

**论文和发布配置不完全一致。** [表 7](https://arxiv.org/html/2606.20092v3) 给出 80k 步、λ=0.1、窗口半径 8、冷却 10、容量 5。[README](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/README.md#L385-L396) 写 100k 步和 4 帧。[基础 YAML](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/train_files/eventvla_robotwin_mem.yaml#L48-L78) 给出 4 帧、NMS 和冷却均为 20。[批训练入口默认值](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/train_files/run_eventvla_train_batch.sh#L35-L58) 则取 100k 步和 5 帧，[命令覆盖项](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/examples/RoboTwin-Mem/train_files/run_eventvla_train_batch.sh#L122-L162) 取 λ=1、正类权重 7、二值判别 0.5、提交阈值 0.55，教师比例在 10k 步预热后用 30k 步退火，见 [调度公式](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/EventVLA/eventvla/model/framework/EventVLA.py#L1801-L1819)。由此可以确认框架实现了写入机制，无法选定哪套配置生成了论文分数。仓库提交早于 v3，不把版本差异直接归为实现错误。

<a id="evomem"></a>

## 4. EvoMem-VLA | 让观测变化与其对应状态同时可读

**1 · 版本与实现。** [EvoMem-VLA: State-Evolution Memory for Long-Horizon Robot Manipulation](https://arxiv.org/abs/2610.05418)。Yuheng Na、Zhide Zhong、Junjie He、Junfeng Li、Haodong Yan、Jiaan Wang、Jiaguan Zhu、Yangyang Zheng、Tianyu Huang、Haoang Li。西安交大、港科大（广州）、香港中文大学、Xbotics Embodied AI Community。2026-10-04 [v1，§3–4、附录 A–C](https://arxiv.org/html/2610.05418v1)，预印本。[项目页](https://yuhengna.github.io/EvoMem-VLA/) 链至 [官方仓库](https://github.com/YuhengNa/EvoMem-VLA-Code)，提交 `429ee91b0879f4554155ed4ee4a966d1c677118d` 仅见 `.gitignore` 和 [README](https://github.com/YuhengNa/EvoMem-VLA-Code/blob/429ee91b0879f4554155ed4ee4a966d1c677118d/README.md#L5-L13)，作者姓名有拼写差异，此处从 arXiv 和项目页。论文 Reproducibility statement 提到匿名附件，不足以认定公开 GitHub 已发布实现。以下仅为论文层面的核对。

**2 · 问题。** 两次举杯后杯子可能回到相同姿态。给定当前杯子图像，动作进度仍不确定。作者假设保留与观测对应的有向变化能补足这一信息。

**3 · 架构。**

~~~text
同相机有序帧对 → 冻结 DINOv3 → Delta Tokenizer → 投影 d
                                                   ↓
初始帧 + [d, 近期目标帧] + [d, 事件帧] → 共享 VLM ← 指令及可选子任务历史
             ↑                                ├→ 按配置先生成子任务，再回填
             └── 关键时刻到达后入库 ← 关键帧头 ← 动作查询 → MLP → 连续动作段
~~~

**4 · 表示。** $z_{u→v}=g_Δ(ϕ(I_u),ϕ(I_v);q)$，每对得到一个 768 维 token。解码器按 $\hat f_v=h_Δ(f_u,z_{u→v})$ 重建目标特征，训练最小化逐 patch 和特征维平均的 log-cosh 误差。这里源帧为已知条件，token 可编码与该源帧相关的变化，但没有把 $a_u$ 作为显式输入，不能据此识别动作的因果效应。单视角事件只增加一个变化 token。若有 $C$ 路相机和 $m$ 个事件，除 RGB token 外新增 $3C+m$ 个变化 token。相机对应、时间次序、视觉位置可用，没有实证表明 token 自带度量空间坐标。

**5 · 生命周期。** [公式 3–5、附录 A.4](https://arxiv.org/html/2610.05418v1#S3) 将初始帧置首。最近三组变化按 $(t−45,t−30),(t−30,t−15),(t−15,t)$ 生成，负索引取 0。每组变化置于其目标图像之前，仅用于生成变化的源帧不另作历史 RGB 输入。事件头从动作查询输出 $H$ 个概率，在合格偏移中调度最高分，到点采图并与前 15 步的主视图配对，按时间追加，超出容量淘汰最早项。新 episode 清空视觉库和子任务历史。

**6 · 训练。** 仿真先基于 DeltaTok 在每个基准示范内适配分词器。冻结 DINOv3 ViT-B/16，256² 输入，编解码各 12 层，8 卡全局 batch 128，学习率 $10^{-4}$。第二阶段冻结分词器并丢弃重建头，更新 VLM、投影、动作头及启用的事件头。动作段平均 L1，加 0.005 倍子任务文本 CE 和启用时 1 倍关键帧 BCE（正类权重 7）。仅目标文本位置计语言损失，直接路线无语言项。仿真 Qwen3-VL-4B-Instruct，各基准单独多任务训练，8 卡全局 batch 32，AdamW 80k 步，主干 $10^{-5}$、动作头 $10^{-4}$，预热 5k 步后余弦，seed 42。前一阶段成本另计。[附录表 4–6](https://arxiv.org/html/2610.05418v1#A1)

| 配置 | 动作与语义条件 | 事件库与数据 |
|---|---|---|
| RMBench | 50×14，5 个 M(1) 任务直接回归，4 个 M(n) 用子任务 | **关闭**，只保留初始、近期图像及三个相机的 9 个变化 token |
| RoboMME | 20×8，16 个任务均用子任务 | 最多 16 项，阈值 0.55，原有子目标及边界作监督 |
| 真机 | 预测 30 步执行 16 步，按机型微调全 VLA，VLAct 初始化，使用未适配的冻结 DeltaTok | 5 帧。两平台各 4 任务，每任务每平台 50 示范。AdamW 60k，batch 32，2k 预热，$5×10^{-5}$ 降至 $5×10^{-6}$ |

**7 · 推理。** 任务配置指定直接或子任务路线，不能解读为模型学会按难度自己切换。后者第一遍先用语言头生成子任务，第二遍再加入该文本，通过动作查询及连续头预测动作。子任务训练用标注、部署用生成结果，产生偏移。无在线参数更新证据。两次前向和额外 DINOv3 的延迟、是否重用 KV，在公开实现中未能核验。

**8 · 结果。** [表 1–3、图 3](https://arxiv.org/html/2610.05418v1#S4) 仿真每任务 100 回合。RMBench 80.7%，引述的 EventVLA 锚帧版 67.8%。RoboMME 82.0%，引述 FrameSamp (Modul) 44.5%，后者保留原协议，每任务 50 回合并跨 3 种子和 3 检查点汇总。真机每任务每平台 10 回合，Franka 与 AgileX 合计 80 回合，平均 83.8%，πMEM 30.0%，π₀.₅ 5.0%。附录 B.3 说明仿真基线引自先前工作，真机基线在相同示范上微调。未核实训练种子间显著性。

**9 · 判断。** 更有辨识力的是[表 3 与附录 C.1](https://arxiv.org/html/2610.05418v1) 所示的受控比较。在关闭事件库的 RMBench，两个模块都去掉为 44.3%，只加子任务为 52.3%，只加变化为 61.3%，两项都有为 80.7%。把有向变化替换成特征直接相减为 47.1%。据此计算，加入变化在有、无子任务时的增益分别为 28.4 和 17.0 个百分点，交互差 11.4 个百分点。这是描述性差分，缺少重复训练方差。M(1) 原本就走直接路线，模型移除子任务路线后该组仍为 84.0%，符合固定路由安排。图 4 的复按按钮是一个失败个例。严格的支持范围是「在这一视觉上下文和训练协议内，学习到的有向特征有用」。它尚未证明预测未来世界、识别动作结果、跨回合积累经验三种更强能力。

<a id="reflexmem"></a>

## 5. ReflexMem | 只有证据足够才把「已执行」改成「已完成」

**1 · 版本与实现。** [ReflexMem: Fast, Verified Memory for Agentic Vision-Language-Action Policies](https://arxiv.org/abs/2611.38435)，Jike Zhong、Yuxiang Lai、Ke Wang、Ming Li、Qianzhong Chen、Xi Xiao、Ethan Y. Don、Arpita Chowdhury、Shao-Yuan Lo、Konstantinos Psounis、Zheda Mai。USC、Emory、Stanford、University of Florida、University of Alabama at Birmingham、Boston University、台湾大学、Ohio State。2026-11-28 [v1，§3–5、附录 A–D、F–G](https://arxiv.org/html/2611.38435v1)。预印本。未确认独立主页或作者公开实现，同名搜索结果未作证据。

**2 · 问题。** 两个时钟控制信息损失。写入太慢可能漏掉灯闪，进度更新太早会把失败压成成功。前者取决于感知频率，后者取决于何时、由谁验证完成。

**3 · 架构。**

~~~text
相机、关节 → CPU 感知程序 → 环境事件 ─────────────────────┐
                     └→ 机器人事件 → 视觉验证或关节轨迹 → 显式状态 s
                                     拒绝时继续等待         ↓ 状态改变或超预算
新观测 ← 控制执行 ← π₀.₅ 或专用运动程序 ← 子目标/图像标记 ← 模板或 Qwen3-VL
~~~

**4 · 表示。** 记录有计数、物体与位置的绑定、指令游标、带时间戳的已确认事件日志。空间目标可渲染为框或轮廓。未确认的操作可标为尝试。动作反馈保存在任务事实层，不以完整原始轨迹做后续检索。RoboMME 的独立视觉验证器看子目标起点及过去 3 个段边界，前视和腕视各一帧，合计 [8,5,160,160]，5 通道为 RGB 和两张目标热图，腕视热图留空。ResNet-18 输出 8 个视觉 token，加相机和时间嵌入，与机器人状态、任务、动词、耗时等 token 一同进入两层 Transformer。

**5 · 生命周期。** [§3.2，式 5–6](https://arxiv.org/html/2611.38435v1#S3) 用上下双阈值抑制信号抖动。外生事件由检测器直接提交。机器人事件只有当 $v_t≥τ_v$ 才执行 $s_t=s_{t-1}⊕e$，否则维持旧状态，在下个动作段边界重新判定。RMBench 和真机的部分事件按实测运动判断，例如腕部翻转后回到静区。读端在状态变化或超出预算时才从记录生成下一子目标。作者称其为 subgoal writer，它在记忆生命周期中承担**读状态、写提示**的职责。

**6 · 训练。** [附录 C、D、F](https://arxiv.org/html/2611.38435v1) 的设置须分开读。

- RoboMME 直接使用发布的子目标条件 π₀.₅。用训练场景上 4,640 次执行得到 91,348 次段边界检查，其中 12,227 次正例，场景 966/244 划分训练和验证。12.4M 验证器以模拟器完成信号做 BCE，加 0.3 倍持物颜色辅助 CE，任务均衡且采样正负比 1∶4。AdamW，主干 $10^{-4}$、头 $3×10^{-4}$，bf16，12 epochs，单模型 0.4 GPU 时。留出场景上精确率 97.3%、召回率 95.2%，过早提交不超过子目标段数的 2%。
- 8 个任务用 Qwen3-VL-4B 的低秩适配器训练一轮，输入指令、事实、日志和当前帧，输出带目标的子任务。另 8 个用模板。感知程序按任务配置。这个读写体系不与执行器共享一套可训练参数。
- RMBench 只用 M(1) 五任务，在 2,018 条示范上联合微调执行器，配模板、提示和图像标记，记忆层无训练。真机双箱回忆 70 条示范微调执行器 2,000 步，舀豆 89 条、6,000 步。两者也用模板。不能把视觉验证器的训练细节套给真机。

**7 · 推理。** 真机双臂 YAM 状态、动作各 14 维，30 Hz，每段 30 步，RTX 4090 约 90 ms 预测一次。双箱任务每次重启进程。感知程序每帧运行，RoboMME 每 2–8 步、RMBench 每 10 个动作运行。论文的 0.16 ms 是离线回放舀豆检测器的单帧代价。RoboMME 用 A100 时，附录表 9 报程序每观测中位 9.3 ms、在线验证每段 7.1 ms、VLM 每次 0.52 秒，计入所有调用的每决策均值是 195 ms，纯 π₀.₅ 为 87 ms。未查到直接改写底层 KV 或在线训练的证据。

**三个时钟。** [§4、图 7、附录 D、G](https://arxiv.org/html/2611.38435v1#S4) 分别测了采样、确认和读取。真机 CPU 每秒检查 30 帧，别把采样率当成状态每秒改变 30 次。灯闪计数在 89 条示范降采样回放中，到 6 Hz 仍能恢复，约每 0.5 秒取一帧时只剩 29%，每秒一帧为 8.6%。RoboMME 常态每 5 个仿真步查一次，StopCube 每 2 步，条件视频每 8 帧取一次。将其降为每动作块一次和每两块一次，在同一子集上成功数从 448/480 降至 381/480、264/480。反方向的干预是在用 VLM 的 8 项任务中固定感知、让读端每块都请求新提示，调用从 4.6 次/回合升至 29.2 次，成功从 365/400 降至 290/400。较密的感知有助于捕获事件，频繁重写子目标却可能干扰正在执行的动作。真机用模板，读端没有上述 0.52 秒的 VLM 开销。

**8 · 结果。** [表 1、2、附表 4、6、8](https://arxiv.org/html/2611.38435v1#S4) 给出了控制条件不同的四组结果。

| 评测 | 作者结果 | 读法 |
|---|---|---|
| RoboMME，全部子目标用发布策略执行 | 800 回合下，首段后提交 94、按中位时长提交 376、视觉验证 647、模拟器完成信号 651 | 同执行器对比有助于归因。验证与定时共同成功 366，仅验证成功 281，仅定时成功 10 |
| RoboMME，允许专用例程 | 743/800（92.9%），原配置重复 739/800。文献 SimpleMemVLA 88.3% | 9 项可用运动例程，4 项的 77–93% 动作段由程序发出，InsertPeg 完全由程序执行。全部由策略执行时只有 647/800（80.9%） |
| RMBench M(1) | 固定种子上 44/50 对删除记忆的 13/50，另 500 回合 87.4%。SimpleMemVLA 已报 91.6% | 只涵盖 5 项单事实任务。不能当成 9 项总成绩 |
| 两项真机 | 双箱 30/30，与 MemER 持平。舀豆 30/30，对 π₀.₅ + 子任务史 15/30，MemER 12/30 | 相同示范、同会话评测，任务与分布范围窄 |

8 个 VLM 子目标任务中，每段重写发生平均 29.2 次，成功 290/400。状态触发平均 4.6 次，成功 365/400。附录 D 描述的失败机制是旧动作尚未完成，读端已在相邻动词间反复切换。另据 §4.4，降至每秒取 1 帧时，舀豆演示的闪灯次数恢复率只有 8.6%，这是回放诊断。

**9 · 判断。** 最有力的比较是相同执行器下换提交条件，尤其有配对成败计数。总分增长还包含执行器改变。作者 §5 明示每任务配置，尚未做到运行时配置。真机上腕部走完轨迹可以确认一次翻转，却不能保证豆子落在目标内，因此迁移「命令不能当结果」这一原则时，必须连同证据能证明的事件粒度一起理解。任务专属阈值和动作例程不能自动迁移成任意指令下的成功检测器。

<a id="skim"></a>

## 6. SKIM | 从保留的历史里挑选下一次请求需要的记录

**1 · 版本与实现。** [Selection, Not Compression: Adaptive Context Management for Embodied Agents in Long-Horizon Manipulation](https://arxiv.org/abs/2612.39037)，Jiaji Rao、Shengbang Liu、Yixian Zhang、Xinyu Shi、Chang Ge、Yuyang Yan、Yufan Chen、Zhilong Wan、Wenbo Li、Wenhao Tang、Yang Zhao、Gongyue Teng、Feng Gao、Ziyu Xiong、Guanghui Ren、Maoqing Yao、Yu Wang、Wenbo Ding、Chao Yu。清华、AGIBOT、浙大、中山大学、北大、上海交大、Striding AI。2026-12-23 [v1，§III–V 和附录 A–C](https://arxiv.org/html/2612.39037v1)，预印本。论文给出的[项目页](https://rpent-skim.github.io/)未能直接读取，转查[该站 index.html 第 456–462 行](https://github.com/Rpent-SKIM/rpent-skim.github.io/blob/780b7133b43a4e0ad97b2bba4ebf19806b0ea9fd/index.html#L456-L462)，代码按钮标为待发布。网页源码不计模型实现。

**2 · 问题。** 固定目标、当前图像已反映大部分物理状态时，代理把所有相机图和工具输出反复发给模型会放大请求成本。SKIM 将选择记录和压缩其语义内容分开，同时要求工具调用仍能配对。评测覆盖 Harness-VLA 调用策略、GPT as Policy 作为策略、PyRUA 产出执行代码三种接口。

**3 · 架构。**

~~~text
外部记录 H = 图像 I / 文本计划 T / 动作反馈 A / 既有经验 M
             ↓ 各通道独立评分 ← 规则阈值或 SAC actor 输出的阈值
      最小累计权重覆盖子集 → 保留时间和调用关系、去冗余字段
             ↓
静态提示 + M + 选中历史 + 当前观测与即时失败 → 冻结代理 → 工具/策略/代码
      ↑                                  执行反馈追加到 H ─────────┘
~~~

**4 · 表示。** [式 1 和附录 A](https://arxiv.org/html/2612.39037v1#S3) 中，$w_I=(R_I+V_I)/2$，$w_T=(R_T+E_T+R_TV_T)/3$，$w_A=(Δ+E_A)/2$，$w_M=R_M$。$R$ 用 384 维多语 MiniLM 计算文本相关性，图像对应的是其关联命令。$V_I$ 用同相机早先帧的 64 位差异哈希最小归一化汉明距离。$Δ$ 汇总指令、状态字段、末端姿态变化，$E_A$ 指示失败、结果改变等。这里只利用可用字段，没用动作预测图像变化。评分特征很小，但保留的原始记录本身可以很大。

**5 · 生命周期。** 每路按分数降序选最小的 $k$，使前 $k$ 项权重之和至少覆盖总权重的 $ρ$，同分优先新记录。原历史不删除。再按时间和调用 ID 恢复顺序及配对，按字段去重，保留当前观测和即时错误。阈值为 0 时不取，1 时全取。中间阈值遇全零分数时，图像、文本、动作路全取。**附录 C 明示**有经验通道的比较先用过去执行记录形成同一份固定经验，$ρ_M=1$。不能由此推断在线积累的经验能持续提高未来回合成绩。

**四路评分与三路学习。** [§III 与附录 A、C](https://arxiv.org/html/2612.39037v1#A3) 中图像的相关性由关联命令代理，新颖性可以提高罕见帧优先级。文本将相关性、关键事件与相关性加权的新颖性合并。动作反馈关注状态转移及异常结果。经验路即使算出相关性，实验的覆盖阈值设为 1，因此排序不改变入选集合。固定经验靠近前缀可能提高命中率，没有发生逐条经验淘汰或按本次交互动态重写。Zero 中固定的是各路阈值，选中条数仍随每步分布改变。

**6 · 训练。** Zero 的三路固定阈值仿真 0.10、真机 0.01。Adapt 从记录计数、上次选择质量、执行和阶段提示及缺失指示得到归一化状态，MLP 产生三路阈值，经验路固定。冻结基础代理，学习的是选择动作 $ρ$。成功时终局奖励为
$R=1+0.4c(1−N/N_{ref})+0.4c(1−D/D_{ref})$，$c$ 截断至 [−1,1]，$N,D$ 为累计输入 token 与耗时。失败和中间奖励为 0。先以固定阈值等历史轨迹训练双 critic，再更新 actor，在线阶段向回放库加入完整轨迹。SAC 不折扣，actor 最小化 $𝔼[α\log π(ρ|z)−\min_j Q_j(z,ρ)]$。附表 XII 给出 actor、critic 学习率同为 $3×10^{-4}$，batch 64，固定熵系数 0.00533142，目标软更新 0.005。LIBERO-10 Task 2、种子 0–2 训练，取第 80 次 actor 更新的策略评测。这里的未来效用限于当前回合的完成与成本。

**7 · 推理。** 每次规划前重选，评测时选择器也冻结。较稳定的系统指令、工具定义、目标及既有经验靠前，易变历史和当前证据靠后。作者改变序列化顺序来提高服务端前缀复用，未提供手工改写 Transformer KV 的实现。附录 C.6 表 XVI 在三个固定输入的重复请求上报告后续命中 98.17–99.80%，延迟下降 20.3–47.5%。这组重复输入不含工具执行，无法代表位置和视觉内容不断变化时的逐步命中率。

**8 · 结果。** [§IV、表 II、附表 IV、VI、XI、XII](https://arxiv.org/html/2612.39037v1#S4)。LIBERO-10 三种范式每项 60 回合，Full History→Zero 的成功数分别是 37→44、48→48、31→39，平均提高 8.3 个百分点。相同对照在 Spatial 分别是 56→51、60→58、57→55。真机 6 种设置的平均成功率从 58.3% 到 71.7%，YAM 分瓶每方法仅 3 次，其余各 10 次，同设置下物体布局固定，人工裁决。作者给出的平均 token 降幅 73.0%、时间降幅 55.0% 限于成对成功且相应数据可用的样本。

| LIBERO-10 的 9 个未见任务，每方法 27 个任务种子对 | 成功率 | 输入千 token | 秒 |
|---|---:|---:|---:|
| Zero，ρ=0.01 | 55.56% | 251.90 | 261.24 |
| Zero，ρ=0.20 | 66.67% | 287.96 | 250.25 |
| Adapt | 62.96% | 255.54 | 241.91 |

表 II 的成本比较要求三种配置同时成功，附录 C.1 报 OOD 合计 39 个回合，即 13 组。未见任务上 Adapt 的平均延迟最低，成功率低于较高阈值的 Zero。训练任务仅 3 个评测种子，不能用其中的 100% 外推部署可靠性。

**9 · 判断。** 作者 §V 明示固定目标、桌面任务。非破坏性选择便于找回早先被忽略的记录，但外部存储和重评分的开销仍会增长。条件成本剔除了早败导致的虚假加速，也排除了只有一种方法能成功的困难样本。结合 Spatial 的反例，当前证据更支持在冗长任务里降低请求开销，尚不足以把动态阈值视为普遍提高成功率的机制。前缀排序可用于自回归请求。若混合模型已将被移除记录写入递归状态，重排后的历史是否与已有递归状态一致，需要另有实现证据。

<a id="iom"></a>

## 7. IOM | 下一次遇到同一物体时，能否少试探一次

**1 · 版本与实现。** [Try Once, Then Optimal: De-Redundified Procedure Memory for Cross-Episode Exploration Amortization](https://arxiv.org/abs/2607.23702)，Haizhou Ge、Haochen Ouyang、Zhixing Chen、Yufei Jia、Yue Li、Lu Shi、Lei Han、Guyue Zhou、Ruqi Huang。清华、DISCOVER Robotics、东北农业大学。2026-07-26 [v1，§III–V、表 I–III](https://arxiv.org/html/2607.23702v1)，预印本。摘要说明拟在接收后发布代码，未核实正式出版、项目页或官方实现。

**2 · 问题。** 如果某台微波炉的门每次都要先解锁，第一次拉门失败就提供了可迁移到下一回合的事实。即使最终成败不变，免去重复的错误尝试也有价值。作者的 Instance-Oriented Memory（IOM）把效用定义到操作次数。

**3 · 架构。**

~~~text
首次接触的 RGB 视频 + 已执行动作 + 候选程序 → VLM 去掉冗余探测 → 程序 K
                                                        ↓
新回合首帧 → 实例识别 → 命中首帧关联库 ───────────────────┘
                         ↓ 未命中用探测程序
程序文本 → 预训练文本编码器 → 投影 + 观测特征 + 历史 → 流匹配策略 → 动作段 → 反馈
~~~

**4 · 表示。** 一条记录为可识别实例特征和短程序的对应关系，案例用首帧和语言程序。轨迹 $ξ=(o_{1:T},a_{1:T})$ 是蒸馏输入，跨回合读取对象是 $\hat K=\mathcal D(ξ,g)$。任务先验 $g$ 包含候选程序及提示。每任务二元隐藏变量，表 I 每项有两个候选程序。无连续状态差分、完整轨迹回放或独立成败验证器。图像特征尺寸、检索距离和上下文长度未核实。

**5 · 生命周期。** 若未识别出实例，先用能区分隐藏属性的操作探测。若首次遭遇已揭示属性，就可以把 $\hat K$ 与首帧关联，即使这次最终未成功。后续 episode 问 VLM 是否遇到同一物体，命中则复用程序。实验只验证隐藏属性每次复位后相同的情形。§III-C 明确指出错误条目不会因重试自动修正。能从错误建议恢复，和能修复记忆库，是两项能力。

**6 · 训练。** §III-D–F、IV-A 将 AdaManip 的扩散策略改为 flow matching。文本经投影与展平的观测特征拼接，策略生成 $a_{t:t+H}∼π(·|o_t,h_t,K)$。训练时在与首次重试前的操作前缀相容的条件集合中随机抽取 $K$，目标轨迹保留后续纠正。因此执行器可以从错误开头恢复。候选、探测、训练条件集合由作者按任务手工构造。每任务单独从头训练执行器，仿真每项 20 条、真机每项 60 条示范，单 RTX 3080。作者报告提炼/回忆使用现成 GPT-5.5，未做专门训练。未核实具体 flow 目标参数化、文本编码器冻结状态、优化器、学习率或验证集划分。

**7 · 推理。** 独立于程序库的动作历史处理当前回合反馈。检索到的程序仅作条件，可因交互失败而改变动作，未知物体返回空字符串后转探测。论文只规定了跨回合实例关联接口，未提供跨会话 KV 或递归状态复用证据。未见闭环 VLM 调用延迟计入下表的操作次数。

**8 · 结果。** [表 III](https://arxiv.org/html/2607.23702v1#S4) 在同一训练策略和初始状态下分别给随机程序（Random）、真值程序（GT）和 VLM 程序。每格为「成功回合平均原子操作数 / 全部回合成功比例」，最后一列为论文所报 VLM 相对 Random 的操作数降幅。

| 任务 | Random | GT | VLM | VLM 降幅 |
|---|---:|---:|---:|---:|
| 仿真微波炉 | 1.96 / 1.000 | 1.37 / 0.980 | 1.44 / 1.000 | 26.5% |
| 仿真开门 | 2.54 / 0.975 | 2.13 / 0.975 | 2.26 / 0.975 | 11.1% |
| 真机瓶盖 | 2.12 / 0.80 | 1.56 / 0.90 | 1.67 / 0.90 | 21.6% |
| 真机橱柜 | 1.86 / 0.70 | 1.56 / 0.90 | 1.62 / 0.80 | 12.5% |

**9 · 判断。** 真机每条件仅 10 次。作者摘要的 16–30% 对应 oracle 量级，部署 VLM 的表值跨度为 11.1–26.5%。表题称重复相遇，§IV-B 又给出剔除初次接触后 oracle 仿真节省 20–33%，故不能假设所有数字都已排除首次探测。表中 GT 微波炉成功率低 2 个百分点，也不宜把「不退化」写成每行都不低。约 12% 的开门程序选错而总体成功率相同，符合反馈重试解释，但缺少逐条错误的配对结果，不能保证每次选错都可恢复。作者 §V 指出外观混淆。随机程序对照未覆盖最优的无记忆固定先验。已支持的是可辨且重复出现的实例上的操作节省，尚未证明未知任务迁移、可变物体属性追踪，或把所有失败回合也计入后的端到端总时间下降。

<a id="simplearm"></a>

## 8. SimpleARM | 记住物体身份，回到当前画面确定位置

**1 · 版本与实现。** Yuyou Zhang、Yunbei Zhang、Miao Li、Janet Wang、Zijian Jin、Shilong Liu、Ding Zhao，CMU、Tulane、NYU、Princeton、Columbia。[Simple Agentic Memory for Generalist Robot Policies，2609.36595v1](https://arxiv.org/abs/2609.36595v1)，2026-09-29，所查 arXiv 仅 v1。[项目页](https://simplearm.github.io/) 和[作者书目](https://github.com/simplearm/SimpleARM/blob/4d8e4e71567ee4ba37f81e406ee7b0c22264bc0e/README.md#L30-L45) 标注 ICLR 2027，未独立读到正式会议版本。以下按 v1 原文。**Code Not Yet Released**。[代码仓库](https://github.com/simplearm/SimpleARM/tree/4d8e4e71567ee4ba37f81e406ee7b0c22264bc0e) 根树只有 README，[第 13 行](https://github.com/simplearm/SimpleARM/blob/4d8e4e71567ee4ba37f81e406ee7b0c22264bc0e/README.md#L13) 预告将发布。网页演示不包含工具阈值执行、解析器或评测源码。

**2 · 问题。** 某方块曾装进哪只盖子、盖子后来与谁交换过位置，往往需要联合多个观测才能知道。保存最清楚的一帧仍可能在移动后指错位置。SimpleARM 把“记住哪个对象”“确定对象现在在哪里”“哪次控制需要这个事实”拆成三个可独立失败的步骤。范围限于有明确目标与可识别事件的单回合。

**3 · 接口。** [§3.2–3.4，式 6–12](https://arxiv.org/html/2609.36595v1#S3)。

~~~text
指令 → 冻结 Qwen3-VL-4B-Instruct，禁用子目标适配器 → 监控规范 P、读取规范 A
                                                     ↓
示范、观测、上一动作 → 感知与事件工具 → 证据门 → 分类型状态 M
                                                ↑ 按兼容字段查询
指令 + 当前画面 → 冻结带适配器的 Qwen3-VL → 候选子目标
                                                ↓
     读出指代 → 当前画面重定位 ───────────────→ 修订或沿用候选
     读出计数或路径 → 直接填写参数 ──────────┘      ↓
下一观测 ← 机器人动作 ← 冻结 π₀.₅ GroundSG ← 带定位的子目标
~~~

**4 · 表示。** [附录 A.2 表 2、式 13–14](https://arxiv.org/html/2609.36595v1#A1) 定义 $M_t=(M_t^{ent},M_t^{prog},M_t^{traj})$。消融中有四类常见用途，实际按三组结构组织，指代和关系都可用实体记录表示。

|用途|跨帧维持的字段|何时参与控制|
|---|---|---|
|Relation|实体身份、角色、容器及当前关系，关联不确定时保住历史身份|追问原来遮住方块的盖子，需要当前盖子位置|
|Reference|示范处理过的对象、被标记对象、次序等历史指代|遇到“再拿之前的物体”等参数时重定位|
|Progress|已验证事件累计次数、重复序号或阶段，$c_t=c_{t-1}+𝟙[新事件已核验]$|用计数或阶段修订目标，避免一帧亮光被多次计数|
|Route|示范解析出的有序段 $(τ_1,…,τ_m)$ 与当前索引 $j_t$|读下一路点或程序步骤，完整路径长度随示范变化|

时间依赖由次序、计数和游标表达。空间关系长期保留，执行几何可重新检测。历史动作参与取证，没有统一动作序列、回报字段、固定长度 latent 或按时间可回放的全视频库。DINOv2 身份特征仍属视觉证据，不能把全部状态简化成文字。

**5 · 写入和读取。** [附录 A.1、A.3、E.6](https://arxiv.org/html/2609.36595v1#A1) 的实现说明给出三道限制。

1. 仅用指令生成监控项、区分实体的依据和候选读取操作，各用三种换行宽度投票，重复数另查一次。共十次纯文本请求，全部先于首动作。读取程序至少两票符合结构约束，否则不用。2,400 个回合中有 234 个未得到程序。粗粒度 Need 标志在所有回合均为真，实际选择来自 Watch 字段与事件规则。
2. 工具以 $z_t^i=Φ_i(o_t,a_{t-1},d)$ 从观测、上一步动作与可选示范生成证据。只有对应谓词通过才执行更新，否则保留旧值。Grounding DINO 提议框，颜色像素核验，DINOv2-small 提供外观锚点，必要时用 Lucas–Kanade 光流与 SAM2.1-tiny 恢复跟踪，最多放宽搜索三次。写阈值 0.30、特征相似度阈值 0.65。RGB 事件检测与示范解析另行处理进度及路线。
3. 在候选子目标中匹配需要历史才能补齐的字段。没有匹配则不查。实体查询还需在当前画面重定位，定位失败时沿用原目标。编译出的读操作只在 PickHighlight、VideoRepick、VideoPlaceButton 三项实际应用，另有针对序数和路径等的专用规则。每步使用的词表、正则和工具都带 RoboMME 假设。

**6 · 训练。** [§4.1、附录 A.3、B](https://arxiv.org/html/2609.36595v1#S4) 采用 RoboMME 已微调的子目标适配器 checkpoint 1,200、GroundSG checkpoint 79,999。新增记忆层无可训练权重，感知工具、阈值、提示和两级策略均固定，无记忆损失、优化器、RL 或在线参数更新。训练成本不能据此写成整个系统零成本。Recent4/16/32 对照各自从 π₀.₅ 训 80,000 步，训练种子 42，每帧 16 个历史 token，对应 64/256/512 个位置。未核到用于开发规则及阈值的独立验证集。

**7 · 推理。** $M_0$ 为空，每回合重置，动作段长 16，最长 1,300 步。增加的十次语言调用只用于事前配置，原有带视觉的子目标预测仍在控制循环中。平均感知工具成本 2.02 秒/回合，检测约 1.10、视觉特征 0.65、掩码 0.25、光流 0.03 秒，分项四舍五入。此数排除冻结的子目标预测和 VLA，也不能推出闭环步时。未见改写主干 KV 或递推权重的机制。

**8 · 结果。** [表 1、4、6](https://arxiv.org/html/2609.36595v1#S4) 是仿真 RoboMME 16 项，每任务每种子 50 次，评测种子 7、11、23。均值 67.17%，跨种子样本标准差 1.23 个百分点。引用的无记忆、MemER、FrameSamp-Modul、oracle 子目标分别为 32.70%、42.37%、44.51%、84.08%，Recent32 为 31.50%。单独在种子 7 对齐场景和示范重测 FrameSamp，800 对中仅本方法成功 254 次，仅对方成功 81 次，净差约 21.6 个百分点，运行主机不同。

|[附录 D 表 7–8](https://arxiv.org/html/2609.36595v1#A4)，种子 11 的干预|预指定受影响任务|这些任务变化，百分点|其余任务变化，百分点|
|---|---|---:|---:|
|去实时关系绑定|ButtonUnmask 两项|−53.0|+0.9|
|去示范关系更新|VideoUnmaskSwap|−50.0|+0.3|
|去示范指代|VideoRepick、VideoPlaceButton、VideoPlaceOrder|−44.7|−0.9|
|去进度计数|SwingXtimes|−62.0|−1.2|
|去路线|PatternLock、RouteStick|−68.0|−3.4|
|每次交给 VLM 决定读不读|十项有历史记录的任务|−17.2|−3.0|

**9 · 判断。** 表 11 的另一次感知对照中，去外观锚点和光流后，真正读取绑定的四任务从 147/200 降到 49/200，工具运行而状态未被读到的四项只变动 +1.5 个百分点。这个对照支持“控制用到了特定历史事实”，比单看写入量更有解释力。按任务分组、工具配置和训练来源依然限制外推。StopCube 的连续时机无法从当前结构恢复，成功率 0% 对 Recent32 的 41.3%。InsertPeg 缺少插入侧等信息，只有 4%。未在真机或跨回合持续学习上验证。可迁移的是把历史指代和当前几何分离，动作接口须暴露可检验的子目标字段才可直接套用这里的读规则。

<a id="emwam"></a>

## 9. EM-WAM | 内生更新量决定保留粒度，外生预测误差决定额外提醒

**1 · 版本与实现。** Zerui Gong、Marina Barannikov、Zhonghua Wu、Shanshan Lu、Junjie Gao、Zhe Yang、Jinglin He、Quanzhou Li、Weijie Qiao、Qinyue Li、Qingyi Tao、Chen Change Loy，SenseTime Research Singapore、NTU S-Lab、ACE Robotics。[Endogenous and Exogenous Memory for World Action Models，2611.35690v1](https://arxiv.org/abs/2611.35690v1)，2026-11-26，所查仅 v1。**Preprint · Code Not Yet Released**。[项目页](https://pawteam-eai.github.io/em-wam/) 此次未能直接读取。[官方主分支快照](https://github.com/PAWTeam-EAI/em-wam/tree/deaa1e537f1ae13774899adbd116a3cc2dc30655) 仅 README、assets/teaser.png。[README 第 34–36 行](https://github.com/PAWTeam-EAI/em-wam/blob/deaa1e537f1ae13774899adbd116a3cc2dc30655/README.md#L34-L36) 预告代码、模型及数据，[所链集合](https://huggingface.co/collections/zrgong/em-wam-6b07e421b14d1c8e0abc50db) 无法确认文件。以下均为论文分析。

**2 · 问题。** 一次预期中的抓取成功可能彻底改变任务进度，却被准确预测。反过来，短暂亮起的小指示灯只改变少量画面，模型可能既没预测到，也没在大缓存中读到。内生路衡量模型自身状态刷新幅度，用来分配保真度。外生路衡量预测落空在哪里，给相应区域一条影响动作的短路径。两分数可同时高，也可同时低。两者都无法单独证明任务是否成功。

**3 · 数据流。** [§3、图 2、§5.1](https://arxiv.org/html/2611.35690v1#S3)。

~~~text
三路 RGB 拼图 → Wan2.1 VAE → 实测 z_t → Kairos 视频专家 ← Qwen2.5-VL-7B 文本条件
                                  │        ├── 末门控层步长 → ρ → 完整或摘要缓存 C_t
上步预测 ẑ_t ─────→ 与 z_t 算误差 ┘        ├── 预测下一潜帧 ẑ_(t+1) ↺
                           ↓               └── 实测区域特征
             全帧判写 + 局部选区 ─────────────→ 事件库 E_t
                              动作查询 → 跨注意力读库 → 零初始化投影
                                                        ↓
        历史视觉上下文 C_t ─────────────→ 动作专家各块的 adaLN → 连续关节目标
~~~

**4 · 表示。** 三路相机拼成 192×160 图像。左右腕各 64×80，头视角 128×160。16 步一块，每四帧取一帧，四帧压到一个潜在时刻。Dynamic 每步 14 维绝对关节和夹爪目标。视频专家为 4B DiT，32 层、宽 2,560，每第四层 Gated DeltaNet，其他层用历史注意力。动作专家 32 层全注意力、宽 640，用视频专家沿隐维插值初始化。

- **内生路。** 每个时刻的 VAE patch 给 120 个视觉 token，另有 4 个可学习摘要位置读该时刻与既有缓存。完整表示保留潜在视觉 token，已经过 VAE。摘要沿用原时间坐标和固定空间标记，绝对 3D 旋转位置使删除旧视觉 token 后无须重编剩余记录。另有 GDN 每头递推状态。两者是不同存储。
- **外生路。** 120 个 token 按 2×2 分为 30 区。事件库 8 槽，每槽选 8 区，事件 token 宽 512，故最大为 $[8,8,512]$，未计空槽、元数据和读端投影。存实测画面区域的末层特征均值 $m$ 加元数据，$e=LN(W_c m+ϕ(s_{t,r},s_t,age,row,col))$。年龄按槽数归一，行列标识位置。不存完整误差图、原 RGB、动作成败标签或显式奖励。[附录 B](https://arxiv.org/html/2611.35690v1#A2) 的 Swap T 另给动作专家历史动作，不能推广到所有任务。

**5 · 生命周期。** [§3.1–3.2 式 1–5](https://arxiv.org/html/2611.35690v1#S3)。

1. 末门控层的衰减因子为 $α_j=\exp(-e^A Δ_j)$。将每个视觉位置的各头正步长组成向量，$ρ_t=\lVert\sum_{j∈V_t}Δ_j/120\rVert_2$。最新四块全留，离开窗口时只判一次。若 $ρ_t≥1.5$ 保留 120 个位置，否则留 4 个摘要。历史 $T$ 块中有 $F$ 块全留时，按式 2 逻辑条目数为 $120F+4(T-F)$，最坏仍线性增长。分数取自递推门，修改的是注意力缓存的保留粒度。
2. 视频专家从前缀做四步去噪得到 $\hat z_t$。看到真实 $z_t$ 后算 $s_t=RMS(\hat z_t-z_t)$，各局部区域同算 $s_{t,r}$。整帧分数超过过去分数的 0.9 分位才写，选本帧分数最高的八个区域。库满时整槽 FIFO。局部惊奇分再高，也可能在全帧判定时被稀释。
3. 动作块输入 $H_t$ 作查询，对学习的空 token 与事件库拼接结果做八头跨注意力。读出经零初始化线性投影，加到各层共享的时间步调制，改变 adaLN 的平移、缩放和门。空 token 让模型可以忽略无关事件。

**6 · 训练。** [§3.3 式 6–7、附录 C 表 C](https://arxiv.org/html/2611.35690v1#A3) 两阶段均每任务单独训练，AdamW、batch 8 回合、全回合梯度。第一阶段每轮先无梯度算保留决策，再按各时刻的可见缓存做掩码，并行优化视频和动作流匹配，学习率 $2×10^{-4}$。第二阶段从第一阶段初始化，无梯度过程再生成下一潜帧、算误差和选区。学习率 $10^{-4}$，损失为 $\sum_t [ℓ_{FM}(z_{t+1}∣C_t)+ℓ_{FM}(a_t∣C_t,E_t)]$。第一阶段动作条件无 $E_t$。目标为下一实测潜帧和示范动作，未用额外事件类别、记忆效用标签或强化奖励。未核到完整冻结名单、每阶段步数、独立验证集和训练卡时。

**7 · 推理。** 事件槽每回合清空，刷新度在线计算。惊奇阈值由校准轨迹初始化，在回合内固定，回合之间按历史误差分位更新，缓冲区大小 8,192。故有跨回合统计量，未见跨回合保留事件、从成功经验检索动作或测试时训练专家。校准样本、种子顺序和独立性是复现变量。每次还要预测视频及检索事件，视觉 token 节省比例不能代替实机延迟。未核实物理 KV 排布、跨请求重置 API 和实机逐块时延。

**8 · 结果。** [§4–5 表 1–5、附录 A–B](https://arxiv.org/html/2611.35690v1#S5)。RMBench-Dynamic 的目标变化四项、动作未生效一项、环境扰动两项、延迟反馈一项共八项。Isaac Sim 双 ARX X5，物理 250 Hz，每 10 步渲染与控制一次，示范和评估同为 25 Hz。每任务脚本专家用特权状态收集种子 1–50，未知未来事件表。评测种子 100001–100100，最多 3,000 步。原 RMBench 演示与评测的执行时钟不同，使用种子 100000–100099。两套任务时长和执行器均有差别。

|评测|完整模型|去外生路|其他基线或参照|
|---|---:|---:|---|
|RMBench，9 项|81.7%|80.9%|MemoryWAM 80.6%，LingBot-VA 77.1%，基线引自 MemoryWAM。Observe & Pickup 按其口径不预训练|
|Dynamic，8 项|58.8%|50.8%|LingBot-VA 44.6%。完整模型视觉 token 相对全留减少 38.8%|
|Dynamic 的 Restore Layout|81%|54%|随机选写 73%，去噪一步 53%，余弦误差 42%|
|Dynamic 的 Ordered Card Memory|54%|52%|LingBot-VA 76%，方向逆转|
|真机 Cover Blocks|30/30|30/30|LingBot-VA 16/30|
|真机 Restore Layout|27/30|22/30|LingBot-VA 11/30|

内生路单独消融时，Put Back Block Relocate 全摘要、近四块完整其余摘要、全历史完整、按刷新度选择分别为 67%、71%、86%、86%。选择相对全历史节省 32.2% 视觉 token。真机双 AgileX Nero，每任务各法同用 300 条示范，统一 30 次评测。完整模型恢复布局的三次失败中一次扰动后未动，两次未恢复。未见独立训练种子方差，真实部署两项合计 57/60 不代表普遍成功率。

**9 · 判断。** 随机写入本身让 Restore Layout 从 54% 到 73%，相对完整方案还差 8 点。将所有 27 点归给误差定位会混入额外训练及独立读路的作用。减少去噪步数的负结果与预测误差混入模型不确定性相容，未直接测定两者各占多少。内生路可用来观察“读多少”，外生路额外解决“读哪一小块，以及它怎样改变动作”。后者依赖有时间对齐的潜帧预测、视频特征和独立动作专家。统一自回归模型即使已有 GDN，也无法从衰减门直接得到未发生事件的预测残差或复用动作专家的 adaLN 接口。

<a id="audit-robot"></a>

## 阅读范围与检索记录

**版本与发布逐篇判定。** 核对日为 2026-12-26。正式录用声明与已读到出版正文分列。代码等级按论文的核心训练、记忆、推理和评估路径判定。公开目录大小和文件名只证明仓库列出这些资源。没有独立重跑任何一项主要实验。

|论文及状态|初版和采用版本|代码、数据与复现边界|
|---|---|---|
|GMP · Preprint · Code Fully Available|[v1 §III、VIII](https://arxiv.org/html/2604.18933v1) → [v2 §3、8](https://arxiv.org/html/2604.18933v2)，扩充题名，重排长窗试验和附录。两版都有门的留出校准、较洁净一步的历史加噪、缓存和 6,000 步试验。作者[仓库描述](https://github.com/real-stanford/gated-memory-policy) 标 CoRL 2026，未独立核会录。|[代码清单](https://github.com/real-stanford/gated-memory-policy/blob/c23bb40566a9eec2f90a570deb67ec71868e0820/README.md#L7-L38) 列训练、仿真、真机部署。[57.5 GB 模型树](https://huggingface.co/yihuai-gao/gated-memory-policy/tree/main) 有 memmimic、mikasa、robomimic、real。[387 GB 数据树](https://huggingface.co/datasets/yihuai-gao/gated-memory-policy/tree/main) 有 iphumi、memmimic、real_world、robomimic，未见同名 mikasa，需另核采集流程。完整仅指核心代码路径，门标签默认参数和实验配置需对齐。|
|MEM · Preprint · Official Implementation Not Verified|[v1 §III](https://arxiv.org/html/2603.03596v1#S3) → [v2 §III](https://arxiv.org/html/2603.03596v2#S3)，相关文献和引用编号有变化。核对高层联合预测子任务与摘要、每四层时间注意力和 18 帧 54 秒长窗，未见这些核心项变化。|[作者页](https://www.pi.website/research/memory) 和 [PI 稿](https://www.pi.website/download/Mem.pdf) 有机制与案例，未确认该版多源预训练数据、训练代码、实机权重公开。相似编码器不能复现整套系统。|
|EventVLA · Peer-reviewed / Published · Code Partially Available|仅据[作者明确声明 CoRL 2026 接收](https://github.com/Sage-PhysicalAI/EventVLA/blob/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24/README.md#L5)，未核会录。[v1](https://arxiv.org/html/2606.20092v1#A3)、[v2](https://arxiv.org/html/2606.20092v2#A3) 的 C.2 将前瞻与执行段长联系，[v3 表 10](https://arxiv.org/html/2606.20092v3#A3) 新增固定动作跨度 50、单独屏蔽超出前瞻的关键帧预测和标注来源对照。三版均有事件调度、原图入库和仿真 80k 配方。|[39.2 GB 仿真模型目录](https://huggingface.co/ganlinyang/EventVLA/tree/main)，按 RMBench 与 RoboTwin-MeM 分目录。[45.3 GB 数据](https://huggingface.co/datasets/ganlinyang/RoboTwin-MeM/tree/main) 含 assets、hdf5、lerobot_2.1。仿真有训练及闭环路径。真机评估代码和模型未勾选，且模型树有移除旧检查点的记录，未确认 README 每个历史步骤文件仍可用。|
|EvoMem-VLA · Preprint · Code Not Yet Released|[仅 v1](https://arxiv.org/abs/2610.05418v1)，没有可比修订。|[作者声明](https://github.com/YuhengNa/EvoMem-VLA-Code/blob/429ee91b0879f4554155ed4ee4a966d1c677118d/README.md#L11-L13) 代码及权重待发。仿真使用已有基准，未核作者自采真机数据和分词器适配权重。|
|ReflexMem · Preprint · Official Implementation Not Verified|[仅 v1](https://arxiv.org/abs/2611.38435v1)，没有可比修订。|论文给出程序、标签统计和验证器训练法。未确认作者提供逐任务程序、像素验证器数据和权重、子目标适配器或实机训练与部署包。|
|SKIM · Preprint · Code Not Yet Released|[仅 v1](https://arxiv.org/abs/2612.39037v1)，没有可比修订。|[项目源码](https://github.com/Rpent-SKIM/rpent-skim.github.io/blob/780b7133b43a4e0ad97b2bba4ebf19806b0ea9fd/index.html#L456-L462) 标记待发。未核代理适配层、历史轨迹、既有经验快照和 SAC 权重可获取。|
|SimpleARM · Preprint · Code Not Yet Released|[仅 v1](https://arxiv.org/abs/2609.36595v1)，项目及仓库标 ICLR 2027，[OpenReview](https://openreview.net/forum?id=01f2FYocEa) 访问只返回验证页面，未独立核会议决定或修订。|免训层本身无新增权重。依赖 [RoboMME](MEMORY_ROBOMME_STUDY.md#robomme) 和冻结感知模型。未核作者另发基础权重副本、完整提示、规则和匹配种子评测脚本。|
|EM-WAM · Preprint · Code Not Yet Released|[仅 v1](https://arxiv.org/abs/2611.35690v1)，没有可比修订。|[文档](https://github.com/PAWTeam-EAI/em-wam/blob/deaa1e537f1ae13774899adbd116a3cc2dc30655/README.md#L34-L36) 预告将发布，未核 Dynamic 数据、真机示范、两阶段训练、推理或模型文件。|
|IOM · Preprint · Code Not Yet Released|[v1](https://arxiv.org/abs/2607.23702)，摘要预告接收后发布。|未核程序库、训练、数据和权重完整公开。|

- 截止 2026-12-26。以候选名联用 robotics、VLA、memory、manipulation、action、code、GitHub 查询 arXiv、作者主页和公开仓库，以 `cross-episode manipulation memory` 扩展查得 IOM。另用标题在 OpenReview 检查了 GMP、MEM、EventVLA，未取得可独立确认出版版本的页面。按 arXiv ID 和版本去重，排除同名物理存储器和不涉及记忆的同名事件预测工作。覆盖偏向 2026 年有任务级闭环证据的预印本，不能据此估计整个领域的平均效应。
- 九篇均核对 arXiv 元数据、正文方法与实验，GMP 进一步查阅 §8.1–8.9 相关段落、图 7/9/14 及官网图表文本。MEM 对照 HTML、PDF 图 6–7 与附录 B/C。EventVLA 查表 1–2、4–8、10–11 及附录 A。EvoMem-VLA 查表 1–6、8–9 和附录中的重置与训练段落。ReflexMem 查 §4、表 1–2、附表 4、6、8、9 及附录 B–D、F–G。SKIM 查公式 1–5、表 II、IV、VI、XI、XII、XVI 及附录 A–C。IOM 查 §III–V 及表 I–III。SimpleARM 查 §3–5、附录 A–E 与表 1、4、6–8、11。EM-WAM 查 §3–5、表 1–5 及附录 A–C。两者均核查默认分支目录树与 README。未逐句复核所有附录，未从摘要推断代码实现。
- 模型仓库静态追踪两套，GMP 和 EventVLA。另查 EvoMem-VLA 发布状态、GMP 项目站点的两份 SVG 图表以及 SKIM 站点页面源文件。MEM、ReflexMem、SKIM、IOM 未核实官方模型实现。未把第三方重做版本列为官方源码。GitHub 链接固定到所读提交，论文版本和提交日期各自独立，未安装环境、读取权重、执行测试、重放策略或检查原始数据切分。
- 这批结果中，GMP 的每个 trial、MEM 连续纠错、ReflexMem 的进度核验、SKIM 训练阶段的轨迹回放和 IOM 重遇物体分别对应不同的独立统计单位。跨论文汇总时应连同这些单位保留原始分母。
