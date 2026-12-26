# 评测专题　任务要求记什么，最少得读多少历史

[返回主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#comparison) · [19　RoboMME 逐任务、变体与源码](MEMORY_ROBOMME_STUDY.md#robomme) · [20　RMBench 与 Mem-0](#rmbench) · [两套坐标如何交叉](#two)

<a id="rmbench"></a>
## 20　RMBench 与 Mem-0

### 1　来源与版本

Tianxing Chen、Yuran Wang、Mingleyang Li、Yan Qin 等 19 人，涉及 HKU、PKU、PsiBot、THU 等。[RMBench: Memory-Dependent Robotic Manipulation Benchmark with Insights into Policy Design](https://arxiv.org/abs/2603.01229) · [项目](https://rmbench.github.io/) · [官方仓库](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/README.md#L1-L18)。**Preprint**，未核实正式出版。基准提供任务和标注，Mem-0 是其中一个可消融的参考策略。**Code Partially Available** 按论文原结果的整条链路判断，基准、训练、推理和重训权重均有实物，论文原检查点不可用。

**版本改变行为定义。** [v1，2026-03-01，§3.1、式9与表1](https://arxiv.org/html/2603.01229v1) 允许编码历史的摘要，以最近 8 次**连续**阳性判断切换。[v4，2026-10-15，§III–V、附录 D](https://arxiv.org/html/2603.01229v4) 明确限定为选出的原观测元组，改为本子任务内**累计** 8 次阳性，并加入 QwenOFT、MemER 和 MemoryVLA 等对照。原文均报 42.0%，相对次优差从 31.6 变为 22.6 个百分点。例，出现 4 次阳性、1 次阴性、4 次阳性，v4 已切换，v1 尚未切换。现行代码采用 v4 的累计规则，具体门槛还取决于配置。

### 2　问题与任务定义

在部分可观测任务中，历史 $h_t$ 可供选择器使用。策略仅得当前 $o_t$、指令 $g$ 和选出的 $k$ 个过去观测 $\mu_k(h_t)=(o_{\tau_1},\ldots,o_{\tau_k})$，其中 $\tau_j<t$。TMC 是使某个这样的策略能达到最优的最小 $k$。[v4 §III-A 式1–2](https://arxiv.org/html/2603.01229v4#S3)。不允许额外的 oracle 阶段标签。作者逐决策点寻找相同观察下的动作歧义，去掉重复证据后人工分档。

|层级|任务与需保留的内容|解释边界|
|---|---|---|
|M(0)|当前观测足够|参照类，九项中没有这一类，不能由总分判断是否伤害无记忆任务|
|M(1)|Observe and Pick Up、Rearrange Blocks、Put Back Block、Swap Blocks、Swap T。一次非局部观察可提供目标、初始位置或朝向|依然可能需要高分辨率语义或精密姿态恢复|
|M(n)，n ≥ 2|Battery Try、Blocks Ranking Try、Cover Blocks、Press Button。需要失败记录、次序或次数|同一回合多次尝试，未重置环境后继承经验|

**独立解读。** 这个量度的是受限读口的容量。选择器本身能看整个历史，因此选择成本可以很大，甚至可以通过选择哪幅不同的图间接编码之前的判断。计数器用几个比特表示多次事件，也不等于只读了一次原观察。分档有诊断价值，不能当成每个任务精确的信息论下界、固定 token 数或隐状态维数。

### 3　模块与接口

~~~text
M(n) 初始 RGB、目标、已完成的 (子任务, 末帧) → Qwen3-VL-8B → 子任务文本
M(1) 直接使用全局指令 ─────────────────────────────┘
当前图 + 活动指令 → Qwen3-VL-2B → 图向量查询 anchor、slide，另取文本向量
                                ├→ 三向量 + 本体 + 带噪轨迹 → DiT-B → 双臂动作
                                └→ 三向量展平 → 结束分类器 → 更新高层记录、清低层库
~~~

### 4　表示与读取

[v4 §IV，式3–5、表 VIII](https://arxiv.org/html/2603.01229v4#S4)。高层 $K_i=[(s_j,o_j^{end})]_{j<i}$ 保存已完成子目标和图像结果，不含完整动作轨迹。低层 $A$ 固定子任务首步视觉隐向量，$S$ 保存最近 30 项。对 $B=A,S$，$r_B=z_t+\mathrm{CA}(z_t,B,B)$，滑窗另编码时间。单槽时每头的 softmax 恒为 1，推理时等价于变换一个固定值后残差相加，不能用该注意力权重解释选择性。多槽滑窗才有内容竞争。训练中读取两个 $[B,1,2048]$ 表示，拼文本成 $[B,3,2048]$，分类器取展平的 6144 维，动作条件配合 16 维状态预测 $[B,30,16]$。

### 5　生命周期

首步无历史，先读再写当前原特征。当前子任务内滑窗滚动、锚点不动。结束概率至少 0.5 记一次阳性，阴性不归零。转移时高层追加图文，低层清空，再由初始场景和已发生的结果规划。训练用标注，部署用预测。执行不更新模型权重。若误切换，锚点和高层记录会同时失真，若漏切换，正确记忆也可能被反复用于已完成的指令。高层调用次数随子任务数 $N$ 增长，若每次重读全部历史，累计读入的末帧可达 $N(N-1)/2$。

### 6　训练

[v4 §V-A 及附录 D 表 VII–VIII](https://arxiv.org/html/2603.01229v4#S5)。RoboTwin 2.0 / SAPIEN 演示含逐步语言标注。每项 50 条专家示范，测试 100 回合，未核独立验证集与逐种子区间。Mem-0 和 MemER 使用子任务监督，其他方法未同样消费标注。每任务训练配置如下。

- 规划器用 LLaMA-Factory 训练子任务 AR 交叉熵，LoRA rank 8，batch 16，学习率 $10^{-4}$，25 epoch，余弦、预热 10%，8×A800 约半小时。
- 执行器从预训练 VLM 和新 DiT-B 出发。令 $a^\tau=(1-\tau)\epsilon+\tau a$，优化 $\|\hat v-(a-\epsilon)\|^2 + 0.2(1-p_y)\mathrm{BCE}_{w=10}$，末项为正类加权的结束检测。流时间为偏移 Beta(1.5,1)。AdamW，VLM/基础层 $10^{-5}$，动作头/分类器 $10^{-4}$，余弦、预热 5%，全局 batch 448，30k 步，8×A800 每任务约 18 小时。没有通过未来回合回报训练写入。

### 7　推理与可复现性

论文用 vLLM 运行规划器，执行器 8 步 Euler，表 VIII 写 $H=\Delta=30$，单 A800 报 5–10 Hz。不能把 30 行轨迹解读为 30 Hz。发布版还支持重叠平滑，见下。外部可见状态为规划历史和低层特征库，未见操作 Transformer 跨回合 KV 的依据。

### 8　定量结果

|[v4 表 I–IV](https://arxiv.org/html/2603.01229v4#S5) 的范围|Mem-0|相同表中的比较|能区分的解释|
|---|---|---|---|
|M(1)，五项平均|52.8%|MemoryVLA 19.6%，去锚点 26.8%，去滑窗 40.4%|Put Back Block 去锚由 90 降至 35。Swap T 去滑窗反升 14→20|
|M(n)，四项平均|28.5%|MemoryVLA 19.3%，去高层记录 4.8%，去锚 26.8%，去滑窗 25.3%，真值结束 45.3%|Cover Blocks 去高层 68→5，去锚 68→92。Press Button 主表全零，真值结束也只有 14|
|九项等权|42.0%|MemoryVLA 19.4%，π0.5 10.4%|架构、监督和分解一起变化，不是只打开记忆的净收益|
|X-One 实机三项，每项 100 条遥操作示范、40 次测试|22.5%|π0.5 5.8%，DP、ACT 皆 0|Put Back Block、Rearrange Blocks、Cover Blocks 分别 17.5%、37.5%、12.5%。仅三项支持物理可行性|

### 9　源码核对与评价

[RMBench 25b56cfeddc1880ed1b69448afef62a34a78d083](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/README.md#L98-L134) 当前以 [XPolicyLab 子模块 e17e8b0934d193374a1aa16d90c9f0c64ca46d2e](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/README.md#L17-L83) 为可追踪路径。旧说明的 `policy/Mem-0` 与子模块 `policy/Mem_0/Mem_0` 不同。以下是静态阅读，未运行。

|入口|可定位的行为|
|---|---|
|[评测选种](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/scripts/eval_policy.py#L163-L180)、[专家检查](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/scripts/eval_policy.py#L220-L268)、[reset 与策略调用](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/scripts/eval_policy.py#L310-L322)|从 `100000*(1+seed)` 开始，以专家能完成的种子为准，凑足 100 条。该入口的分母为可解场景，不能据此断言每个外部评测器使用同一组场景|
|[Cover Blocks](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/envs/cover_blocks.py#L165-L192)|按三个盖子的覆盖位串推进状态机，非预期转移可置失败。只截图最终场景不足以重新打分|
|[训练入口](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/train.sh#L66-L138)、[数据](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/training/utils/dataloader_builder.py#L97-L127)、[反传](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/training/train_low.py#L228-L239)|打乱回合、回合内顺序取帧。执行分支调用 train_low，脚本默认 100k 步，不能当成表 VIII 的 30k。规划分支另调 LoRA 训练|
|[MemoryMattersExecutor.forward](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/models/execution_module/memorymatters_executor.py#L119-L216)、[配置](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/config/execution_module_train.yaml#L12-L52)|最后一层抽图文特征，实际顺序为滑窗、锚点、文本，再构造重复采样的动作目标和加权损失。文中条件向量次序为锚点在前，复用权重必须按实现|
|[MemoryBank 参数](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/models/execution_module/memory_bank/memory_bank.py#L149-L166)、[缓存写入](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/models/execution_module/memory_bank/memory_bank.py#L434-L482)、[顺序计算](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/models/execution_module/memory_bank/memory_bank.py#L530-L606)|两套独立 MultiheadAttention，论文共用算子写法不等于共享参数。旧向量 detach 后克隆，当前损失不能沿这些副本回传到历史帧。按 episode id 分槽，换 id 与显式 reset 不同|
|[推理累计](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/models/execution_module/memory_bank/memory_bank.py#L707-L729)、[Agent](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/agent/memorymatters_agent.py#L35-L54)、[适配器](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/model.py#L275-L368)、[高层图文](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/models/planning_module/memorymatters_planner.py#L116-L177)|库内累计，清库代码在此处被注释，外层 step 达标后才切换和清库。Agent 读不到 threshold 时回落到 2，外层还可覆盖，不能以训练库默认 8 推断每次部署都用 8。动作按 action_strip 平滑后排队|
|[加载与复位](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Mem_0/Mem_0/source/agent/memorymatters_agent.py#L178-L221)、[发布说明](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/README.md#L9-L14)|内部加载器缺文件可打印后返回，加载用 strict=False。需核对实际路径与缺失键。作者明确旧检查点丢失。[补发 M1](https://huggingface.co/qiuly/Mem-0-m1mix-RMBench) 五任务联合训练，报告 56.6%，[对应数据](https://huggingface.co/datasets/qiuly/Mem-0-m1mix-dataset-RMBench)。[补发 Mn](https://huggingface.co/qiuly/Mem-0-mn-RMBench) 四个单任务执行器，报告 28.5%。未确认全部规划器、原实机权重与原始种子|

比架构总分更有解释力的是同一任务中两种删减的相反结果。一个锚点可以消除首帧歧义，也可以在已经有高层记录时误导执行。真值结束对照测的是替换边界检测后的联合上限，不能把差距全部算给记忆内容。原训练预算、首版结束规则和补发权重三者不可互相代替。

<a id="two"></a>
## 两套基准的重叠与差异

|问题|[RoboMME 表1、3](https://arxiv.org/html/2603.04639v3)|[RMBench §III、表 I–IV](https://arxiv.org/html/2603.01229v4)|
|---|---|---|
|按什么划分|时间、空间、对象、程序，允许组合标签|最少回读的过去观测数，区分单个和多个必要事件|
|相同困难|ButtonUnmask 要记住遮盖前位置，StopCube 要数到指定时机|Put Back Block 要恢复初始位置，Press Button 要分辨已完成次数|
|不能互相替代处|VideoUnmaskSwap 还要追踪置换，RouteStick 要模仿轨迹。相同认知标签不保证读数相同|Swap T 只需一次参照却可能比多次事件任务更难执行。多次读取可涉及同一种空间关系|
|对照单位|同一系列策略中改变表示及注入位置，多任务训练|跨策略比较，另在 Mem-0 内独立移除高层记录、锚点和滑窗，替换结束器|
|没有回答|演示视频可作为本题输入，不能视作此前部署回合的学习|同回合试错也不证明独立 reset 后利用旧经验|

**可交叉使用两个标签，不能直接换算。** “需要记住哪个对象”与“至少需要看几次”描述的是不同属性。上表是按任务描述的类比，没有给 RoboMME 擅自补 TMC 真值。两套分数都混有感知、抓取、规划、时间和判定误差，不能将同名策略在不同训练集、时限、成功规则下的平均值做差来估算记忆效用。详见 [RoboMME 专卷](MEMORY_ROBOMME_STUDY.md#robomme)。
