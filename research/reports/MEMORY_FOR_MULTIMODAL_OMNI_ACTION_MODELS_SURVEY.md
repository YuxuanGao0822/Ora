# Memory Mechanisms for Multimodal and Omni-Action Models
## 文献调研与技术架构分析

**文献截止 2026-12-26**　·　技术综述与公开实现审阅　·　中文，保留英文题名与接口

[技术迁移矩阵与验证范围](MEMORY_TRANSFER_MATRIX.md)　|　[架构比较矩阵与两套独立排序](MEMORY_ARCHITECTURE_MATRIX.md)　|　[论文和源码索引](MEMORY_PAPER_CODE_INDEX.md)　|　[调研审计记录](MEMORY_SURVEY_AUDIT.md)

**专题附卷**　[智能体](MEMORY_AGENT_STUDIES.md) · [视觉与世界模型](MEMORY_VIDEO_WORLD_STUDIES.md) · [原生历史与导航](MEMORY_NATIVE_VLA_STUDIES.md) · [具身记忆](MEMORY_EMBODIED_STUDIES.md) · [跨回合与持续学习](MEMORY_TRANSFER_STUDIES.md) · [神经记忆](MEMORY_NEURAL_STUDIES.md) · [VLM 潜在记忆](MEMORY_LATENT_VISION_STUDIES.md) · [控制表示](MEMORY_REPRESENTATION_STUDIES.md) · [RoboMME](MEMORY_ROBOMME_STUDY.md) · [RMBench 与基准对照](MEMORY_BENCHMARK_STUDIES.md)

**导航**　[1 结论](#summary)　[2 分类](#taxonomy)　[3 Agent](#agent)　[4 VLM](#vlm)　[5 VLA](#vla)　[6 WAM](#wam)　[7 神经架构](#neural)　[8 逐篇分析](#reviews)　[9 源码](#code)　[10 比较](#comparison)　[11 Ora](#ora)　[12 迁移与评测](#implications)　[13 开放问题](#open)　[14 局限](#limits)　[15 书目](#bib)　[16 术语](#glossary)

<a id="summary"></a>
## 1　Executive Summary

**历史有用的证据最强，跨回合经验能否持续改善真实操作的证据最窄。** 在当前相机已经看不到目标时，替换旧画面或神经状态可以让机器人改选另一个目标。到下一回合仍能改进，另需证明旧经验在重置后可用、与新状态相容，并且取用它比清空或重新试探更好。现有正面案例主要涉及重复物体、重复任务或共享规则。以下五项判断分别对应不同的证据。

|判断|最有区分力的证据|证据止于何处|
|---|---|---|
|历史能决定动作|[SimpleMemVLA §4](https://arxiv.org/html/2609.05533v2#S4) 固定当前观察换历史，[WorldMemory §4.4](https://arxiv.org/html/2612.18403v2#S4.SS4) 固定观察和去噪随机性换状态，揭盖选择随之改变|说明特定任务中策略读了历史，未测独立回合之间的净收益|
|原生长输入与压缩各有支持条件|[SimpleMemVLA 表2](https://arxiv.org/html/2609.05533v2#S4) 在 RoboMME 上原生历史 88.3%，该文 8 帧检索 31.5%。[MA-LMM 表8](https://arxiv.org/html/2404.05726v2#S4) 在等 32 前缀 token 下，合并比 FIFO 的 Breakfast 准确率高 4.5 个百分点|前一个比较还改变时间信息和训练展开。后一个只回答视频分类问题。不能跨表宣布表示形式优劣|
|写入可以通过未来回报学习|[RIME 技术文章与重置对照](MEMORY_AGENT_STUDIES.md#rime) 的 19 题代码流，累计 10.55，相同权重保留笔记比逐题清空多 2.27 分。[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise) 给出另一种未来回报实现|前者训练器未核实。分数不是单次写入的因果价值，也不能换算成实机收益|
|冻结策略也可使用下一回合的经验|[IOM 表 III](https://arxiv.org/html/2607.23702v1#S4) 实机瓶盖，随机程序与检索程序每成功回合操作数 2.12 对 1.67，成功率 0.80 对 0.90，各 10 次。[Retrieve-then-Steer 表1](https://arxiv.org/html/2605.10094v2#S5) 的 π0.5 在 LIBERO-10 从 92.4% 到 94.4%|前者依赖实例识别，后者依赖成功判断和连续采样器。没有统一 AR 实时控制中长期累积增益的直接证据|
|实时混合模型有几套不同的历史|[Ora 的动作与文本分流](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/graph_runner.py#L1310-L1349) 与 [reset](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L2274-L2292) 明确区分每轮逐出和整回合复位|处理过的 token 数、仍可用全注意力寻址的 token 数和可跨会话调用的经验数不可互换|

**怎样读这份资料。** 需要挑选可比较实现，先看矩阵的动作接口和写入时间。需要判断某个正结果强不强，先看它的同权重对照、任务分母和反馈来源。需要定位部署差异，直接查第 9、11 章和各卷的 SHA。跨范式沿用已有机制有独立的研究价值，矩阵没有“别处已经做过”的扣分项。架构接近度和经验学习证据分别呈现。

<a id="taxonomy"></a>
## 2　Scope and Research Taxonomy

研究对象为能改变后续推理或控制的信息通路。核心文献须能从方法、实验或实现中辨认可写对象、读取接口和适用时界。基础对照还包括只保留当前输入、只学习静态权重或只预测未来的模型。这是按机制抽样的技术综述，采用原文与官方仓库互证，未做穷尽检索、效应合并或统一再训练。检索边界见[审计记录](MEMORY_SURVEY_AUDIT.md)。

### 2.1　同一种“记忆”可以在五个维度上完全不同

|维度|分类与含义|两个易混之处|
|---|---|---|
|表示|原始多模态历史、文本、结构记录、向量嵌入、潜在 token、递归神经状态、参数|视觉帧可复查像素，K/V 只能按既有投影读取。静态参数可跨会话存在却不接受新经历|
|生命周期|写入、保存、检索、阅读、更新、整合、遗忘|检索决定哪些记录进入候选，阅读决定哪些内容影响输出。删库不一定清除已吸收它的隐状态|
|时间尺度|块内、回合内、跨回合、跨任务、终身|同一场景下多次尝试可以都在一个 episode 内。跨任务泛化可能完全靠离线学得的权重|
|学习机制|固定策略推理、监督微调、偏好优化、强化学习、测试时训练、持续学习|在线写文本与在线更新参数分开。预训练学过“写”不等于部署时不断更新训练参数|
|效用|重建、检索、推理、动作预测、失败恢复、跨任务迁移、长期累计改善|动作误差降低可能不改变成功率。平均成功提高也可能来自对初态或时间的捷径|

Episodic、semantic、procedural、working 描述**内容或用途**。例如一条“第 3 次拉动后门打开”的记录是情景，把它归纳成“该门向左开”是语义知识，把“先抬起再左移”组织成可执行步骤是程序。当前选入上下文的任一种记录都能作工作记忆。它们可共用一个文本库，也可以分散在视觉缓存和神经状态中。

### 2.2　用同一记号拆开不同时间上的更新

设 $o_t$ 为观测，$p_t$ 为本体，$a_t^{cmd}$ 为已下发动作，$a_t^{exec}$ 为可获知的实际执行，$y_{t+1}$ 为结果，$M$ 为候选记忆。下面是**分析接口**。某篇论文没有的项在其专题图中省略。

$$
I_t=S(q_t,M_t),\quad r_t=R(q_t,M_t[I_t]),\quad
u_t\sim\pi_\theta(\cdot\mid o_t,p_t,r_t).
$$

$$
e_t=(o_t,p_t,a_t^{cmd},a_t^{exec},o_{t+1},p_{t+1},y_{t+1}),\qquad
M_{t+1}=U(M_t,W(e_t)).
$$

可以只保存 $e_t$ 的一个投影，在线语言生成甚至没有物理反馈。关键在于**到哪个时刻写者才可能知道这项事实**。生成动作时可写计划，下发时可写命令，接触后才能凭证据写完成。在回合边界定义 $M_{i+1,0}=B(M_{i,T_i})$，若 $B$ 恒为初值，测试时剩余的跨回合通道只能来自其它获准持久化的状态、环境或参数。还要区分输入序列表示、因果缓存与可版本化外库，三者都可以参与一次读操作。

<a id="agent"></a>
## 3　Memory in LLM Agents

### 3.1　从检索给定知识到主动改写

[RAG，Lewis 等，§2](https://arxiv.org/html/2005.11401v4#S2) <!--ref:rag--><!--anchor:section:2--> 将文档当作隐变量。序列版近似 $\sum_{z\in\mathrm{top}K}p_\eta(z\mid x)\prod_j p_\theta(y_j\mid x,z,y_{<j})$，token 版在每一步边缘化文档。可学习的检索器让生成损失偏向有用证据。一个实现即使做到精确检索，也可能从未把自己的经验写入索引。

从这里到可积累经验，有三项独立改变。

1. **谁决定写什么。** [Generative Agents、MemGPT / Letta](MEMORY_AGENT_STUDIES.md#context) 分别以事件和反思形成多层记录、以工具把工作区与存档分开。前者按重要性积累触发整合，后者允许反复搬入。递归摘要提高密度，也可能使推断升格成事实。存档和原始观察之间的指针决定能否纠正。
2. **经验能否抽象为可复用行为。** [Reflexion、ExpeL、Agent Workflow Memory](MEMORY_AGENT_STUDIES.md#context) 从同题反思走向跨题规则与可替换参数的工作流。[Voyager §2.2](https://arxiv.org/html/2305.16291#S2.SS2) <!--ref:voyager--><!--anchor:section:2.2--> 存可执行技能代码及其描述。[MemP](MEMORY_AGENT_STUDIES.md#memp) 在轨迹、脚本与更新之间切换。其 GPT-4o 在 ALFWorld 测试 77.86 对轨迹版 74.29，而 TravelPlanner 硬约束得分 9.76 低于无记忆 12.88。丢失例外条件会使高频经验干扰稀有约束。
3. **效用由谁给分。** [Memory-R1](https://aclanthology.org/2026.acl-long.583/) <!--ref:memoryr1--><!--anchor:section:3--> 让下游答案给管理动作反馈。公开训练入口另加格式项。[MemCon](MEMORY_AGENT_STUDIES.md#memcon) 在冻结的语言模型外学习记忆操作的表式选择，ALFWorld 完整 67.9%，仅 UCB 64.9%，固定 G-Memory 59.7%。后两项之间的差比全系统差更接近控制策略的贡献。部署中的访问计数、规则分数和文本可变，即使语言模型参数不变。

### 3.2　ACT + WRITE 为什么值得单列

[Xu 等的 RIME 技术文章，训练与结果](https://github.com/CMU-AIRe/RIME/blob/66874094b8a4b2ad944e64989c78aab0a263eb95/src/maintext/post.md#L45-L95) <!--ref:rime--><!--anchor:section:Training--> 让同一 Qwen3.5-4B 在一个任务流里分别扮演解题者和笔记作者。第 $t$ 题读取 $M_{t-1}$，执行产生轨迹，writer 重写成 $M_t$。后续使用整份新文本。此处以 $\bar r_{a:b}$ 表示窗口内平均任务分。

$$
R^W_t=g_t(\bar r_{t+1:t+K}-\bar r_{t-K+1:t}),\qquad
A^A_{it}=Z_t(r)_{i}+\beta Z_t(e)_{i},\qquad A^W_{it}=Z_t(R^W)_i .
$$

$g_t$ 为格式门，$e$ 由比较新旧笔记的评审给出，$Z_t$ 在同一任务位置的平行展开中标准化。**探索奖励进入 ACT。** 前窗包含刚完成的任务。即便两条流未来全相同，前窗分数较低的一条仍可得到更高写入回报。共同题序减少了任务难度差异，仍混有进入该位置的能力差异、后续改写及均值回归。它估计的是窗口内相对改善。要把效应归给单次写入，还需要同一检查点、同一起始记忆下的写入与跳过对照。

[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise) 给 curate 未来折扣回报，[CoD](MEMORY_AGENT_STUDIES.md#context) 将后果沿提示链传播。前者在相同 128 道题各只做一次时，按流长 2→6 的分组比较为 83.6%→87.5%，和相同问题多次尝试的 Pass@3 不是同一指标。RIME 的公开库为技术文章站点。训练算法、数据、评分器和可执行训练实现的可核实程度不同，详见[公式、代码行和反例](MEMORY_AGENT_STUDIES.md#rime)。

### 3.3　偏好、污染与长期成本

[2024 年的 sLLM 记忆摘要与更新研究 §3–4](https://arxiv.org/html/2407.06537v2#S4) <!--ref:sllmdpo--><!--anchor:section:4.1.2--> 由候选记录和自动构造的负例学习偏好。[MemoraX W1 技术报告 §2.3 前后及结论](https://arxiv.org/pdf/2612.37536v1) <!--ref:memorax--><!--anchor:section:2--> 先监督结构化写入，再用下游 QA 与长度惩罚的不同权重训练质量、效率两个 writer，并在离线设置研究定向 DPO 与双教师蒸馏。偏好优化依赖偏好标签覆盖哪些错误，长度约束鼓励少写，后续任务奖励关心保留下来的东西是否有用。三个目标并不等价。

[MERIT 表5，Mishra 与 Mishra](https://arxiv.org/html/2609.05441v2) <!--ref:merit--><!--anchor:section:5--> 在受控陈旧信息注入率 0.3、gpt-4.1-mini、三种子合并 180 个成对探测中，干净减污染的成功率差，检索为 0.33，摘要为 0.43，事实存储为 0.29。这里是人为污染条件，不能当成真实部署故障率。和 [LongMemEval 的 500 道题](https://arxiv.org/html/2410.10813#S3) <!--ref:longmem--><!--anchor:section:3--> 对照时，需要分辨找错旧版本、看见新旧记录却采信错误版本、回答正确却调用错误工具。记录时间、有效期、来源、覆盖关系以及拒答行为分别约束这些错误。

<a id="vlm"></a>
## 4　Memory in VLM and Multimodal LLM

历史图像可以在四个位置缩减。对一个 $T$ 帧、每帧 $P$ 个视觉 token 的序列，记视觉宽 $d_v$、解码宽 $d$。序列化视觉输入常经 $[T,P,d_v]\to[TP,d]$ 与文本拼接，实际 $P$ 随像素上限、时空合并和相机变化。预算应看进入各层的 token、需要重复编码的帧及保留状态，不能只算图像数。

|位置|机制与可追踪的证据|常见不可逆损失|
|---|---|---|
|读图前|[SVMemAgent](MEMORY_VIDEO_WORLD_STUDIES.md) 决定丢帧或替换槽。[Liu 版 MemVLN](MEMORY_NATIVE_VLA_STUDIES.md#n3) 越久远分辨率越低|未保留的瞬间或很小的远端目标，无法靠延长后端补回|
|视觉编码器内|[MEM](MEMORY_EMBODIED_STUDIES.md#mem)、[G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05) 把历史融合到当前视觉表示|不同时间的同位置融合后，身份、手部接触先后可能不可分|
|映射到语言空间前|[MA-LMM](MEMORY_VIDEO_WORLD_STUDIES.md#ma) 分别压缩视觉和查询库，[Wang 版 MemVLN](MEMORY_NATIVE_VLA_STUDIES.md#n4) 用空间与时间条件读出有界 token|固定查询数是输出宽度限制，未限制所有上游计算|
|解码器内|[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2) 直接输入采样视频和时间戳。[StreamingLLM 表2](https://arxiv.org/html/2309.17453v4) <!--ref:streamllm--><!--anchor:section:3--> 保留少数开头位置与近窗|前者受预填、位置及 KV 成本约束，后者改善流式稳定性，已逐出的中间证据不再直接可查|

视觉 encoder 的局部 patch 特征可以在视觉输入和预处理不变时缓存。经过时间注意力、与任务交叉融合或主干上下文化后，同一 JPEG 对应的特征还依赖前缀、时钟和位置。若时间戳按窗口起点重新编号，字面 token 也会变。这样可以命中图像特征缓存，却仍需重建主干状态。

[MemLens 表3和§4](https://arxiv.org/html/2605.14906v1) <!--ref:memlens--><!--anchor:section:4--> 把问答分为信息抽取、多会话推理、时间推理、知识更新和拒答。其纯文本 agent 以 BLIP-2 描述代图，比较同时包含了感知瓶颈。跨会话读图至少应分别解释原始证据可用性、候选召回和给定正确证据后的阅读能力。

<a id="vla"></a>
## 5　Memory in VLA and Robot Learning

### 5.1　哪一种历史能消除当前歧义

|歧义|有判别力的记录|论文及反例|
|---|---|---|
|目标被遮挡，起点不可见|原图、相机、时刻与对象身份|[EventVLA 表4](MEMORY_EMBODIED_STUDIES.md#eventvla) 在 RoboTwin-MeM 锚帧 18.0% 加事件写入为 75.2%，等预算视觉变化筛选 44.6%。RMBench 锚帧 67.8%，加写反到 66.7%|
|看见同样的桌面，不知已完成几次|有方向的前后状态、触发动作和已验证子目标|[EvoMem-VLA 表3](MEMORY_EMBODIED_STUDIES.md#evomem) 的 RMBench 完整 80.7%，去变化项 52.3%，去子任务 61.3%，两者去除 44.3%。该设置关闭关键帧库。视觉差分也可能编码相机运动|
|相同动作引起的物理响应不同|指令、实际执行、本体、动作后观测与时间间隔|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp) 用教师动作误差差距学习何时读。推块多次试探共享物性，六次尝试属于同一 episode。仓库缓存的动作预测与真实执行有别|
|指令已发出，物体没有按预期移动|结果证据和可否撤销的完成判断|[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem) 报 RoboMME 92.9% 混用例程。统一 π0.5 执行时为 80.9%，定时提交为 47.0%。[MEM](MEMORY_EMBODIED_STUDIES.md#mem) 的开冰箱恢复来自有纠正示教的反馈策略|
|任务完成后再次遇到同一物体|实例键、先前试探与验证有效的程序|[IOM](MEMORY_EMBODIED_STUDIES.md#iom) 直接测重复相遇。外观相似或物性变化会使旧程序失效。不能把 oracle 的操作节省当成实际 VLM 版|
|分布随连续训练任务改变|旧任务示例、阶段、梯度或性能历史|[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser) 用训练重放维护旧技能，评价最后一个检查点的旧任务能力。部署时逐回合写库是另一类学习|

### 5.2　记忆依赖可能是时间依赖

[Is Your Robot’s Memory Just a Clock? §5.4 表2](https://arxiv.org/html/2611.14488v1#S5.SS4) <!--ref:clock--><!--anchor:section:5.4--> 在任务进度不变时注入暂停或无效动作。PickXtimes 每条件 50 个配对回合，FrameSamp-Modul 的暂停条件由 47 次成功降为 16，MemER 式关键帧为 38→39。独立的 SimpleMemVLA 对照采用不同事件长度及隐藏事件基准，暂停 50→47，空动 50→38。不能把不同事件协议下的绝对值混排。关键帧也可能被貌似抓取的动作误导。**时间前进、像素变化和物理进度是三个不同信号。**

### 5.3　由同回合恢复到跨任务学习

[MemER、RAEM、DrillMem、EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5) 分别触及记哪一帧、以后读到它时如何分配信用、何时已有足够证据停止检索、何时可以提交子目标。RAEM 给被成功片段取回的帧分摊信用，解决了延迟问题的一部分。若所有入选帧都分到奖励，仍有冗余帧搭便车的可能。[SKIM](MEMORY_EMBODIED_STUDIES.md#skim) 让选择策略考虑成功和成本。它可以读评测前固定的历史库，也可以把筛选策略迁移到另一任务；两者都不足以断言评测时在持续写新经验。

[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts) 更接近部署时跨回合经验利用。它从历史成功中提取动作先验，再由当前生成策略修正。这个区别可以实际改变判断。若回放旧动作本身变差、条件化重采样变好，收益来自历史和当前状态结合。它仍然需要最初的成功、可信的结果判断和重复出现的条件，无法单凭成功库说明连续失败时也能恢复。

<a id="wam"></a>
## 6　Memory in WAM and World Models

**区分过滤、回忆与预测。** 历史可通过递归状态 $s_t=f(s_{t-1},a_{t-1},o_t)$ 帮助估计当前看不见的物体。未来预测关心 $p(o_{t+1:t+h}\mid s_t,a_{t:t+h-1})$。过去回忆关心 $p(o_{t-j}\mid s_t,j)$。若两种过去导致相同的未来，预测充分的状态可以完全丢失它们的差异。反过来，能复原过去的表面纹理也不保证能预测接触或决定动作。只有输入当前帧的条件视频生成器可以有预测能力，却没有可跨决策更新的记忆。

|模型|哪一项状态在决策后改变|训练约束与控制通路|证据可支持的命题|
|---|---|---|---|
|[DreamerV3](MEMORY_VIDEO_WORLD_STUDIES.md#dreamer)|递归确定项和后验随机项结合动作更新，训练回放库另存轨迹|重建、奖赏、继续信号与先验/后验约束，潜空间想象训练 actor 与 critic|不必重读原轨迹即可想象未来。训练回放与推理时的状态估计是两个对象|
|[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map)|每段完成后记录文本及 8 张**实际**结果图像|高层历史条件化语言与视觉计划，执行器以计划为条件预测视频、动作和进度|分段后执行端条件有界，计划端随历史增长。RMBench 九项 83.3% 对 LingBot-VA 77.1%，并非各项均领先|
|[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory)|64 个首帧锚点和 128 个宽 3072 的历史槽，跨决策写一次，去噪多次复用|过去、未来、动作三项流匹配，动作链可读历史。固定观察换状态可改变选择|回忆监督在作者的增量顺序中有效，状态能改变动作。换任务注入错误状态测的是破坏性|
|[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)|视频专家自己的状态刷新决定历史分辨率，下一帧预测误差触发额外局部存储|动作专家经交叉注意力和调制读事件，视频和动作分阶段训练|RMBench-Dynamic 58.8% 对去掉外生路径 50.8%。有动态扰动时的补益不等于所有新奇都能改善控制|

### 6.1　EM-WAM 的两个问题为什么不同

**内生路径问模型改写了什么。** 视频 DiT 中的递归层给出相对于旧状态的刷新信号。最近四块与重要旧块保留 120 个视觉 token，其余压到 4 个。动作推进、视角转移或一次普通抓取都可能触发大幅更新。**外生路径问现实与刚才的预测哪里不同。** 新证据抵达后才可算预测残差，超过校准阈值才保留局部区域，8 槽 FIFO 供动作支路读取。[方法、分位校准、实机及消融](MEMORY_EMBODIED_STUDIES.md#emwam) 显示事件缓冲按回合清空，误差分位的统计可以跨回合更新。

二者是操作性定义。机器人自身打滑可产生预测误差，外界持续而可预测的变化也可能不触发。阈值变化说明某些统计量会保留，尚不能说明上一回合的事件内容被取回。去除事件分支的对照同时改变可见视觉细节，均值差还不能唯一归因于识别了外因。模型若没有下一潜帧预测器，就缺少原始外生判据。

### 6.2　生成的未来只能作为预测

多步想象可以为规划提供反事实，真实环境仅给被执行分支的结果。若执行器中途重规划，把未执行的尾段写作经验会在下一次检索时形成虚假成功。MaP-WAM 使用真实图像更新完成记录，ReflexMem 用证据核验已执行事件，两者都把生成与观察分开。相似的原则可跨领域成立，部署所需的验证通路并不相同。

<a id="neural"></a>
## 7　Neural Memory and Hybrid Recurrent-Attention Architectures

### 7.1　谁持有可变状态

以下按每层、每样本估算。忽略 batch、头组和常数，$L$ 为保留长度，$w$ 为局部窗，$m$ 为记忆槽数，$d$ 为宽度。复杂度指状态量或显式查询代价，不等于墙钟延迟。

|机制|随流变化的量|读写与增长|最容易误判之处|
|---|---|---|---|
|[Transformer-XL](MEMORY_NEURAL_STUDIES.md)、[RMT](MEMORY_NEURAL_STUDIES.md#rmt)|前段隐状态，或专门的读写 token|前者复用截断历史，后者跨段传 $m d$ 个数，段内仍需注意力|段长、注意力跨度和反传跨度可不同|
|标准因果 KV、[Memorizing Transformers](MEMORY_NEURAL_STUDIES.md#mt)|每个被保留的位置，或某层的外部键值对|标准路径随 $Ld$ 增长，外部库另付索引和近邻召回开销|精确查保留位置不等于恢复原图。近邻漏召回不能由读头补救|
|[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)、[Gated DeltaNet](MEMORY_NEURAL_STUDIES.md#gdn)|核特征累积与归一化项，或关联矩阵和局部卷积状态|固定形状矩阵约 $d_k d_v$，Infini 另有段内注意力|压缩后无法直接删除某一条记录或保证精确回读|
|[TTT](MEMORY_NEURAL_STUDIES.md#ttt)、[Titans](MEMORY_NEURAL_STUDIES.md#titans)|每个流内的小模型参数，后者还带梯度动量|内层学习更新，存储与快参数规模有关，分块改变并行性|有梯度写入并不保证跨独立会话保留参数|
|[持久参数记忆](MEMORY_NEURAL_STUDIES.md)|训练决定的向量或键值参数|测试固定，输入改变读权重|常驻不等于对新经历可写|

### 7.2　从同一关联误差看三种写法

若 $S\in\mathbb R^{d_v\times d_k}$，令 $\bar S_t=\alpha_t S_{t-1}$。忽略归一化、输出门、头扩展与局部卷积，[GDN](MEMORY_NEURAL_STUDIES.md#gdn) 每头的核心是

$$
S_t=\bar S_t+\beta_t(v_t-\bar S_t k_t)k_t^\top,\qquad y_t=S_tq_t .
$$

在 $\bar S_t$ 上对 $\tfrac12\|S k_t-v_t\|^2$ 走一步，正好得到这个残差外积。实现只需张量运算。新样本也会改变其他非正交键的读出，改变量正比 $k_t^\top q$。多个事件共享相似键时，逐次改写可能覆盖身份。

[Titans 的正式版与预印本](MEMORY_NEURAL_STUDIES.md#titans) 可把线性表替换为非线性 $M$，对关联损失求内层梯度，学习步长、遗忘和历史动量。MAC 把记忆读出作为上下文，MAG 平行融合，MAL 串联。即使把它限制成线性，梯度在衰减前还是衰减后计算、是否带动量、块内是否共享参数初值都会影响等价性。[TTT](MEMORY_NEURAL_STUDIES.md#ttt) 则明确把隐状态看成对当前序列做自监督学习的模型。三者都有训练得到的慢参数。只有明确保留哪些快状态以及在新任务能否正确读取，才能讨论跨回合持续学习。

### 7.3　混合主干的成本与一致性

交替堆叠两类层时，递归层单步状态有界，全注意力仍对保留长度付费。长度为 $L$ 的已有前缀再预填 $u$ 个位置，显式全注意力的交互项约 $uL+u(u+1)/2$。只变末尾时可复用前缀，改写很早的记录会使后续表示和递归状态同时过期。有界 KV 加递归状态也不能自动解决这点。一个层的输出是另一个层的输入，删除可寻址项与消除这条记录产生的一切影响具有不同语义。第 11 章给出公开实现中的具体例子。

<a id="reviews"></a>
## 8　Detailed Paper Reviews

这组附卷是正文的逐篇技术部分。每张核心卡从出处、问题、数据流、表示、生命周期、训练、推理、实验到独立评价展开，代码在对应卡或同卷代码表中。编号沿用阅读清单，方便回查。每篇只对有依据的组件给出形状和超参数。

|问题|直接跳转到原文、图、公式和证据|
|---|---|
|原生上下文如何进入动作|01 [LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1) · 02 [SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)|
|谁决定读、写、确认|03 [GMP](MEMORY_EMBODIED_STUDIES.md#gmp) · 04 [RIME](MEMORY_AGENT_STUDIES.md#rime) · 05 [ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem) · 06 [SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)|
|如何保留动作所需证据|07 [Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act) · 08 [EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem) · 09 [EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla) · 10 [MEM](MEMORY_EMBODIED_STUDIES.md#mem) · 11 [MemoryVLA](MEMORY_REPRESENTATION_STUDIES.md#memoryvla)|
|预测偏差和上下文选择|12 [EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam) · 13 [SKIM](MEMORY_EMBODIED_STUDIES.md#skim)|
|如何形成、调用和修改内部记忆|14 [CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem) · 15 [VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem) · 16 [Titans](MEMORY_NEURAL_STUDIES.md#titans)|
|怎样复用程序或管理经验|17 [MemP](MEMORY_AGENT_STUDIES.md#memp) · 18 [MemCon](MEMORY_AGENT_STUDIES.md#memcon)|
|基准能识别什么|19 [RoboMME](MEMORY_ROBOMME_STUDY.md#robomme) · 20 [RMBench 与 Mem-0](MEMORY_BENCHMARK_STUDIES.md#rmbench) · [任务重叠与差异](MEMORY_BENCHMARK_STUDIES.md#two)|

扩展链路包括 [两篇同名 MemVLN 及 G0.5](MEMORY_NATIVE_VLA_STUDIES.md#n3)、[跨会话视觉与长视频](MEMORY_VIDEO_WORLD_STUDIES.md#ma)、[WAM 的计划与回忆](MEMORY_VIDEO_WORLD_STUDIES.md#map)、[SkillRise 与程序智能体](MEMORY_AGENT_STUDIES.md#skillrise)、[跨实例读取](MEMORY_EMBODIED_STUDIES.md#iom)、[动作引导与参数回放](MEMORY_TRANSFER_STUDIES.md)、[循环与神经状态](MEMORY_NEURAL_STUDIES.md) 和[持续学习与情景控制](MEMORY_TRANSFER_MATRIX.md#continual)。

<a id="code"></a>
## 9　GitHub Code-Level Technical Analysis

**Paper Claims** 为文中方法及作者结果。**Repository Implementation** 是所列 SHA 的静态控制流。**Verified Behavior** 专指在指定环境实跑并有可核对输出的行为。本报告第三栏均为未执行。下表给出最可能改变复现结论的差异。精确文件、SHA、类、行号和形状见链接所在的源码表。

|从论文题目很难知道的事|源码层面的证据|对结论的影响|
|---|---|---|
|“缓存”是否覆盖全部工作|[SimpleMemVLA 的 PipelinedKVRunner 与计时](MEMORY_NATIVE_VLA_STUDIES.md#n2) 区分预填、恢复和返回前重建，默认配置与管线路径分开|单个计时器的下降不等于端到端更早交付下一段动作|
|读门关闭时历史是否存在|[GMP 的历史队列与去噪步](MEMORY_EMBODIED_STUDIES.md#gmp) 保留预测动作，开门时才加历史残差|检索命中的可能是当时计划、后来未完整执行的动作|
|训练库与部署库的写入内容是否一样|[MemoryVLA 原始和扩展配置](MEMORY_REPRESENTATION_STUDIES.md#memoryvla) 的 update_fused 不同。[Mem-0](MEMORY_BENCHMARK_STUDIES.md#rmbench) 用 detach 的旧特征，执行器拼接次序也需按代码|论文图无法替代权重所依据的配置。截断梯度会改变可学习的写入信用|
|开源代码是否覆盖相同硬件与任务|[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla) 提供仿真链路，真机换主干。[RMBench](MEMORY_BENCHMARK_STUDIES.md#rmbench) 补发 M1 联训权重|可以审阅仿真机制，不能直接复现原实机或单任务主表|
|训练入口是否真的实现论文目标|[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem) 有阶段二变量作用域与单样本归一化问题。[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem) 有导入路径与训练轮数差异|脚本存在不足以确认 GRPO 有非零更新或特定命令可运行|
|用置换、拼接还是重算恢复状态|[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory) 在多次去噪期间复用条件。[Ora](#ora) 对文本与动作轮采取不同的保留策略|比较内存消耗须指明统计的是长期状态、工作区、草稿状态还是峰值|
|有无可检查的模块实现|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)、[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)、[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)、[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam) 的公开材料主要是说明或站点|报告中的这些流程图是论文方法复述，不能据此声称读过对应训练器|

对同一个仓库也应沿着 **配置 → 数据时序与切分 → 写入张量及梯度 → 检索和掩码 → 损失 → 权重载入 → 在线清理 → 评分分母** 逐段判断。一个子路径可追踪时，其他路径仍可为未核实。完整导航见[论文—机制—训练—架构—代码索引](MEMORY_PAPER_CODE_INDEX.md)。

<a id="comparison"></a>
## 10　Cross-Paper Architecture Comparison

[16 维架构矩阵与独立排序](MEMORY_ARCHITECTURE_MATRIX.md)按原模型发生的计算排列。[迁移矩阵](MEMORY_TRANSFER_MATRIX.md)另列进入实时统一动作流后会改变的条件。下列十个问题适合在两张表之间来回查。

### 10.1　同用 Qwen3.5，历史、推理和动作各自走哪条路

|接口|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)|[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)|
|---|---|---|
|保留什么|4B，俯视相机按 2 Hz 追加，当前腕图、本体、子任务和动作属临时后缀|4B，采样出带时间戳的有界原生视频，按决策需求构造输入|
|混合缓存|论文描述记录 KV 有效长度及 GDN 卷积与矩阵，再回滚临时部分|代码有管线版前缀预填、恢复和重建。不能把可选路径当所有配置的默认行为|
|推理监督|并行推理位置有监督，预测的每个词不逐一回填。主干另产子任务|生成子任务，词嵌入和上下文隐状态进入动作条件|
|动作责任|离散 OAT 组间 AR、组内并行。RoboMME 离散 25.5%，独立连续头变体 43.2%|独立 DiT 流匹配生成连续段。换历史可改遮盖目标和计数|
|代价证据|单 H100，已缓存 258k 视觉 token 的一次决策 381 ms，百万 824 ms，全重算百万约 370.6 s|RoboMME 主模型 88.3%，取 8 帧 31.5%，压到 64 token 22.6%，16 token 递归 20.6%。端到端时间还要看前缀准备与队列|
|尚未隔离|同一动作接口、同一监督下全历史的边际价值|检索同时丢时间戳与顺序，递归反传只有四次决策。尚不能把全部差距归给压缩|

原生上下文的优势是沿用已学会对齐时空和语言的路径，仍需采样和选相机。专用模块可以把长期输入成本与当前动作解耦、做逐项撤销或跨回合索引，但会新增写入监督和不可逆瓶颈。**双方都有真实操作结果，双方都没有据此证明全模态逐 token 推理和动作共享完全相同的在线保留协议。**

### 10.2　GMP 与 RIME 的学习对象

[GMP](MEMORY_EMBODIED_STUDIES.md#gmp) 用有、无记忆教师的留出动作误差，经平滑并以 $\delta_{off}>10\delta_{on}$ 产生读门标签。冻结已校准门后重训策略，目标是避免当前动作被无关历史带偏。若两个教师都错，相对优势也可能不值得依赖。[RIME](MEMORY_AGENT_STUDIES.md#rime) 用后续题目的相对回报学习**写什么**，并用探索项改变 ACT 采集到的信息。若演员从不探查导致失败的条件，再好的写者也只能整理相同的失败。GMP 的训练标签无需未来任务，RIME 的未来得分也不说明哪个动作 token 应该读。

### 10.3　三个连续接口为什么不应互换

|方法|形成监督|利用监督与证据|
|---|---|---|
|[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem)|检索图文经同源 VLM、LoRA 和 Q-Former，每个条目 8 个连续向量。三条是 24 个，十条是 80 个|冻结读者，以答案损失调整编码端，证明压缩后可用于 QA。没有新物理交互写入|
|[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem)|短视觉和长语义表示由查询及形成器生成，第一阶段固定调用侧|第二阶段固定形成侧，以增益和反事实项训练何时调用。主文和附表 token 数存在差异，公开训练链有缺口|
|[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)|多粒度视窗解决覆盖，QA 和关键帧 DINO 重建约束内容|再联合流匹配训练控制读取。RoboMME 512 槽 49.88%，1024 槽 42.75%，同任务错配历史 16.13%。错配表明依赖，与等预算净收益是不同问题|

### 10.4　四种时间证据

[MEM](MEMORY_EMBODIED_STUDIES.md#mem) 把已完成的语义进度写进语言，局部动作靠视频，15 分钟是整项任务跨度。[EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem) 把有序观察对的变化与源状态一起送进策略，保留变化方向但不保证变化由当前动作引起。[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla) 预测未来事件概率，等画面实际到达才保存视觉证据。[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam) 额外保留违反预测的局部事件。一个按时发生且必需的提示可以是好关键帧，同时惊讶度极低。

### 10.5　结构化状态与原证据

[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm) 先从指令决定监控关系、指代、进度或路线，再回当前视野定位。其 RoboMME 平均 67.17%，但 StopCube 为 0%，Recent32 为 41.3%。一次写入的离散事实未必含精密时机。[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem) 让 CPU 程序高频检测，必要时经验证器提交，状态触发低频子目标读取。[SKIM](MEMORY_EMBODIED_STUDIES.md#skim) 保留原记录、按请求选择图、文和动作反馈，经验路 $\rho_M=1$，使用预先固定的经验。该路没有动态压缩或在线累积验证。

### 10.6　MemoryVLA 的读者为何不能原样搬入 AR

[MemoryVLA 与 MemoryVLA+](MEMORY_REPRESENTATION_STUDIES.md#memoryvla) 对感知和认知分别检索、门控、整合。当前问题可用当前特征查询历史，这个前提可迁移。原版认知条件还与去噪时间结合，动作专家在整块带噪轨迹上反复读取条件。AR 解码当前码时还看不到未来真值码，去噪时间也没有直接对应量。把同样的条件放在共享主干可能同时改写语言选择、动作路由和后续状态。即使离线误差相同，二者也不构成同一种记忆干预。

### 10.7　Titans 与 GDN 到底更新什么

[第 7 章](#neural) 给出线性关联特例。GDN 写入是带衰减的残差外积，推理无需更新主干投影。Titans 的快模型可有多层非线性和梯度动量，常驻前缀另由慢训练得到。测试时两者皆可随样本而变。只有 Titans 内层明确以优化器式规则更新可写模型，二者都不能仅凭此属性声称发生了跨任务学习。

### 10.8　哪些结果越过了回合边界

|真正的独立单位|肯定和限制|
|---|---|
|同题、同环境、多个 trial|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp) 六次推块共享摩擦，末三次全对才算成功。MEM 的纠错和 RMBench 的反复试探也允许同一任务内保留信息|
|回合内长历史|01、02、05–12 的主记忆测量及两个基准的默认协议。EM-WAM 的跨回合阈值统计单列。SKIM 读取固定经验不属于自写历史|
|独立控制回合、共享实例或任务|[IOM](MEMORY_EMBODIED_STUDIES.md#iom) 检索同一实例的程序。[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts) 用前面测试回合的成功片段影响后续采样。范围均受实例与任务重复限制|
|连续语言任务|[RIME、SkillRise](MEMORY_AGENT_STUDIES.md#rime) 用新任务给旧笔记反馈。[MemP、MemCon](MEMORY_AGENT_STUDIES.md#memp) 在库与控制器层面复用经验。其任务、裁判及历史权限各不相同|
|连续参数训练|[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser) 用旧示范影响新权重，测试最终策略的遗忘与转移。不能归为冻结执行器的部署期学习|

### 10.9　什么程度的结论能从结果推出

**降低 token 或提高问答命中**有 MA-LMM、CoMEM、SKIM 等证据，SKIM 还报告了闭环成功与退化条件。**改变同一任务的动作**有 SimpleMemVLA、Mem4Act、WorldMemory 的历史干预。**下一回合执行更好**在 IOM 和 Retrieve-then-Steer 的特定协议有依据。**通过训练提高未来写入的效用**有 RIME 与 SkillRise 的语言任务证据。**更新参数后仍保留旧技能**需看连续训练曲线。PHASER 在 LIBERO-Long 的 OpenVLA-OFT 终态 85.8%，MIR 为 82.2%，二者 NBT 都为 10 个百分点，终态差异不能解释成更少遗忘。[对应实验](MEMORY_TRANSFER_STUDIES.md#phaser)。

### 10.10　仿真、实机和语言评测

- 清单中有物理机器人实验的策略包括 01、02、03、05、07–13。另有 RoboMME 的四项实机子集和 RMBench 的三项 X-One 测试，均不能视作整套仿真任务的真机重复。具体平台与次数见[各卷](#reviews)。
- SimpleARM 的主结果来自仿真。扩展对照中 MaP-WAM 和 PHASER 的上述主要比较也是仿真。IOM、Retrieve-then-Steer、WorldMemory 另有物理操作证据。[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map) 也在 Franka 上测试了两项各 50 次，成功率分别为 88% 和 68%。
- RIME、CoMEM、VisMem、Titans、MemP、MemCon 所述实验不构成真实机器人控制验证。Embodied 文本环境、视觉 QA 与物理机器人分别列示。

<a id="ora"></a>
## 11　Ora / ROMA Architecture Analysis

### 11.1　四个接口层次

这是描述计算图的分类，四类允许包含关系。Omni-Action 以 [Amazon FAR 的 Ora 定义](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/README.md#L3-L21) 为案例。不能把所有自回归机器人都称为 ROMA。

|系统|谁产生最终动作|记忆能直接改变什么|
|---|---|---|
|VLM + 独立专家，如 [π0 §III](https://arxiv.org/html/2410.24164v4#S3)|条件流匹配专家生成连续轨迹|可仅调制动作专家，语言层未必读到该信息|
|AR action token，如 [OpenVLA §3](https://arxiv.org/html/2406.09246v3#S3)|同一语言解码器逐维选离散桶。OpenVLA 以训练动作各维 1%–99% 分位内的 256 桶为例|输入历史直接影响离散选择。离散动作本身没有保证推理文本也被建模|
|统一推理与动作，如 [ECoT §3](https://arxiv.org/html/2407.08693v3#S3)、[G0.5 论文默认路径](MEMORY_NATIVE_VLA_STUDIES.md#g05)|同一模型可把文字推理和动作词元串起来|语言可能是动作中介，也可能只提供辅助监督。G0.5 的公开轻量配方另有关闭 CoT 的连续路径|
|实时 Omni-Action 案例 [Ora](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/docs/workflows/trt-inference.md#L24-L34)|首码选择文本轮或动作轮，统一可继续的流内输出动作码，控制器消费连续段|在保持控制供给时决定何时思考与行动，前面每类输出的可见期限也可不同|

**状态与证据范围。** [官方公开快照 271f4018608ea1419305c42513d46b7802dfeba5](https://github.com/amazon-far/Ora/tree/271f4018608ea1419305c42513d46b7802dfeba5)、[项目页](https://ora-omni.github.io/)、[BF16 模型卡](https://huggingface.co/Amazon-FAR/Ora-BF16)。官方称 9B、单流、最长 1M token、约 5–10 分钟、30 Hz 双臂控制、每次决策预算约 167 ms，提及机器人数据及 on-policy RL。[训练与强化学习段落](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/README.md#L95-L101) 仍为待发布。当前公开材料缺少可审计的实际训练批次、RL 奖励、策略梯度、数据切分、长上下文训练日程或实机尾延迟分布。对具体控制流的判断以下述 TRT-LLM 路径为准。

### 11.2　从三路相机到下一次观察

~~~text
相机帧、任务文本、可选机器人状态、测量时刻 t
   ↓ 观测编码，时间/高度/宽度位置，装载该会话的两类状态
Qwen3.5 系视觉语言主干
   ├─ 递归层，卷积短窗 + 关联矩阵，动作轮与文本轮均推进
   └─ 全注意力层，已保留前缀 + 本步临时 K/V
   ↓ assistant 第一个合法 token
   ├─ think 或可选任务结束 → 文本路径 → 保留该轮上下文
   └─ 合法首动作码 → 共 5 个 FSQ 码 → 解码、反归一化 → [5,20]
                                                ↓
                动作发布，临时注意力历史逐出 → 控制、IK 和环境反馈
                                                ↓
                              下次相机与本体测量，未自动生成成功标签
~~~

[观测编码](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L278-L288) 按相机键组织图像并允许状态内容。[多模态位置构造](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/qwen3_5/mrope.py#L32-L123) 区分普通位置和视觉时空网格，[流式代码](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L491-L502) 使用相对位置的最大值计算跨度。一个图像段的 token 数、旋转位置跨度和相机采样时钟因此不能相互替代。换图像分辨率、时间布局或改写前面的视觉记录，都可能使旧状态失配。

[预设](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/playground/presets.py#L7-L26) 的 abc-sim 用三路 450×600 和 lockstep，real 用头部 540×960、两腕各 360×640 和实时时钟，允许推理后复用观测。公开默认 FP8、context 131072、max_text_tokens 2048。**默认运行窗、宣称最大窗和累计处理量是三个数。** [启动器参数](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/scripts/export/serve_trt.sh#L39-L45) 可覆盖运行容量，[后续标志](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/scripts/export/serve_trt.sh#L81-L82) 启用递归近似、会话复用与固定容量状态填充。不能以 1M 宣称计算默认常驻显存，也不能由 131072 推断训练只见过这么长的序列。

### 11.3　混合状态的形状、开销和读语义

[Qwen3.5-9B 公共基座配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) 给出宽度 4096，32 层中每四层一次全注意力，即 24 层线性和 8 层全注意力。全注意力 16 个查询头、4 个 KV 头、头维 256。线性部分 16 个键头、32 个值头、每头键值维均为 128，卷积核长 4。视觉 patch 16、空间合并 2。基座位置上限 262144。**这些是基座参考值**，未逐字段核得 Ora 导出权重的最终层配置与长窗扩展方式。以下是条件估算。

|状态|实现及读取方式|按基座形状的每会话估算|
|---|---|---|
|GDN 卷积与矩阵|[初始化](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L2403-L2419) 为 `[1,conv_dim_per_tp,kernel-1]` 和 FP32 `[1,v_heads_per_tp,dv,dk]`。[单步推理](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L2777-L2827) 先 causal conv 更新，再由融合核改写矩阵|矩阵 $24\times32\times128^2\times4$ 字节，即 48 MiB，未含卷积。数值随序列而变，形状不随长度变|
|全注意力 KV|各头在合法历史上按 $\mathrm{softmax}(qK^\top/\sqrt{d_k}+\mathrm{mask})V$ 读出。缓存是上下文化投影，不含完整原图|若 KV 为 BF16，$8\times2\times4\times256\times2$ 字节，即 32 KiB/常驻 token。131072 个位置为 4 GiB，若真常驻一百万位置约 30.5 GiB|
|会话外经验|[会话快照](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L2111-L2165) 保存兼容会话可恢复的状态与计数|不提供跨任务检索器、成功判断或跨用户知识库的证据|

估算为各分片逻辑总量，不含权重、草稿模型、并发、图捕获、碎片、临时激活和状态备份。权重量化格式也不自动决定 KV 精度。全注意力允许逐位置读，但只对仍获准保留的位置有效。GDN 的压缩可能使很久以前的输入继续影响结果。称前者为长期、后者为短期，会错过实际存活边界。

### 11.4　统一解码与动作契约

1. [TurnRoutingCfg.route / validate_action_tokens](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/turn_protocol.py#L62-L78) 检查第一个 assistant id。think 或允许的 task_done 走文本路径，首槽合法动作 id 走动作路径，非法开头抛错。[后端词元定义](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L1134-L1165) 另有文本结束标志。统一序列允许直接行动，无需每次先生成一段思维文本。
2. [GroupedFSQ](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/tokenizers/fsq/quantizer.py#L11-L59) 有界化并取整各标量，按混合进制组合，若每维有 $L_j$ 级则离散空间大小为 $\prod_j L_j$。[权重加载](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/tokenizers/fsq/loader.py#L130-L154) 核对文件、严格加载并冻结。[期望配置](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/tokenizers/fsq_action.py#L116-L129) 宽 512、编解码各 4 层、8 头、5 槽，每槽 4096，偏移全为 0。[generation_schedule](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/tokenizers/fsq_action.py#L444-L466) 在基础词表之后给每槽合法范围，非循环，不另发动作停止码。
3. [解码器](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/tokenizers/fsq_action.py#L348-L381) 把码组还原为归一化连续段，[适配器](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/qwen3_5_action/adapter.py#L150-L169) 反归一化成 BaseAction。这里复用 FMVLAAdapter 的数值工具，无法据类名推出还执行流匹配。**五个码共同描述一个段**，没有依据把第 $j$ 个码直接标成第 $j$ 帧的姿态。
4. [官方策略契约](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/docs/workflows/trt-inference.md#L24-L34) 以时刻 $t$ 实测姿态为锚点，预测 $[t+5,t+10)$ 的五行。每行左右臂依次为 3 维位置增量、6 维旋转增量和夹爪，共 20 维，零基下标 9、19 表示夹爪，0 开、1 闭。世界系旋转为 $R_{goal}=\Delta R\,R_{anchor}$。[实机对齐](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/docs/real-alignment.md#L7-L18) 说明逆运动学与连续控制如何消费该段。

**读时与写时相差不止一次推理。** 若当前 chunk 改变了目标位置，$t+1$ 到来的画面通常还不是这条新计划的结果。连续动作、被覆盖的尾部、执行的实际时段和姿态测量必须分开解释。否则简单的前后图像差就会把上一个命令的成败归给刚刚生成的五个码。

### 11.5　一个最小状态追踪例

[可见期限与 kept-set 定义](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/qwen3_5/eviction.py#L293-L348) 对普通因果掩码再加一条条件。当前步可读同一步已发生位置和此前保留的位置。持久轮的用户与助手均不设过期，临时观察和动作分别为 lifespan 1、0。[间隔位置分配](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/models/qwen3_5/eviction.py#L387-L401) 在新步回到已保留前缀末端。位置可复用，已经执行的递归更新没有因此反转。

令 $P$ 是保留前缀，$A$ 是含观察的动作轮，$T$ 是后续文本轮，$F$ 表示实际主干的状态推进。下表是按实现推导的逻辑例子，没有采集运行日志。

|轮末|未来可由全注意力直接访问的区域|递归状态|意义|
|---|---|---|---|
|初始|$P$|$S_P$|两种通道均已有上下文|
|动作轮完成|$P$|$S_A=F(A,S_P)$|A 的 K/V 不再直接可见，影响可留在矩阵与卷积中|
|再完成文本轮|$P,T$|$S_T=F(T,S_A)$|T 的上层 K/V 也可能已受 A 影响。因此从头只重放 P,T 未必恢复原状态|
|完整 reset|逻辑空|重置|同一块显存下次可复用，不能把内存池当经验继承|

对应代码有三处分工。

- [graph_runner](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/graph_runner.py#L1310-L1349) 的推测分支在动作可用时允许回调发布，记录实际步进，结束为 `evict`。走文本时恢复备份的 GDN，重做前缀，再解码并 `preserve`。这是避免推测分支污染获选路径的回退。与 LongContextVLA 每个临时决策后恢复历史主干状态的语义不同。
- [KV 计数](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L1037-L1050) 与 [finish_turn](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L1730-L1751) 提交保留长度或撤去临时段，并更新位置。没有在动作轮末重置 GDN。[调试字段](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L2100-L2116) 分别给出 resident_tokens、physical_tokens、action_inference_ms、turn_ms 和 finalize_ms。逻辑逐出也不保证底层分配立即归还。
- [EpisodeSessionActor](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/session.py#L178-L266) 协调进行中的请求和 reset，[代际检查](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/session.py#L288-L320) 区分旧回合返回值。[后端复位](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L2129-L2160) 与 [运行时 reset](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L2274-L2318) 涉及在途工作、递归、注意力、位置和验证状态。[就地清零](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/trtllm/_runtime.py#L617-L623) 与重新分配都可实现逻辑隔离。兼容快照供同一会话续接，不等于下一回合学会了取舍旧经验。

### 11.6　实时部署的约束来自哪一条路径

[发布与部署说明](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/README.md#L11-L60) 区分策略和 DFlash2 起草器。草稿提议、策略验证，最终动作由策略负责。公开提供 BF16、FP8、NVFP4 等格式，另有不同服务后端。此处未验证它们的状态逐位等价性。[启动前检查](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/scripts/serve_qwen35_trt_streaming.py#L585-L626) 核验相机、归一化、动作时域与步幅以及适用的逐出配置。[后端发布路径](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L1933-L1988) 把输出交回流式服务，机器人或仿真端通过 WebSocket 消费。

30 Hz 对应约 33.3 ms 一行，五行覆盖约 166.7 ms。它约束的是持续供给和命令相对测量的有效时段。网络传输、相机编码、主干预填、可变长度思考、草稿验证、动作解码、控制端排队和 IK 不一定串行相加，关键是有没有越过**下一条需要新动作的时刻**。推理平均 160 ms 仍可能因某轮重建或排队而断供。仿真 lockstep 可以等待，现实中的物体不会等待。也不能把 167 ms 当成记忆模块独享的预算。

### 11.7　为什么语言工具调用的类比有边界

文本智能体往往有可以记录的调用参数、返回码和可重复环境。机器人生成了动作码，只能证明模型发出过意图。真实执行还受延迟、接触、控制跟随与其他物体影响。调用历史可在下一次请求中重排，实时递归状态已经吸收旧输入，回滚还必须保持物理时间的连续性。重置语言会话可以丢弃文本，重置物理回合还可能保留未恢复的位置、磨损和人类干预。把这些外部变化误算成模型记忆，会高估跨回合适应。

<a id="implications"></a>
## 12　Technical Implications of Existing Memory Research for Omni-Action Models

本章的判断是接口推论。迁移分类 A–E 及每项方法的证据范围见[技术迁移矩阵](MEMORY_TRANSFER_MATRIX.md)。技术在别处越成熟，越容易找到有解释力的对照。目标系统中的实际收益需要独立判断。

### 12.1　先辨认记忆应该改变哪个随机变量

假设 $r$ 是读出，$c$ 为已有上下文，$b$ 是首码决定的路由，$z_{1:5}$ 是动作码。按动作首码所属集合定义 $b$，可以把联合概率等价分解为

$$
p(b=\mathrm{act}\mid c,r)\ p(z_1\mid b=\mathrm{act},c,r)
\prod_{j=2}^{5}p(z_j\mid z_{<j},c,r).
$$

第一项可以是对所有合法首动作码的概率求和，无需有独立的路由网络。第二项是条件分布，不能把首码概率算两次。推理与动作共用表示意味着，历史既可能改善已选择动作的精度，也可能让模型多思考一轮而错过时机。只给真值动作路径打分看不到第一项的改变。

**交叉注意力与读门。** 在 GMP 中，查询是带噪整块动作，在 MemoryVLA 中，去噪状态能反复读取控制条件。AR 接口只有已知前缀，查询可用范围随槽位增加。首码前的门影响是否行动，首码后的门只能改后续码。门若在整段内变化，各码可能依据互相矛盾的证据。训练阶段给定正确前码的交叉熵、解码连续误差、闭环结果回答三个不同的问题。GMP 用生成历史加噪缓解分布偏移的动机可保留，具体噪声日程依赖扩散过程，离散码编号相邻也未必表示物理距离相邻。

### 12.2　同一条记忆注入三处，语义为何不同

|接口|直接作用路径|后续可见性与重算|
|---|---|---|
|原图、文字或连续前缀进入主干|像输入一样依序经过递归和全注意力层，改变后缀状态与位置|若在前缀中间插入，后面两种缓存都可能失效。连续向量还需匹配尺度、类型和位置|
|在某些全注意力层提供额外 K/V|当层查询直接读取，通常没有与该条目一一对应的主干递归写入|该层输出会影响更高层的 GDN。删掉外加 KV 仍可能留下间接影响。还需区分旋转前后键、掩码、头数和投影版本|
|外部 cross-attention 或调制读出|只对接入该读头的隐藏量直接起作用，可另行标明来源|注入点后继层及实际生成的 token 仍会携带影响。只在专用动作头可见的历史对文字 reasoning 未必可用|

三个接口即使提供同样数量的向量，也不具有相同的记忆容量、时延和删除语义。将相同前缀重复提交给递归层，可能让一条旧经验在每轮被重复学习。只在 KV 中追加条目又可能使早期层根本无法按该事实推理。

**Titans 与 GDN 共存。** 若二者都在读写，序列状态至少包含 GDN 卷积、关联矩阵、快模型参数和动量。惊讶度大的样本可以同时改写两条路径。一次恢复若仅还原权重却遗留动量，下一 token 仍会重新带入旧信号。两条路径同时增大容量的收益需要和状态字节、写入次数、梯度开销等量的对照区分。现有单路论文没有确定它们互补或冗余。

**SKIM 与不可直接回滚的状态。** 对无状态请求，选择器可以每次重新组装 prompt。对有状态会话，删掉中间记录有三种不同要求，分别为“不再直接查询”“从此不再产生新写入”“恢复到从未看见过它的状态”。第三种需要从修改点之前的兼容状态重算后缀，或有等价且可核验的逆更新。若过去的动作轮已逐出，只有保留文本甚至不足以重建未修改前的状态。即使能反事实重算，已发生的物理后果也不能撤销。

### 12.3　记住证据、结果或经验分别需要什么

|表示|适用条件|保留的歧义|
|---|---|---|
|原始历史|未来问题不确定、需复核空间细节和先后关系|帧多会引入过期图像和时钟捷径。被采样丢掉的瞬间无法靠长窗恢复|
|结构化记录或程序|任务谓词、主体和完成条件可验证|未建模关系、时机和姿态会丢失，错误合并难以恢复|
|潜在槽与神经状态|读取带宽受限，形成监督覆盖后续问题|压缩足够回答 QA 不保证足够控制。旧槽与新模型可能不在同一表示空间|
|参数与适配器|多个经验有共同规律，能承担训练和回归验证成本|难对单条经历追溯、撤销和归因，可能影响其他技能|

**State Delta 要保留因果顺序。** 有序帧对 $(o_s,o_u)$ 和条件变化码 $D(o_s,o_u)$ 能表达过去怎样变成现在。若想进一步把变化归因给某一动作，需标明测量参考系、相机时间、命令生成与实际执行区间、重规划覆盖、夹爪接触和本体变化。以第 11 章为例，离散码在整段上解码，平移以测量锚点为基准，旋转由矩阵合成。直接对码序号相减、把 6D 旋转坐标相减当作实际相对旋转，或把第一张后续图当作动作结果，都缺少相应几何或时间保证。外生事件或相机移动可以造成同类差值。

**RIME 的 ACT + WRITE 在物理任务中的边界。** 文本流可把相同题序并行展开，物理环境不能保证把接触状态复原成同一初值。ACT 的探索既有信息收益，也有时间、耗材和失败成本。WRITE 只能使用决策时已有观测与事后获准反馈，不能把任务结束后的评分伪装成动作时已经知道的事实。成败裁判若与写者共享误判，错误可能自我强化。任务难度漂移和人类帮助还会改变前后窗口得分。可比较的是相同交互成本下的未来表现，不能直接照搬语言题组归一化的数值尺度。

**情景与参数协同。** 可追溯的例外更适合评估逐条检索的价值，可重复规律适合讨论更新参数的长期效用。在同一数据权限下，把“读不读库”和“参数是否更新”分开，才知道改善来自记住了实例、形成了新能力，还是依赖两者的交互。若以 $J_{u,r}$ 表示更新位 $u$ 与读取位 $r$ 的回报，交互量 $J_{1,1}-J_{1,0}-J_{0,1}+J_{0,0}$ 可以为负，例如新权重已吸收偏好但旧库仍提供过时指令。[持续学习与情景控制的具体机制](MEMORY_TRANSFER_MATRIX.md#continual)。

### 12.4　30 Hz 条件下的三个时钟

|环节|真正受约束的量|只看平均模型延迟会漏掉什么|
|---|---|---|
|Writer|观察到达、物理结果可确认、记录可见的三个时刻|写得越早越可能把计划当结果。后台写入晚于下一决策时，模型仍读取旧版本|
|Reader 与 Controller|查询发起至依赖它的首码或动作必须发布的剩余时间|相机传输、检索失配回退、长推理、重建前缀和请求间争用|
|Policy Update|训练完成、参数可切换、历史缓存可兼容的时刻|后台更新也消耗带宽。半段切换模型或用旧参数生成的缓存继续推理，改变策略语义|

可以把一段的余量写成 $s_i=d_i-t_i^{ready}$，其中 $d_i$ 为控制端需要第一行新动作的时刻，$t_i^{ready}$ 为真实可消费时刻。相机、动作和写库各自有时间轴。并行时要按依赖关系取关键路径，报告 $P(s_i<0)$、连续断供长度、延迟分位数、读到的证据年龄、背景工作和资源峰值。提前计算能隐藏等待，也可能加大证据年龄。异步方案依赖回合代号、模型版本及明确的提交边界，旧回合的写操作即使迟到也不能越界。上述是解释延迟所需的条件，没有从 30 Hz 推导出所有组件必须每 33 ms 运行一次。

### 12.5　Memory Utility 的对象和反事实

**先明确要归因给读取、写入、策略更新还是完整系统。** 下式是本综述采用的估计目标。记 $J$ 为包含任务结果的未来回报，$x$ 为相同初始任务分布和已知历史，$c$ 为消耗向量，$\lambda$ 为有明确量纲的代价系数。若不具备合理换算，分别报告收益与成本。

$$
U_H(w\mid x)=\mathbb E\left[
\sum_{j=1}^{H}\gamma^{j-1}
\left(J^{w}_{i+j}-J^{skip}_{i+j}\right)
-\lambda^\top(c^{w}-c^{skip})\ \middle|\ x
\right].
$$

这里一次允许写 $w$，另一次跳过，后续都遵循相同的决策规则，允许轨迹因读取不同而自然分叉。这是写入的总影响。若固定后续轨迹只换输入，可识别局部预测敏感性，无法估计整个闭环收益。只在成功轨迹上比较读取次数还会引入选择偏差。

|要回答的命题|有区分力的比较|仍需警惕|
|---|---|---|
|有信息吗|相同当前观察配不同必要事实，比较无历史与提供正确事实|语言、初态、时钟、相机和任务编号泄漏|
|读到指定内容了吗|同事实换外观与换事实的差，配合重复执行的随机基线|任意扰动都可能破坏策略，跨任务乱换尤其容易分布外|
|读取有净收益吗|同一检查点、同一历史权限下读与清空，另列重新训练无记忆的强基线|清空可能超出训练分布。重新训练又改变了策略质量|
|能从上次学到吗|重置后保留或丢弃所指定的经验，比较相同尝试次数下的后续首试与整流回报|新任务变容易、环境未恢复、索引含未来测试条目|
|更好是因为写得好还是算得多|等输入、推理时间或交互成本下的替代写者、时间顺序和随机经验|一条经验的代价应计入失败采集、写入、维护和遗忘|

[2026 年干预研究 Beyond Success Rate，表 1](https://arxiv.org/html/2610.23372v1) 是一个重要反例。Shell Game 遮挡时 200 对，读库 73.5%、阻读 69.5%，差 4.0 个百分点，小于该研究设定的 10 点标准。另一个跨回合持久读取对照 200 对，保留和清空都为 90.5%，差的 90% 区间为 [−3.4, 3.4] 个百分点。训练过的插件在 500 对上读库 10.2%、空库 18.4%，差 −8.2 点，95% 区间 [−12.6, −4.0]。这些结果分别支持小幅净益、未检出改善与明确伤害。它们限定在该文检查点、读写方式和任务上，不否定其他系统的正结果。

### 12.6　跨回合评测何时可信

1. **定义独立单位。** 同局试探、重置后同实例、新实例、新任务依次分开。按物体、布局、任务模板和示范来源追踪重叠。训练、阈值校准与未来测试流之间不能透传答案。
2. **公布状态清单。** 每次 reset 说明环境、动作队列、随机数、KV、GDN、快权重与动量、外库、检索索引、阈值及模型权重各自去留。若环境保留已移动的物体，也要算作额外通道。
3. **控制经验的可用时刻。** 第 $i$ 题只能用此前已完成且可见的反馈，成功过滤器不得偷看未来。区分固定训练库、测试前缀在线库、跨任务更新和 oracle。首个成功前的零覆盖期也计入成本。
4. **按信息和资源匹配。** 无记忆、强原生历史、固定库、在线库、同权重清空与独立训练基线各回答不同问题。给定检索条数还需看分辨率、时间戳、算力、调参和训练监督。记录干扰、物性反转、旧标签失效及恢复。
5. **以任务流汇总。** 报告每次尝试的成功率、累计回报、相对同权重清空的累计增益、首试改善、恢复次数、退化任务、遗忘与成本。按独立物体、场景或任务流配对，给出多种子区间。不能把同一条轨迹的帧、同一检查点的多次解码或同一策略的相邻检查点当成独立训练。

<a id="open"></a>
## 13　Open Technical Problems

|证据强度|已有依据|仍然开放的问题|
|---|---|---|
|多项研究在各自协议支持|SimpleMemVLA、Mem4Act、WorldMemory 改变过去证据会改变选择。EventVLA、Mem-0 和 SKIM 在不同任务上都有收益差异或负例|怎样从任务歧义预判哪类信息必要，如何区分时间、感知和决策瓶颈|
|多领域同向，证据载体不同|RIME、SkillRise 可让后续任务反馈影响写作。IOM、Retrieve-then-Steer 可让前次经验影响下次真实或仿真行为|在同一个实时物理策略中，未来奖励能否可靠训练写者并提高未见任务成功率|
|单项或少量结果|EM-WAM 的刷新与意外双路径、SimpleARM 的类型协议、GMP 的离线门校准均有特定任务支持|收益在不同相机、非重复布局、未知谓词和持续扰动下是否保留|
|计算上可解释，尚缺目标系统证据|KV 逐出仍留递归影响有明确实现。完整前缀与单层 K/V 的计算路径不同|哪一种差异真正影响路由和物理效用，状态过期与额外容量分别贡献多少|
|尚无充分验证|长期部署可能同时保留外部经验并改变策略参数|在模型版本持续变化、旧知识冲突及真实时间约束下，是否还能稳定净收益并保留旧能力|

<a id="limits"></a>
## 14　Limitations of Existing Research

- **任务标签无法消除执行难度。** [RoboMME](MEMORY_ROBOMME_STUDY.md#robomme) 的 oracle 子目标与预测子目标差距、[RMBench](MEMORY_BENCHMARK_STUDIES.md#rmbench) 的真值结束器都说明系统可能卡在记忆之外。不同论文即便同名任务，也可能有不同起始种子、动作空间、成功条件或监督密度。
- **可得实现和评价对象经常错位。** 公开代码可能对应一个配置、一个平台或重训版。README、权重存在、复现特定数字是不同证据。若某项缺少训练细节或多种子波动，本文不据单次领先推断稳定优势。
- **长期二字常跨越不同时间尺度。** 长输入、同回合反复尝试、可访问固定笔记、测试时更新快权重和跨独立任务持续改进的证据门槛依次不同。大量样本来自可控的重复任务，尚不足以支持一般终身学习。
- **综述范围。** 这是截至指定日期的机制抽样与静态源码审阅。仅对可访问正文、版本和代码作肯定判断。未重训或计时，未核完整权重与运行依赖的逐字节对应。没有以团队内部报告或实验结果补全论证。[调研审计](MEMORY_SURVEY_AUDIT.md) 记录可追溯边界。

<a id="bib"></a>
## 15　Annotated Bibliography

[逐篇题录与 GitHub 索引](MEMORY_PAPER_CODE_INDEX.md) 包含清单编号、论文版本、正式出版依据、原训练方式及开源边界。以下按使用目的补充阅读次序，次序只表示技术依赖。

|查阅目的|建议对读的原始证据|
|---|---|
|区分能否记住、是否读取、是否受益|[RoboMME 表 3](https://arxiv.org/html/2603.04639v3#S5) 对比表示与接口，再用 [RMBench 表 II–III](https://arxiv.org/html/2603.01229v4#S5) 看移除不同层的代价，最后对照 [干预表 1](https://arxiv.org/html/2610.23372v1) 看净收益与区间|
|核算长输入实际成本|[LongContextVLA 图 6](https://arxiv.org/html/2612.03534v1#S5) 给出缓存后的长度曲线，[SimpleMemVLA 的预填实现](MEMORY_NATIVE_VLA_STUDIES.md#n2) 和 [Ora 的计时字段](https://github.com/amazon-far/Ora/blob/271f4018608ea1419305c42513d46b7802dfeba5/ora/inference/streaming/trt_backend.py#L2100-L2116) 说明端点不同|
|区分未来信用与记忆管理|[RIME](https://cmu-aire.github.io/RIME/) 看窗口差，[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise) 看实际回报传播，[MemCon](MEMORY_AGENT_STUDIES.md#memcon) 看管理操作，[MemP](https://aclanthology.org/2026.findings-acl.866/) 看程序修订|
|追踪某个状态究竟有没有更新|[GDN](MEMORY_NEURAL_STUDIES.md#gdn) 与 [Titans](MEMORY_NEURAL_STUDIES.md#titans) 对照写入方程，[RoboMME 的 RMT 与 TTT 调用](MEMORY_ROBOMME_STUDY.md#robomme) 核实前向内部更新与跨动作块持有的差别|
|分辨当前控制与参数学习|[IOM](MEMORY_EMBODIED_STUDIES.md#iom) 和 [Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts) 是推理期复用，[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser) 对照 [CLEAR、EWC、LwF](MEMORY_TRANSFER_MATRIX.md#continual) 是参数更新|

<a id="glossary"></a>
## 16　Glossary

|术语|本文使用的含义|
|---|---|
|ROMA / Ora|Realtime Omni Action Model 为目标范式，Ora 是公开案例。具体 token、时钟和逐出行为属于所查实现|
|VLA / WAM|视觉语言动作模型 / 世界动作模型。后者显式引入环境表示或预测，是否存在跨步记忆要看读写通路|
|AR / FM / DiT|自回归 / 流匹配 / Diffusion Transformer。前两项描述生成或学习方式，第三项是网络结构|
|FSQ / OAT|有限标量量化 / [Ordered Action Tokenization](https://arxiv.org/abs/2602.04215)。均可形成动作码，分组、顺序和编解码契约须逐模型核对|
|GDN / KV / MRoPE|Gated DeltaNet 关联状态 / 注意力键值缓存 / 多模态旋转位置编码。三者的数量和生命周期可不同|
|Prefill / Decode|处理给定前缀 / 在既有状态上继续生成。缓存重建、图像编码、网络传输是否包含在计时内需单列|
|Chunk / Turn / Trial / Episode|动作段 / 一轮输入和输出 / 一次尝试 / 有独立初始化和终止定义的任务回合|
|Episodic / Semantic / Procedural|带情境的经历 / 抽象事实 / 可执行程序。表示可为文本、向量、外库或参数|
|Consolidation / Eviction / Reset|整合条目 / 从当前可见集合逐出 / 恢复指定范围初态。逐出可寻址记录不保证消除所有影响|
|SFT / DPO / GRPO / PPO|监督微调 / 直接偏好优化 / 组相对策略优化 / 近端策略优化。方法名不说明奖励由当前还是未来任务产生|
|TTT / Continual Learning|测试时在当前流上学习 / 任务或数据分布接续变化下持续学习并考虑遗忘|
|Utility / Cumulative Gain|相对于明确替代行为的净贡献 / 任务流上相对指定基线的增量之和|
|TMC / Oracle|任务记忆复杂度 / 拥有策略部署时拿不到的真值信息的参照条件|

[返回结论](#summary) · [架构矩阵](MEMORY_ARCHITECTURE_MATRIX.md) · [迁移矩阵](MEMORY_TRANSFER_MATRIX.md) · [代码索引](MEMORY_PAPER_CODE_INDEX.md) · [审计](MEMORY_SURVEY_AUDIT.md)
