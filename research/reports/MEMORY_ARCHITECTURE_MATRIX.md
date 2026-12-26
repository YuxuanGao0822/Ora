# 架构比较矩阵｜记忆在哪一步改变后续行动

[主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [论文与代码索引](MEMORY_PAPER_CODE_INDEX.md) · [迁移条件](MEMORY_TRANSFER_MATRIX.md) · [核查记录](MEMORY_SURVEY_AUDIT.md)　｜　文献截止 2026-12-26

**最接近统一动作流的系统与最直接训练跨回合写入的系统分属两组。** [LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1) 的真机策略和 [G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05) 主路把推理和动作码放入同一混合主干。[RIME](MEMORY_AGENT_STUDIES.md#rime) 与 [SkillRise](MEMORY_AGENT_STUDIES.md#skillrise) 把后续题目的得分分给先前的写入或修订。[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts) 和 [IOM](MEMORY_EMBODIED_STUDIES.md#iom) 则直接比较了机器人下一回合能否从已有经验受益。这三种证据分别回答接口、信用分配和具身效用问题。

[按接口和训练查](#interface) · [按写入与读取查](#mechanism) · [按部署、重置与实机查](#evidence) · [按 Omni-Action 架构相似性排序](#similarity) · [按跨回合学习相关性排序](#relevance) · [交叉核读示例](#cases)

用同一行号连接三个窄表，合计 16 个比较维度。00 是参照系统 Ora，01–18 与必读清单同号。20 只收录 RMBench 的 Mem-0。X01–X30 为扩展，涵盖语义相近而目的不同的系统和基础算子。每行方法名链接到对应的原文、版本说明和已核查的代码证据。方法按主要实验配置归类，变体差异见附卷。两个排序均有并列，不能互相推导。

|基准不参与模型排序|能从协议读出的信息|与本表的连接|
|---|---|---|
|[19 · RoboMME](MEMORY_ROBOMME_STUDY.md#robomme)|16 项任务把时间、空间、物体和程序需求分开，横比 14 个记忆增强变体|同一环境可对照 01、02、05–08。样本、执行器、检查点与子目标上限需同时核对|
|[20 · RMBench](MEMORY_BENCHMARK_STUDIES.md#rmbench)|按需回看的原始观测数区分 M(0)、M(1)、M(n)。九项主表只含后两档|20 的首帧、滑窗和高层记录都能消融。12 另建 Dynamic，改变任务与执行时钟|
|[两者的重叠与差异](MEMORY_BENCHMARK_STUDIES.md#two)|“需要知道什么”与“需要查几次原始观测”可以交叉，同一档仍可含不同控制难度|同一任务名称、长度或成功率均不能保证可交换分母|

<a id="interface"></a>

## 1　模型、主干、动作接口与训练方式

对应 Model Family、Backbone、Action Interface、Training。AR 为自回归，FM 为流匹配，CE 为交叉熵，BCE 为二元交叉熵，SFT 为监督微调。训练列优先列记忆相关目标。免训指所加机制，无从推出其依赖的基座和工具没有接受训练。右侧 A、B 是后文的两项独立排序，灵活选读时可在此联查。

|编号|方法与出处|模型类型|主干|输出或执行接口|训练方式|[A](#similarity)|[B](#relevance)|
|---|---|---|---|---|---|---|---|
|00|[Ora](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora)|ROMA|Qwen3.5 混合|文本与 FSQ 动作统一 AR|官方提及 on-policy RL，训练代码待发|基准点|基准点|
|01|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)|VLA|Qwen3.5-4B 混合|真机组间 AR 的 OAT 码，仿真另有连续头|叙述、推理和动作监督|A1|B6|
|02|[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)|VLA|Qwen3.5-4B 混合|AR 子任务 → 独立 FM 专家|子任务 CE + 动作 FM|A2|B6|
|03|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp)|视觉运动策略|SigLIP2、扩散 Transformer|DDIM 连续块|动作 MSE、历史加噪、门 BCE|A5|B4|
|04|[RIME](MEMORY_AGENT_STUDIES.md#rime)|LLM 代理|代码域 Qwen3.5-4B 混合|AR 工具交互与另次 WRITE|ACT 与 WRITE 分组 RL|A6|B1|
|05|[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem)|分层 VLA|感知程序、可选 Qwen3-VL|模板或子目标 → π₀.₅ 或运动程序|验证 BCE + 辅助 CE，部分读者 LoRA|A4|B4|
|06|[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)|分层 VLA|冻结 Qwen3-VL、感知工具|修订子目标 → π₀.₅ GroundSG|新增层免训|A4|B6|
|07|[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)|VLA|SigLIP、PaliGemma、π₀.₅|FM 专家，逐层调制|先 QA 与特征重建，再联训 FM|A3|B6|
|08|[EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem)|VLA|仿真 Qwen3-VL、冻结 DeltaTok|直接或先 AR 子任务，MLP 连续块|条件重建 → L1、按路 CE/BCE|A2|B6|
|09|[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla)|VLA|仿真 Qwen3-VL，真机 π₀.₅|仿真并行 L1 回归，真机连续专家|动作监督 + 关键帧 BCE、教师退火|A2|B6|
|10|[MEM](MEMORY_EMBODIED_STUDIES.md#mem)|分层 VLA|Gemma3-4B、时空 ViT|语言子任务 → π₀.₆ FM 专家|摘要与子任务监督、FAST、FM、纠正示例|A3|B4|
|11|[MemoryVLA / +](MEMORY_REPRESENTATION_STUDIES.md#memoryvla)|VLA|原版 Prismatic、双路库|认知条件和感知跨注意力 → 扩散 DiT|模仿与扩散去噪|A3|B6|
|12|[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)|WAM|Kairos 视频 DiT、GDN，动作 DiT|视频与动作双 FM|先内生再外生，两阶段视频与动作 FM|A5|B5|
|13|[SKIM](MEMORY_EMBODIED_STUDIES.md#skim)|多模态代理|冻结代理、可选 SAC 选择器|工具、策略调用或代码|Zero 免训，Adapt 终局成本敏感 SAC|A4|B5|
|14|[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem)|VLM|同源 Qwen-VL 两支、Q-Former|文本 AR|答案 CE 训练编码侧|A6|B6|
|15|[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem)|VLM|Qwen2.5-VL、两个 Former|文本 AR 与调用标志|形成和调用两阶段 GRPO|A6|B6|
|16|[Titans](MEMORY_NEURAL_STUDIES.md#titans)|神经 LM|注意力加可写神经记忆|文本 AR|外层 LM、内层测试时学习|A7|B6|
|17|[MemP](MEMORY_AGENT_STUDIES.md#memp)|LLM 代理|多种 LLM，含 GPT-4o|文本工具动作|提示建库和反馈规则|A7|B3|
|18|[MemCon](MEMORY_AGENT_STUDIES.md#memcon)|LLM 代理|LLM + 表格控制器|工具动作与记忆操作|在线上下文多臂老虎机|A7|B3|
|20|[Mem-0 v4](MEMORY_BENCHMARK_STUDIES.md#rmbench)|分层 VLA|Qwen3-VL 8B 规划、2B 执行|子目标 → DiT-B FM|规划 SFT、FM 与结束分类|A4|B6|
|X01|[G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05)|统一 AR VLA|Qwen3.5-2B 混合|推理与离散动作 AR，另可走 FM|词元 CE，可选 FM|A1|B7|
|X02|[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts)|生成式 VLA|π₀、π₀.₅ 或 CogACT|FM 或扩散中段初始化|冻结策略加免训检索|A3|B2|
|X03|[IOM](MEMORY_EMBODIED_STUDIES.md#iom)|具身分层策略|VLM、AdaManip 改造|程序文本 → FM 控制|纠正示范条件化 FM|A4|B2|
|X04|[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser)|持续学习 VLA|OpenVLA-OFT 等|并行回归等，依模型|顺序模仿、LoRA、回放|A3|B5|
|X05|[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise)|LLM 代理|Qwen3|语言动作与修订|分角色分组 RL|A6|B1|
|X06|[CoD](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|含 Qwen3-8B|solve 与生成提示|求解与提示均用未来回报|A6|B1|
|X07|[RAEM](MEMORY_NATIVE_VLA_STUDIES.md#n5)|分层 VLA|Qwen3-VL，高低层分开|子任务 → π₀.₅ 或 OpenVLA|SFT + LoRA PPO|A4|B4|
|X08|[MemER](MEMORY_NATIVE_VLA_STUDIES.md#n5)|分层 VLA|高层 Qwen|子任务 → π₀.₅|帧索引及子任务监督|A4|B6|
|X09|[EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5)|分层 VLA|Qwen3-VL、DINOv2、部分 GRU|带定位子目标 → π₀.₅|LoRA 与完成检测|A4|B6|
|X10|[DrillMem](MEMORY_NATIVE_VLA_STUDIES.md#n5)|分层 VLA|OmniJev 读者、Qwen3-VL 规划|SimpleSG → π₀.₅|部署冻结，训练细节未核|A4|B6|
|X11|[MemVLN · Liu](MEMORY_NATIVE_VLA_STUDIES.md#n3)|导航 VLA|Qwen3-VL|单词元中层动作|动作 CE|A2|B7|
|X12|[MemVLN · Wang](MEMORY_NATIVE_VLA_STUDIES.md#n4)|导航 VLA|Qwen3-VL、StreamVGGT|导航动作文本|动作及摘要 CE、离线纠正|A2|B6|
|X13|[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory)|WAM|World DiT 与 Action DiT|FM 动作|历史复原、未来视频及动作 FM|A5|B6|
|X14|[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map)|WAM|Qwen3.5、Wan2.2、WAP|段计划 → 视频、动作、进度 FM|语言 SFT、规划与执行 FM|A4|B6|
|X15|[DreamerV3](MEMORY_VIDEO_WORLD_STUDIES.md#dreamer)|世界模型 RL|递归状态空间模型|actor 策略|世界建模与想象 RL|A5|B5|
|X16|[MA-LMM](MEMORY_VIDEO_WORLD_STUDIES.md#ma)|视频 MLLM|EVA-CLIP、Q-Former、Vicuna|文本 AR|冻结两端，目标文本 CE|A6|B7|
|X17|[SVMemAgent](MEMORY_VIDEO_WORLD_STUDIES.md#v2)|视频 VLM|DINOv3 与双分支选择器|冻结 VideoLLM 作答|伪标签与 GRPO|A6|B6|
|X18|[Gated DeltaNet](MEMORY_NEURAL_STUDIES.md#gdn)|神经 LM|线性递推，可混合滑窗|文本 AR|LM 预训练|A7|B7|
|X19|[TTT](MEMORY_NEURAL_STUDIES.md#ttt)|神经 LM|以线性层或 MLP 为状态|文本 AR|外层 LM、内层 TTT|A7|B6|
|X20|[Memorizing Transformers](MEMORY_NEURAL_STUDIES.md#mt)|LM|Transformer + XL|文本 AR|LM，历史停梯度|A7|B7|
|X21|[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)|LM|局部注意力与分段递推|文本 AR|LM、口令微调|A7|B7|
|X22|[RMT](MEMORY_NEURAL_STUDIES.md#rmt)|LM|跨段 Transformer|文本 AR 等|分段反传，混合版另有辅助目标|A7|B7|
|X23|[Reflexion](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|ReAct 与反思 LLM|工具交互|提示反馈，参数固定|A7|B4|
|X24|[ExpeL](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|LLM、FAISS|工具交互|离线归纳|A7|B5|
|X25|[AWM](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|网页 LLM|网页工具|免梯度归纳|A7|B3|
|X26|[Memory-R1](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|管理者与回答者|管理操作和文本回答|PPO 或 GRPO|A7|B5|
|X27|[Transformer-XL](MEMORY_NEURAL_STUDIES.md#n7)|LM|分段 Transformer|文本 AR|LM|A7|B7|
|X28|[Persistent Memory](MEMORY_NEURAL_STUDIES.md#n7)|LM|All-attention|文本 AR|LM|A7|B7|
|X29|[Generative Agents](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|生成、反思与检索|模拟行为|提示与规则|A7|B5|
|X30|[MemGPT](MEMORY_AGENT_STUDIES.md#context)|LLM 代理|函数调用 LLM|记忆工具和对话|提示及工具|A7|B5|

<a id="mechanism"></a>

## 2　记忆内容、存储、写入、读取、选择与更新

对应 Memory Type、Storage、Memory Writer、Memory Reader、Memory Selection、Memory Update。写入主体可以是外部程序、语言模型、可训练的编码器或解析更新。选择规则要结合读写所在位置理解。门可以阻止一次读取，未必会停止积累记录。固定槽数可以限制输出，却未必限制原始历史。

|编号|方法与出处|记忆类型|存储载体|谁写入|怎样读出|依据什么选择|何时更新或删除|
|---|---|---|---|---|---|---|---|
|00|[Ora](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora)|情景、神经|会话 KV、卷积、GDN|输入与生成词元|混合因果主干|按轮次及缓存规则|逐出动作轮 KV，GDN 影响可留至 reset|
|01|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)|情景、神经|俯视特征及 KV、卷积、GDN|2 Hz 视觉追加|同主干推理槽与子任务|固定相机与采样|保存前缀，动作后回滚临时后缀|
|02|[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)|情景|带时间戳视频窗、预填缓存|采样与原生时间 patch|主干 → 子任务隐状态和词嵌入|步距与窗长|滚窗，失效前缀需重算|
|03|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp)|情景|历史视觉与多噪声级动作队列|传感器 + 各去噪步动作输出|动作查询跨注意力|单独校准二值读门|跨 trial 滑窗，回合重置|
|04|[RIME](MEMORY_AGENT_STUDIES.md#rime)|语义、程序|一页文字笔记|同策略 WRITE|下一任务提示|后续任务效用训练写法|按题整体改写|
|05|[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem)|情景、任务状态|计数、绑定、游标、事件日志|检测器及视觉或关节验证|读状态后改指令和标记|核验后提交，状态变或超预算才读|有条件更新|
|06|[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)|情景、程序|实体关系、计数、路线及游标|指令定字段，工具取证|按子目标字段查，当前帧定位|证据谓词及查询兼容|核验后换值，失配时保留身份|
|07|[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)|情景、潜在|采样历史 → 512×1024 槽|多尺度窗内注意力|动作层读取并缩放、平移|分窗覆盖 + 学习查询|按当前历史构造槽|
|08|[EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem)|情景、变化|历史图、定向差异 token|同相机有序帧对及可选事件|变化置目标图前，共享 VLM|近三对、可选关键帧|新帧成对，事件超限淘汰|
|09|[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla)|情景、事件|时间锚图及关键帧 RGB 队列|预测偏移，到时采实测图|历史图作为主干输入|概率、非极大值抑制、冷却|限长 FIFO，RMBench 主结果只用锚|
|10|[MEM](MEMORY_EMBODIED_STUDIES.md#mem)|情景、语义|近期视频和本体、长期摘要|因果时间注意力与高层语言策略|摘要进高层，短窗及子任务进低层|时间尺度和摘要内容|滚窗，重写摘要|
|11|[MemoryVLA / +](MEMORY_REPRESENTATION_STUDIES.md#memoryvla)|情景、潜在|感知 patch 和认知向量分库|当前值或融合值，分支有别|同路检索，门控融合|按邻项相似度合并|超限合并，时间规则随版|
|12|[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)|情景、意外事件|混合视觉缓存 + 8×8 事件槽|刷新门与预测误差选实测区|历史注意力，动作跨注意力调制 adaLN|近四块、刷新度、分位及区域排序|完整转摘要，事件 FIFO|
|13|[SKIM](MEMORY_EMBODIED_STUDIES.md#skim)|情景、既有经验|外部图、文、反馈、经验|执行记录追加|排序后重建请求前缀|相关性、新颖性、转移、关键事件|逐请求重选三路，经验全留|
|14|[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem)|语义知识|图文索引，每条 8 向量|LoRA 编码与查询压缩|冻结读者读浮点前缀|图像近邻|离线库，按题取用|
|15|[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem)|视觉、语义潜在|本次生成中插入短 8 或长 16 个向量|Query Builder 和分支编码器|继续自回归解码|调用类型和时刻|生成内追加|
|16|[Titans](MEMORY_NEURAL_STUDIES.md#titans)|神经、参数|动态 M、动量、固定前缀|关联梯度、衰减和动量|查询前向，MAC / MAG / MAL|误差与学习门|序列内更新局部权重|
|17|[MemP](MEMORY_AGENT_STUDIES.md#memp)|程序、情景|轨迹、脚本、向量索引|筛成功或反思修订|检索后提示|问题或事实键近邻|离线固定或按批新增、修订、淘汰|
|18|[MemCon](MEMORY_AGENT_STUDIES.md#memcon)|程序、情景、价值|图、规则、计划、计数和 Q 表|后端归纳，控制器更新操作价值|检索、计划注入或跳过|离散上下文 UCB|终局反馈折扣分配|
|20|[Mem-0 v4](MEMORY_BENCHMARK_STUDIES.md#rmbench)|情景、进度|末帧与子目标、首帧特征和 30 项窗|高层结束时提交，低层逐步写|高层图文，低层双跨注意力|本子任务累计 8 次结束阳性|切段时低层清空|
|X01|[G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05)|情景、潜在|短窗压入末帧表示|视觉层时空融合|同流条件与动作解码|固定近窗|逐窗融合，未核跨轮文本写回|
|X02|[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts)|情景、动作|按任务分库的视觉键与动作块|进度判据提交成功前缀|相似块聚合为动作先验|余弦近邻及 DTW 离群过滤|任务内跨回合累积|
|X03|[IOM](MEMORY_EMBODIED_STUDIES.md#iom)|程序|首帧实例与程序对应表|VLM 从首遇轨迹删去试探|再遇识别，程序条件输入|实例匹配和有限候选|命中复用，错项不自动改|
|X04|[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser)|情景回放、参数|训练示范阶段池、部署权重|示范分段|抽样重放，无推理检索|阶段覆盖及动作冲突|训练切任务时改池|
|X05|[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise)|程序|单份技能文档|共享策略 curate|下一题提示|未来折扣回报|逐题重写|
|X06|[CoD](MEMORY_AGENT_STUDIES.md#context)|语义、程序|任务间提示|gen_hint|下一题提示|后续回报|跨题传递|
|X07|[RAEM](MEMORY_NATIVE_VLA_STUDIES.md#n5)|情景|最多 50 张图及索引|高层提名与释放|文本和视觉近邻，最多 10 帧|聚类、相似度和事后信用|逐段增删|
|X08|[MemER](MEMORY_NATIVE_VLA_STUDIES.md#n5)|情景|带时间索引的 RGB|高层提名近期帧|高层读近期和代表图|时间聚类取代表|合并票数，回合清空|
|X09|[EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5)|情景、进度|已完成子任务文本和历史图|视觉及末端运动监测器|高层重读提示|完成事件|确认后推进|
|X10|[DrillMem](MEMORY_NATIVE_VLA_STUDIES.md#n5)|情景、程序|事件、关键帧、原视频及动作|层级记录构造|独立模型判断是否展开|证据充分性|按事件归档|
|X11|[MemVLN · Liu](MEMORY_NATIVE_VLA_STUDIES.md#n3)|情景、固定程序|按年龄降采样的图像|预处理器|原生视觉注意力|时间距和分辨率|路径内按帧龄重采样|
|X12|[MemVLN · Wang](MEMORY_NATIVE_VLA_STUDIES.md#n4)|情景、空间|帧特征、步号、相对位姿|特征编码和动作积分|300 查询跨注意力|超限合并与 ToMe|按回合更新|
|X13|[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory)|神经、情景|首帧锚和 128 个递推槽|世界模型逐槽门控|动作专家读视觉和记忆|可学习门|每决策一次，随后固定|
|X14|[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map)|情景、程序|子指令加每段 8 张实测图|最近动作进度触发切段|规划看历史，执行看固定计划|分段等距采样|用实测图替换生成计划|
|X15|[DreamerV3](MEMORY_VIDEO_WORLD_STUDIES.md#dreamer)|神经、回放|隐状态、随机潜变量及训练池|滤波后验和经验回放|状态条件行为与想象|按轨迹采样|后验递推，训练更新参数|
|X16|[MA-LMM](MEMORY_VIDEO_WORLD_STUDIES.md#ma)|情景、潜在|视觉和各层 query 双库|逐帧特征追加|自注意力与跨注意力|逐位置相似时间对|按代表帧数加权合并|
|X17|[SVMemAgent](MEMORY_VIDEO_WORLD_STUDIES.md#v2)|情景|定容量原图库|先判丢弃再选槽|视频问答读取入选帧|内容与时间分支|在线替换，事前不见问题|
|X18|[Gated DeltaNet](MEMORY_NEURAL_STUDIES.md#gdn)|神经|每头固定矩阵和短卷积|解析残差与衰减|矩阵乘查询|遗忘与写入门|逐 token 递推|
|X19|[TTT](MEMORY_NEURAL_STUDIES.md#ttt)|神经|序列私有小模型和累积量|自监督梯度|更新后小模型前向|可学步幅|小批内前缀更新|
|X20|[Memorizing Transformers](MEMORY_NEURAL_STUDIES.md#mt)|情景|指定层旧 KV|段末追加分头投影|近邻注意力与局部门控|近似 top-32|环形覆盖、换文档清库|
|X21|[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)|神经|关联矩阵和归一化向量|键值和或关联残差|归一化线性读出加逐头门|核相似度|段末累积|
|X22|[RMT](MEMORY_NEURAL_STUDIES.md#rmt)|神经|少量跨段 token|段尾隐藏态|段首读槽注意力|隐式学习|复制到下段首尾|
|X23|[Reflexion](MEMORY_AGENT_STUDIES.md#context)|情景、程序|同题文字反思|失败后反思|提示读最近三条|失败、未跳过|试次追加|
|X24|[ExpeL](MEMORY_AGENT_STUDIES.md#context)|情景、程序|规则和成功示例|比较训练成败|示例检索与规则提示|近邻与规则投票|归纳期增删改|
|X25|[AWM](MEMORY_AGENT_STUDIES.md#context)|程序|工作流文档|LLM 或规则归纳|工作流提示|成功筛选与模板分组|离线固定或在线重建|
|X26|[Memory-R1](MEMORY_AGENT_STUDIES.md#context)|语义|对话事实与候选|管理者增删改或跳过|回答者提炼候选|操作策略|对话更新|
|X27|[Transformer-XL](MEMORY_NEURAL_STUDIES.md#n7)|神经|逐层旧隐藏态|段输出停梯度|相对位置注意力|最近若干位置|段间截断|
|X28|[Persistent Memory](MEMORY_NEURAL_STUDIES.md#n7)|参数、语义|各头固定学习向量|训练反传|与上下文同一注意力|当前查询|推理静态|
|X29|[Generative Agents](MEMORY_AGENT_STUDIES.md#context)|情景、语义|经历与反思流|事件记录，阈值触发总结|检索作提示|新近性、重要性、相关性|连续模拟中追加|
|X30|[MemGPT](MEMORY_AGENT_STUDIES.md#context)|情景、语义|可写上下文、对话与归档|LLM 调用工具|文本、日期及向量检索|请求与上下文压力|编辑、分页与摘要|

<a id="evidence"></a>

## 3　在线适应、跨回合、跨任务、失败恢复、实机和源码

对应 Online Adaptation、Cross-Episode、Cross-Task、Failure Recovery、Real Robot、Open Source。表中 **否** 限于所列方法和已查协议，未证表示没有可据以判断恢复能力的专项证据。为避免把状态更新等同于学习，用下列规则限定三个时间维度。

- **在线适应**标“是”需要给出依据，例如过去尝试改变下一次策略、前题改写的笔记成为新题条件、测试期价值估计或内层参数更新。只有状态被读写记“否”。只跟踪事件、校准进度或按反馈筛选输入记“反馈”，不算已证明的经验适应。
- **跨回合**标“是”要求一次独立执行结束并重置后，仍保留该次取得的经验供之后使用。对语言代理，题目切换对应执行边界。同题重试、预置文本、只更新校准统计和跨会话问答另列。
- **跨任务**标“是”要求一项任务的记录被另一项利用，允许同一仓库或同一任务族内不同目标。仅训练共享权重、评测多个套件、选择器迁移不计入。不保证迁往新领域依旧有效。
- **失败恢复**区分实际重试、外部扰动后恢复、误报抑制、失败样本参与和只保留成功。后几种不能直接证明失败后改进行动。实机“是”要求有实体机器人试验，辅助模型或模拟器生成图像不算。
- **代码**与[核心索引](MEMORY_PAPER_CODE_INDEX.md)同义。完整指主要训练、推理和评估路径可查，部分指只确认部分方法、平台或版本，待发指有明确预告或占位，未核指未验证官方实现。扩展项只按各卷实际查到的范围标注。所有评级均为静态审阅，未确认安装、权重兼容性及实验复现。

|编号|方法与出处|在线适应|跨回合|跨任务|失败与恢复范围|实机|代码|
|---|---|---|---|---|---|---|---|
|00|[Ora](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora)|否|否|否|未证|是|部分|
|01|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)|否|否|否|未证|是|待发|
|02|[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)|否|否|否|未证|是|部分|
|03|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp)|是·试次|否|否|是·重试|是|完整|
|04|[RIME](MEMORY_AGENT_STUDIES.md#rime)|是·笔记|是|是·同流|反馈|否|未核|
|05|[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem)|反馈|否|否|是·拒绝误报|是|未核|
|06|[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)|反馈|否|否|感知恢复|否|待发|
|07|[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)|否|否|否|未证|是|待发|
|08|[EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem)|否|否|否|未证|是|待发|
|09|[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla)|否|否|否|未证|是|部分|
|10|[MEM](MEMORY_EMBODIED_STUDIES.md#mem)|是·纠错|否|否|是·改抓|是|未核|
|11|[MemoryVLA / +](MEMORY_REPRESENTATION_STUDIES.md#memoryvla)|否|否|否|未证|是|部分|
|12|[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)|反馈|仅阈值|否|是·扰动|是|待发|
|13|[SKIM](MEMORY_EMBODIED_STUDIES.md#skim)|反馈|仅静态|否|保留失败|是|待发|
|14|[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem)|否|否|否|未证|否|部分|
|15|[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem)|否|否|否|未证|否|部分|
|16|[Titans](MEMORY_NEURAL_STUDIES.md#titans)|是·内层|否|否|未证|否|未核|
|17|[MemP](MEMORY_AGENT_STUDIES.md#memp)|是·在线版|是·在线版|是·同域|失败修订|否|部分|
|18|[MemCon](MEMORY_AGENT_STUDIES.md#memcon)|是·控制器|是|是·同流|反馈|否|部分|
|20|[Mem-0 v4](MEMORY_BENCHMARK_STUDIES.md#rmbench)|反馈|否|否|任务含试错|是|部分|
|X01|[G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05)|否|否|否|未证|是|部分|
|X02|[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts)|是·动作先验|是|否|仅收成功|是|部分|
|X03|[IOM](MEMORY_EMBODIED_STUDIES.md#iom)|是·程序|是|否|是·重试|是|待发|
|X04|[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser)|仅训练|仅训练|仅训练|未证|否|未核|
|X05|[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise)|是·文档|是|是·同族|重试对照|否|部分|
|X06|[CoD](MEMORY_AGENT_STUDIES.md#context)|是·提示|是|是·序列|未证|否|部分|
|X07|[RAEM](MEMORY_NATIVE_VLA_STUDIES.md#n5)|反馈|否|否|未证|否|未核|
|X08|[MemER](MEMORY_NATIVE_VLA_STUDIES.md#n5)|否|否|否|未证|是|部分|
|X09|[EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5)|反馈|否|否|防误报|是|未核|
|X10|[DrillMem](MEMORY_NATIVE_VLA_STUDIES.md#n5)|反馈|否|否|待核进度|否|未核|
|X11|[MemVLN · Liu](MEMORY_NATIVE_VLA_STUDIES.md#n3)|否|否|否|未证|否|未核|
|X12|[MemVLN · Wang](MEMORY_NATIVE_VLA_STUDIES.md#n4)|否|否|否|训练纠正|是|完整|
|X13|[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory)|否|否|否|未证|是|部分|
|X14|[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map)|反馈|否|否|进度校准|是|待发|
|X15|[DreamerV3](MEMORY_VIDEO_WORLD_STUDIES.md#dreamer)|仅训练|仅训练|否|未证|未核|部分|
|X16|[MA-LMM](MEMORY_VIDEO_WORLD_STUDIES.md#ma)|否|否|否|未证|否|完整|
|X17|[SVMemAgent](MEMORY_VIDEO_WORLD_STUDIES.md#v2)|否|否|否|未证|否|未核|
|X18|[Gated DeltaNet](MEMORY_NEURAL_STUDIES.md#gdn)|否|否|否|未证|否|部分|
|X19|[TTT](MEMORY_NEURAL_STUDIES.md#ttt)|是·内层|否|否|未证|否|部分|
|X20|[Memorizing Transformers](MEMORY_NEURAL_STUDIES.md#mt)|否|否|否|未证|否|部分|
|X21|[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)|否|否|否|未证|否|未核|
|X22|[RMT](MEMORY_NEURAL_STUDIES.md#rmt)|否|否|否|未证|否|完整|
|X23|[Reflexion](MEMORY_AGENT_STUDIES.md#context)|是·反思|同题重试|否|是·重试|否|部分|
|X24|[ExpeL](MEMORY_AGENT_STUDIES.md#context)|否|仅静态|是·离线|训练对照|否|部分|
|X25|[AWM](MEMORY_AGENT_STUDIES.md#context)|是·在线版|是·在线版|是·网站内|仅收成功|否|部分|
|X26|[Memory-R1](MEMORY_AGENT_STUDIES.md#context)|否|仅会话|否|未证|否|部分|
|X27|[Transformer-XL](MEMORY_NEURAL_STUDIES.md#n7)|否|否|否|未证|否|完整|
|X28|[Persistent Memory](MEMORY_NEURAL_STUDIES.md#n7)|否|否|否|未证|否|未核|
|X29|[Generative Agents](MEMORY_AGENT_STUDIES.md#context)|反馈|连续流|未证|未证|否|部分|
|X30|[MemGPT](MEMORY_AGENT_STUDIES.md#context)|否|仅会话|未证|未证|否|部分|

<a id="similarity"></a>

## 4　独立排序 A · 与 Omni-Action 架构的相似程度

排序对象为除 Ora 外的 49 个模型、方法和机制。按与 [Ora](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora) **整条控制路径**的接近程度从 A1 排至 A7。先看是否从同一视觉语言主干生成推理与动作码，再看视觉历史如何进入动作预测，接着看是否需要额外执行器或世界预测器，最后才考虑局部算子相同。无机器人动作接口的方案排在有物理控制接口的方案之后。相同层级内不再细排。

|层级|判据|并列方法|为什么这样归类|
|---|---|---|---|
|A1|同一混合主干生成推理和离散动作|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)、[G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05)|LongContextVLA 真机用分组生成，G0.5 主路用动作码。前者用保存点恢复历史，后者在视觉端融合短窗。|
|A2|语言主干直接承载身体动作查询或动作词元，或保留同族混合视频主干|[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)、[EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem)、[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla)、[MemVLN · Liu](MEMORY_NATIVE_VLA_STUDIES.md#n3)、[MemVLN · Wang](MEMORY_NATIVE_VLA_STUDIES.md#n4)|SimpleMemVLA 的子任务向量后接 FM。EvoMem-VLA、EventVLA 仿真用查询回归。导航词元能驱动动作，但不编码多关节操作块。|
|A3|视觉语言条件直达独立连续动作模块|[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)、[MEM](MEMORY_EMBODIED_STUDIES.md#mem)、[MemoryVLA / +](MEMORY_REPRESENTATION_STUDIES.md#memoryvla)、[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts)、[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser)|保留多模态表征和真实动作接口，注入位置换成专家、动作初值或训练回放。|
|A4|多模态规划、任务状态或程序通过独立控制器落地|[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem)、[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)、[SKIM](MEMORY_EMBODIED_STUDIES.md#skim)、[Mem-0 v4](MEMORY_BENCHMARK_STUDIES.md#rmbench)、[IOM](MEMORY_EMBODIED_STUDIES.md#iom)、[RAEM](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[MemER](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[DrillMem](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map)|子目标、程序、工具或视觉计划成为显式边界，读记忆和发动作常在不同模型内。|
|A5|视觉预测或纯运动控制是主路径|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp)、[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)、[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory)、[DreamerV3](MEMORY_VIDEO_WORLD_STUDIES.md#dreamer)|有具身闭环，缺少统一语言与动作生成。EM-WAM 虽有 GDN，动作仍由独立 DiT 产生。|
|A6|采用同族 Qwen 语言主干或带视觉历史的多模态解码接口|[RIME](MEMORY_AGENT_STUDIES.md#rime)、[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem)、[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem)、[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise)、[CoD](MEMORY_AGENT_STUDIES.md#context)、[MA-LMM](MEMORY_VIDEO_WORLD_STUDIES.md#ma)、[SVMemAgent](MEMORY_VIDEO_WORLD_STUDIES.md#v2)|RIME 与 Ora 可共用同族语言主干，VisMem 还在生成中调用记忆，但没有统一物理动作码。|
|A7|只与局部状态算子、代理控制或文本推理相通|[Titans](MEMORY_NEURAL_STUDIES.md#titans)、[MemP](MEMORY_AGENT_STUDIES.md#memp)、[MemCon](MEMORY_AGENT_STUDIES.md#memcon)、[Gated DeltaNet](MEMORY_NEURAL_STUDIES.md#gdn)、[TTT](MEMORY_NEURAL_STUDIES.md#ttt)、[Memorizing Transformers](MEMORY_NEURAL_STUDIES.md#mt)、[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)、[RMT](MEMORY_NEURAL_STUDIES.md#rmt)、[Reflexion](MEMORY_AGENT_STUDIES.md#context)、[ExpeL](MEMORY_AGENT_STUDIES.md#context)、[AWM](MEMORY_AGENT_STUDIES.md#context)、[Memory-R1](MEMORY_AGENT_STUDIES.md#context)、[Transformer-XL](MEMORY_NEURAL_STUDIES.md#n7)、[Persistent Memory](MEMORY_NEURAL_STUDIES.md#n7)、[Generative Agents](MEMORY_AGENT_STUDIES.md#context)、[MemGPT](MEMORY_AGENT_STUDIES.md#context)|例如 GDN 是 Ora 的局部构件。此处排序比较的是整套系统，不能用单个相同算子替代动作接口。|

<a id="relevance"></a>

## 5　独立排序 B · 对跨回合记忆学习问题的技术相关性

排序对象不变。首先看是否把未来任务效用归给早先的写入，再看是否在独立机器人回合中复用经验，以及是否能从跨任务反馈调整记忆操作。只覆盖较短时间或只在训练时连接经验的工作靠后。B1 是学习目标最接近的一档。若专看物理重置之后的策略收益，B2 提供更直接的机器人证据。此处不采用 A 的排名，也不使用跨基准成功率。

|层级|判据|并列方法|为什么这样归类|
|---|---|---|---|
|B1|直接把未来任务回报分给本次记忆生产|[RIME](MEMORY_AGENT_STUDIES.md#rime)、[SkillRise](MEMORY_AGENT_STUDIES.md#skillrise)、[CoD](MEMORY_AGENT_STUDIES.md#context)|RIME 用窗口改善，SkillRise 用后续折扣和，CoD 的求解与提示均可收到跨题信用。测试载体是语言任务。|
|B2|明确在重置后的机器人回合复用实测经验|[Retrieve-then-Steer](MEMORY_TRANSFER_STUDIES.md#rts)、[IOM](MEMORY_EMBODIED_STUDIES.md#iom)|前者复用同任务成功动作，后者复用同一实例的程序。最贴近机器人验证，写入策略本身未按未来回报训练。|
|B3|有独立任务间的操作选择、建库或在线修订|[MemP](MEMORY_AGENT_STUDIES.md#memp)、[MemCon](MEMORY_AGENT_STUDIES.md#memcon)、[AWM](MEMORY_AGENT_STUDIES.md#context)|MemCon 以回合结果更新操作价值，MemP 和 AWM 在线版把前序任务沉淀成后续可读内容。|
|B4|同题重试或同回合内有明确信用、适应或恢复机制|[GMP](MEMORY_EMBODIED_STUDIES.md#gmp)、[ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem)、[MEM](MEMORY_EMBODIED_STUDIES.md#mem)、[RAEM](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[Reflexion](MEMORY_AGENT_STUDIES.md#context)|Reflexion 有同题再试，GMP 保持潜在物性，MEM 与 ReflexMem 关注失败反馈，RAEM 的信用跨片段。范围都窄于新任务写入收益。|
|B5|只在训练、预置经验、校准或连续会话层连接历史|[EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)、[SKIM](MEMORY_EMBODIED_STUDIES.md#skim)、[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser)、[DreamerV3](MEMORY_VIDEO_WORLD_STUDIES.md#dreamer)、[ExpeL](MEMORY_AGENT_STUDIES.md#context)、[Memory-R1](MEMORY_AGENT_STUDIES.md#context)、[Generative Agents](MEMORY_AGENT_STUDIES.md#context)、[MemGPT](MEMORY_AGENT_STUDIES.md#context)|分别涉及统计量、固定记录、重放、归纳或多轮内容保留。它们有助于识别部署期跨回合学习的替代解释。|
|B6|提供候选记忆内容、可用性监督或序列内适应|[LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)、[SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2)、[SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm)、[Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act)、[EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem)、[EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla)、[MemoryVLA / +](MEMORY_REPRESENTATION_STUDIES.md#memoryvla)、[CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem)、[VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem)、[Titans](MEMORY_NEURAL_STUDIES.md#titans)、[Mem-0 v4](MEMORY_BENCHMARK_STUDIES.md#rmbench)、[MemER](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[DrillMem](MEMORY_NATIVE_VLA_STUDIES.md#n5)、[MemVLN · Wang](MEMORY_NATIVE_VLA_STUDIES.md#n4)、[WorldMemory](MEMORY_VIDEO_WORLD_STUDIES.md#worldmemory)、[MaP-WAM](MEMORY_VIDEO_WORLD_STUDIES.md#map)、[SVMemAgent](MEMORY_VIDEO_WORLD_STUDIES.md#v2)、[TTT](MEMORY_NEURAL_STUDIES.md#ttt)|覆盖证据形成、调用、定向变化、执行条件化及内层学习。实验目标未识别某次写入对下一独立任务的收益。|
|B7|基础接口、局部压缩或长期依赖对照|[G0.5](MEMORY_NATIVE_VLA_STUDIES.md#g05)、[MemVLN · Liu](MEMORY_NATIVE_VLA_STUDIES.md#n3)、[MA-LMM](MEMORY_VIDEO_WORLD_STUDIES.md#ma)、[Gated DeltaNet](MEMORY_NEURAL_STUDIES.md#gdn)、[Memorizing Transformers](MEMORY_NEURAL_STUDIES.md#mt)、[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)、[RMT](MEMORY_NEURAL_STUDIES.md#rmt)、[Transformer-XL](MEMORY_NEURAL_STUDIES.md#n7)、[Persistent Memory](MEMORY_NEURAL_STUDIES.md#n7)|可用于界定容量、压缩和读取成本，距离跨回合写入的训练目标最远。|

<a id="cases"></a>

## 6　四组容易读错的比较

|待检验的主张|回到哪两个条目|能区分的关键条件|
|---|---|---|
|只要续写 KV 就能得到同样的回合记忆|[00 Ora](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora) 与 [01 LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1)|前者可逐出动作轮的部分显式历史但保留递推影响。后者要求恢复保存点的卷积、递推和 KV 有效长度。显式读不到的历史仍可能影响未来。|
|读到任务进度就代表已经知道动作效果|[05 ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem) 与 [08 EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem)|前者按检测、视觉或关节核验后才推进事实，结论受核验粒度限制。后者重建有向目标特征，变化也可能来自摄像机或外部物体。|
|预测一个重要时刻等于预测意外事件|[09 EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla) 与 [12 EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam)|前者提前预约取证时刻，后者须先等到实测潜帧，再判断预测落差并写局部区域。未来帧监督不等于运行时已经看到未来。|
|跨任务读到了信息就能说明学会了写入|[04 RIME](MEMORY_AGENT_STUDIES.md#rime) 与 [13 SKIM](MEMORY_EMBODIED_STUDIES.md#skim)|前者比较同一权重带笔记和逐题重置的结果，并在训练中计算未来窗口改善。后者已有经验固定且全保留，动态选择的是当前回合三路内容。|

**读表边界。** 同一行可能同时有源码和论文主张。例如 VisMem 的两阶段 GRPO 是论文设定，公开训练入口并未核实能完整复现。MemoryVLA 的原值与融合值写回、EventVLA 的锚帧与事件库开关也随发布配置变化。需要确定某组数字对应哪条路径时，以该行链接内的版本、任务、权重和实现差异为准。
