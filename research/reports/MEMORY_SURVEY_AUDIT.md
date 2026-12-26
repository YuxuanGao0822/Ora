# 调研审计记录

**范围截至 2026-12-26。** [主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [逐项题录、版本和代码](MEMORY_PAPER_CODE_INDEX.md) · [架构比较](MEMORY_ARCHITECTURE_MATRIX.md) · [迁移矩阵](MEMORY_TRANSFER_MATRIX.md)

## 1　检索与纳入

按文献综述和架构审阅两条线并行，先核对给定清单，再沿引用、同名论文、对应仓库和相邻控制接口扩展。优先原论文正文、公式、结果表和附录，其次会议出版库、作者站点、代码、数据与模型卡。查找入口包括 arXiv、PMLR、NeurIPS、CVF、ACL Anthology、OpenReview、GitHub 和 Hugging Face。用论文 ID、全名、作者和官方链接交叉核名。题名相似但模型或作者不同的分别列项。

检索词族包括 `multimodal streaming memory / cross-session video`、`Qwen3.5 robot history / autoregressive action`、`MemVLN episodic navigation`、`robot cross-trial adaptation / online success memory`、`ACT WRITE future reward / procedural memory`、`world action memory / unexpected events`、`memory intervention / clock shortcut`、`test-time learning / recurrent state / episodic control`。另按精确名称查找发布、修订、实现和权重。筛选依据是机制可辨、与控制或学习问题相关以及证据可追溯。其他领域已使用不构成排除条件。未做穷尽数据库去重或统计综合，不报告虚构的检索流量。

## 2　实读清单与源码深度

|证据入口|阅读与检查内容|
|---|---|
|[原生视觉历史](MEMORY_NATIVE_VLA_STUDIES.md) · [控制表示](MEMORY_REPRESENTATION_STUDIES.md)|01、02、07、11 的方法、训练、对照和附录。核 LongContextVLA 与 Mem4Act 仓库实际内容、SimpleMemVLA 前缀与仿真、MemoryVLA 两分支及模型配置。另读两篇 MemVLN、MemER、RAEM、EventSync、DrillMem、G0.5|
|[机器人与 WAM](MEMORY_EMBODIED_STUDIES.md#audit-robot)|03、05、06、08、09、10、12、13 及 IOM。核 GMP 门和动作队列、EventVLA 仿真训练与评测，检查其他项目站或发布声明。区分实验室原实现与第三方同名变体|
|[语言智能体](MEMORY_AGENT_STUDIES.md#audit) · [视觉潜在表示](MEMORY_LATENT_VISION_STUDIES.md#audit)|04、14、15、17、18。核 RIME 文章源文件、数据流及计分仓库，MemP、MemCon 实际更新分支，CoMEM 导入和前缀，VisMem 阶段入口与优势计算。扩展 SkillRise、CoD、Reflexion、ExpeL、AWM、Memory-R1、Generative Agents、MemGPT / Letta|
|[神经机制](MEMORY_NEURAL_STUDIES.md) · [视频与世界模型](MEMORY_VIDEO_WORLD_STUDIES.md)|16 的 arXiv 与正式稿。扩展 GDN、TTT、Memorizing Transformers、RMT、Infini、Transformer-XL、Persistent Memory，按可获取性核模型和缓存实现。核 MA-LMM、DreamerV3、WorldMemory 的训练或状态路径，查 MaP-WAM 发布状态。SVMemAgent、MemLens 等限方法与关键结果|
|[RoboMME](MEMORY_ROBOMME_STUDY.md#robomme) · [RMBench](MEMORY_BENCHMARK_STUDIES.md#rmbench)|19、20 的基准正文、版本、任务、表格、协议和参考策略。核 robomme_benchmark、robomme_policy_learning、RMBench 及其固定的 XPolicyLab 子模块。检查模型卡与部分权重目录。前者多变体权重不齐，后者原权重丢失后重训|
|[跨回合](MEMORY_TRANSFER_STUDIES.md) · [持续学习与 RL](MEMORY_TRANSFER_MATRIX.md#continual)|Retrieve-then-Steer 论文及 π₀.₅ LIBERO 路径、PHASER 论文。CLEAR、EWC、LwF、LoRA、MFEC、NEC、PER、AWR 限原文方法及适用边界，不主张逐库复现审计|
|[Ora](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md#ora)|[外部公开提交](https://github.com/amazon-far/Ora/tree/271f4018608ea1419305c42513d46b7802dfeba5)、官方模型卡与基座配置。核 TRT-LLM 启动校验、位置、FSQ、路由、会话状态、图重放、清理及部署契约。未用内部实验报告或日志|

**逐行定位。** [核心代码表](MEMORY_PAPER_CODE_INDEX.md#release) 的 SHA 链接到仓库，方法名链接到各卷内的文件和行号。[附加仓库](MEMORY_PAPER_CODE_INDEX.md#more) 另表。未能核实对应作者实现时保留论文分析，不以重写伪代码或第三方复现补齐。核心卡未列出的超参数、切分或统计检验均不作推断。初版与末版以关键方法、任务、结果和实现差异为核对对象，不表示每个中间版本已逐字比较。

## 3　未核实与容易误引的地方

- [RoboMME 的 ICML 收录](https://proceedings.mlr.press/v306/dai26c.html) 可直接核实，Oral 以[作者声明](https://robomme.github.io/)为据，未独立核完场次。[CoRL 接收页](https://2026.corl.org/program/accepted-papers) 的动态名单未能读取。EventVLA 录用来自作者明确声明。GMP、SimpleARM、SimpleMemVLA 的会议信息以作者标注另列。
- RIME 是技术文章，相关任务流和模型卡可见，未核到可绑定主表的完整训练器、裁判与最终权重。Titans、MEM、ReflexMem 的官方全链路未核。其他缺口见代码表，尤其是仅有 README 或站点的项目。
- 代码状态描述公开内容。VisMem 的作用域和归一化判断是静态阅读所得，未实测报错。特定 checkpoint 或配置可改变行为。不同版本的数值只与相应表格绑定。
- Ora 容量估算以 Qwen 基座形状和假定精度为条件。未核最终导出配置的全部字段、训练和 RL 细节。没有进行硬件或跨后端一致性测量。

**执行边界。** 本次只做资料阅读、静态源码审阅、Markdown 撰写及 Git 差异检查。没有安装依赖、执行第三方代码、运行训练、仿真、真机或 GPU 任务。没有向服务器部署或同步。报告中无独立实测的 Verified Behavior，实验数字均来自作者公开材料。判断、条件估算、适配可能性与证据需求分别标注。
