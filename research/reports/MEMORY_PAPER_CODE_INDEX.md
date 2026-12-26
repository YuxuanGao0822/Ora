# 论文、机制、训练与代码交叉索引

[返回总报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [技术索引](#methods) · [代码、数据与权重](#release) · [其他工作](#more) · [七项迁移证据](MEMORY_TRANSFER_MATRIX.md)

**查法。** 按补充清单保留编号。点击论文简称可进入逐篇分析和源码行，点击版本号可核原始题录。第二表沿用相同编号。GitHub 显示短 SHA，链接固定到完整提交。论文版本、代码快照和可下载权重是三份独立证据。截止日为 2026-12-26。

<a id="methods"></a>

## 一　核心文献的架构与训练

出版栏的“已发表”对应 Peer-reviewed / Published，“预印本”对应 Preprint，“技术报告”对应 Technical Report。录用依据仅为作者声明的单独标出。CE 为交叉熵，BCE 为二元交叉熵，FM 为流匹配。范围列按记忆发挥作用的时间单位归类，允许同一方法同时涉及多个单位。

| 编号与逐篇证据 | 版本与出版状态 | 模型与读写接口 | 训练信号 | 证据范围 |
|---|---|---|---|---|
| 01 [LongContextVLA](MEMORY_NATIVE_VLA_STUDIES.md#n1) | [2612.03534v1](https://arxiv.org/abs/2612.03534v1) 预印本 | Qwen3.5-4B 俯视历史，回滚卷积、GDN 与 KV。子任务接 OAT 离散动作组 | 主干全层微调，混合叙述、推理槽、子任务与动作 CE | 回合内，分组预测 |
| 02 [SimpleMemVLA](MEMORY_NATIVE_VLA_STUDIES.md#n2) | [2609.05533v2](https://arxiv.org/abs/2609.05533v2) 预印本，作者标 ICLR 2027 | Qwen3.5-4B 时间戳视频，子任务表示接 DiT | 子任务 CE 与连续动作 FM | 回合内，含历史干预 |
| 03 [GMP](MEMORY_EMBODIED_STUDIES.md#gmp) | [2604.18933v2](https://arxiv.org/abs/2604.18933v2) 预印本，作者标 CoRL 2026 | 扩散策略，门控交叉注意力读取历史视觉与带噪动作 | 开关误差离线校准、门 BCE、冻结门后重训去噪策略 | 回合内和同一任务多试次 |
| 04 [RIME](MEMORY_AGENT_STUDIES.md#rime) | [2026-11 原文](https://cmu-aire.github.io/RIME/) 技术报告 | 共享 Qwen3.5-4B 或 Qwen3-4B，交替 ACT 和 WRITE | 分角色组内优势，ACT 得当前回报与探索分，WRITE 得前后任务窗口差 | 语言 Agent 跨任务流 |
| 05 [ReflexMem](MEMORY_EMBODIED_STUDIES.md#reflexmem) | [2611.38435v1](https://arxiv.org/abs/2611.38435v1) 预印本 | CPU 感知、验证提交、状态触发模板或 VLM、π₀.₅ 或例程 | RoboMME 验证器 BCE 与辅助 CE，部分任务训练子目标 LoRA | 回合内，完成证据与命令分开 |
| 06 [SimpleARM](MEMORY_EMBODIED_STUDIES.md#simplearm) | [2609.36595v1](https://arxiv.org/abs/2609.36595v1) 预印本，作者标 ICLR 2027 | Qwen3-VL、工具、分类型状态，当前视图定位后交 π₀.₅ | 沿用已训练策略，新增记忆规则无训练 | 回合内，含示范指代 |
| 07 [Mem4Act](MEMORY_REPRESENTATION_STUDIES.md#mem4act) | [2610.22323v1](https://arxiv.org/abs/2610.22323v1) 预印本，另有非归档工作坊 | SigLIP 历史，多粒度窗口汇为 512 槽，调制 π₀.₅ 动作专家 | 先 QA 和 DINO 特征重建，再与动作 FM 联训 | 回合内，含示范前缀 |
| 08 [EvoMem-VLA](MEMORY_EMBODIED_STUDIES.md#evomem) | [2610.05418v1](https://arxiv.org/abs/2610.05418v1) 预印本 | 有序帧对压成条件变化向量与状态证据，仿真用 Qwen3-VL | 先适配分词器，再动作 L1、可选子任务 CE 和事件 BCE | 回合内状态演化 |
| 09 [EventVLA](MEMORY_EMBODIED_STUDIES.md#eventvla) | [2606.20092v3](https://arxiv.org/abs/2606.20092v3) Peer-reviewed / Published 层级仅据作者声明 CoRL 2026 录用，未核会录 | Qwen3-VL 并行动作头与关键帧概率头，按预测时刻取真实图像 | 动作损失与事件软标签 BCE，教师记忆退火 | 回合内关键证据 |
| 10 [MEM](MEMORY_EMBODIED_STUDIES.md#mem) | [2603.03596v2](https://arxiv.org/abs/2603.03596v2) 预印本 | π₀.₆-MEM，短视频与长语言摘要分工 | 摘要、子任务、FAST 离散预测与 FM 专家，含纠正数据 | 长任务与连续纠错 |
| 11 [MemoryVLA](MEMORY_REPRESENTATION_STUDIES.md#memoryvla) | [2508.19236v2](https://arxiv.org/abs/2508.19236v2) ICLR 2026 已发表 | 视觉与认知双库，交叉注意力、门控、相邻合并，独立扩散 DiT | 示范时序与动作去噪损失 | 回合内，分支与论文版本独立 |
| 12 [EM-WAM](MEMORY_EMBODIED_STUDIES.md#emwam) | [2611.35690v1](https://arxiv.org/abs/2611.35690v1) 预印本 | 视频专家按状态刷新决定保留粒度，局部预测误差提醒动作专家 | 两阶段视频和动作 FM，第二阶段加入外生事件 | 回合内，含动态干扰 |
| 13 [SKIM](MEMORY_EMBODIED_STUDIES.md#skim) | [2612.39037v1](https://arxiv.org/abs/2612.39037v1) 预印本 | 冻结代理，从视觉、文本、动作反馈、经验中组装提示 | Zero 固定阈值，Adapt 用 SAC 学前三路阈值 | 回合内筛选，已有经验固定全取 |
| 14 [CoMEM](MEMORY_LATENT_VISION_STUDIES.md#comem) | [2505.17670v3](https://arxiv.org/abs/2505.17670v3) NeurIPS 2025 已发表 | 同源 Qwen-VL 编码，Q-Former 每条生成 8 个前缀向量 | 冻结读者的答案 CE 训练编码器 LoRA 和压缩器 | 单题读取静态 WIT |
| 15 [VisMem](MEMORY_LATENT_VISION_STUDIES.md#vismem) | [2511.11007v2](https://arxiv.org/abs/2511.11007v2) CVPR 2026 已发表 | Qwen2.5-VL 生成调用标记，两类 Former 返回连续表示 | 论文两阶段 GRPO，先形成后调用，公开脚本差异见下表 | 单次生成，另有顺序训练 |
| 16 [Titans](MEMORY_NEURAL_STUDIES.md#titans) | [2501.00663v1](https://arxiv.org/abs/2501.00663v1) [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html) 已发表 | MAC、MAG、MAL 组合注意力和神经记忆 | 外层语言建模，内层键值关联误差梯度、动量、遗忘 | 序列内测试时写权重 |
| 17 [MemP](MEMORY_AGENT_STUDIES.md#memp) | [2508.06433v4](https://arxiv.org/abs/2508.06433v4) [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.866/) 已发表 | 语言代理读示例轨迹与程序脚本 | 离线建库或在线执行后增删修订，无专门网络优化 | 同类任务间经验复用 |
| 18 [MemCon](MEMORY_AGENT_STUDIES.md#memcon) | [2607.13591v4](https://arxiv.org/abs/2607.13591v4) 预印本 | 语言代理外置控制器，选择读取、计划和维护操作 | UCB 上下文老虎机，终局回报向本次操作折扣分配 | 跨任务更新控制器与库 |
| 19 [RoboMME](MEMORY_ROBOMME_STUDY.md#robomme) | [2603.04639v3](https://arxiv.org/abs/2603.04639v3) [ICML 2026 已发表](https://proceedings.mlr.press/v306/dai26c.html)，[作者标 Oral](https://robomme.github.io/) | 16 任务，π₀.₅ 上 14 个变体，符号、感知、递归 | 示范监督，按策略变体配置 | 时间、空间、物体、程序 |
| 20 [RMBench](MEMORY_BENCHMARK_STUDIES.md#rmbench) | [2603.01229v4](https://arxiv.org/abs/2603.01229v4) 预印本 | Mem-0 分离 Qwen3-VL 规划与执行，首帧锚点、滑窗、结束分类 | 规划 LoRA、执行 FM 与结束监督 | M(0)、M(1)、M(n) 原观测需求 |

<a id="release"></a>

## 二　代码与复现入口

**代码分级仅描述可获取范围。** “完整”对应 Code Fully Available，指主要方法的训练、推理和评测链条可见。“部分”对应 Code Partially Available，具体缺口列在同行。“待发”对应 Code Not Yet Released，“未核”对应 Official Implementation Not Verified。网站、论文介绍和评测环境均不能单独证明策略训练器开放。**全表未独立运行。** 有权重文件不保证能恢复论文设置，未核到也不代表从未发布。

| 编号 | 官方仓库或发布证据 | 代码与训练 | 数据 | 权重及主要复现限制 |
|---|---|---|---|---|
| 01 | [LongContextVLA 8968cae7](https://github.com/jwbkim/longcontextvla-code/tree/8968cae7252e77603754806e25a01cf0861a91d8) | 待发，单行 README | 真机语料未核 | 权重未核，缓存回滚和动作组仅论文 |
| 02 | [SimpleMemVLA 4fbdf70d](https://github.com/OpenBMB/SimpleMemVLA/tree/4fbdf70ded1d0556a7141cd1f88ef04f5c0dd27e) | 部分，有仿真训练与闭环 | [RMBench](https://huggingface.co/datasets/yinchenghust/rmbench_lerobot/tree/main) 和 [RoboMME](https://huggingface.co/datasets/yinchenghust/robomme_lerobot/tree/main) | [两套权重与配置证据](MEMORY_NATIVE_VLA_STUDIES.md#n2)，完整变体和真机链未齐 |
| 03 | [GMP c23bb405](https://github.com/real-stanford/gated-memory-policy/tree/c23bb40566a9eec2f90a570deb67ec71868e0820) | 完整，门、扩散策略、仿真、部署 | [作者数据](https://huggingface.co/datasets/yihuai-gao/gated-memory-policy/tree/main) | [模型](https://huggingface.co/yihuai-gao/gated-memory-policy/tree/main)，需按任务校准配置 |
| 04 | [RIME 文章 66874094](https://github.com/CMU-AIRe/RIME/tree/66874094b8a4b2ad944e64989c78aab0a263eb95)，[基准 5f8c50eb](https://github.com/pgasawa/continual-learning-bench/tree/5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26) | 未核到 ACT + WRITE 训练器 | [两域任务流](https://huggingface.co/datasets/Racktic/memory-writing-train-tasks) | [相关模型卡](https://huggingface.co/Racktic/swecl-qwen35-ckpt)，未绑定主表 |
| 05 | [ReflexMem 原文](https://arxiv.org/abs/2611.38435) | 未核，无可归属的验证器源码 | 任务基准另有，训练检查样本未核 | 验证器、子目标适配器及实机权重未核 |
| 06 | [SimpleARM 4d8e4e71](https://github.com/simplearm/SimpleARM/tree/4d8e4e71567ee4ba37f81e406ee7b0c22264bc0e) | 待发，README，新增规则无需训练 | 依赖 RoboMME | 沿用基准模型，工具与完整执行路径未核 |
| 07 | [Mem4Act 32a8eeac](https://github.com/HandsomeYun/Mem4Act/tree/32a8eeac2b2a9f8882f58af8fbef576100a6dfc9) | 待发，公开站点与演示 | 额外监督和实机数据未核 | 未核到模型权重，无法审计两阶段训练 |
| 08 | [EvoMem-VLA 429ee91b](https://github.com/YuhengNa/EvoMem-VLA-Code/tree/429ee91b0879f4554155ed4ee4a966d1c677118d) | 待发，README 与忽略文件 | 仿真基准另有，派生数据未核 | 适配分词器和策略权重未核 |
| 09 | [EventVLA a4e02f74](https://github.com/Sage-PhysicalAI/EventVLA/tree/a4e02f741f78ab01eb76f6a0bc6685f72f60ed24) | 部分，仿真训练评测可见 | [RoboTwin-MeM](https://huggingface.co/datasets/ganlinyang/RoboTwin-MeM/tree/main) | [仿真权重](https://huggingface.co/ganlinyang/EventVLA/tree/main)，配置与论文不同，真机未齐 |
| 10 | [Physical Intelligence 项目](https://www.pi.website/research/memory) | 未核到 MEM 专用训练与部署实现 | 全部混合轨迹未核 | 未核 MEM 权重，通用 π 系仓库不可代替 |
| 11 | [原版 d732ea90](https://github.com/shihao1895/MemoryVLA/tree/d732ea9072bc063399ccc817aed74ab172eb50be)，[加号 4c1cdea0](https://github.com/shihao1895/MemoryVLA/tree/4c1cdea0681a105484a77b487f44feaa0df1731f) | 部分，两个分支有训练及仿真 | 有 Bridge、LIBERO 等，完整实机数据未核 | [模型与日志](https://huggingface.co/collections/shihao1895/memoryvla)，更新开关依实现和 checkpoint 而变 |
| 12 | [EM-WAM deaa1e53](https://github.com/PAWTeam-EAI/em-wam/tree/deaa1e537f1ae13774899adbd116a3cc2dc30655) | 待发，说明和图 | 未核到配套训练发布 | 双专家参数未核 |
| 13 | [SKIM 站点 780b7133](https://github.com/Rpent-SKIM/rpent-skim.github.io/tree/780b7133b43a4e0ad97b2bba4ebf19806b0ea9fd) | 待发，站点按钮无法提供选择器 | 经验及回放轨迹未核 | 未核到 SAC 控制器参数 |
| 14 | [CoMEM 65de8588](https://github.com/WenyiWU0111/CoMEM/tree/65de8588ce7fe6d12c1e1e2845858165bd917fdf) | 部分，有训练和推理，导入路径缺失 | [数据、检索结果链接](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/README.md#L20-L30)，未核齐 | [Qwen2.5-VL 权重](https://huggingface.co/WenyiWU0111/continuous-memory-qwen2.5-800/tree/main)，训练轮数及位置逻辑须区分 |
| 15 | [VisMem 5654d9ef](https://github.com/xlyu0106/VisMem/tree/5654d9ef377d3d6d971813ccd191460cb7290477) | 部分，有训练入口，第一阶段实际为短分支 CE | 自备 JSONL，未核原清单 | 未核 VisMem 权重，第二阶段单元素优势为零 |
| 16 | [Google Research](https://research.google/pubs/titans-learning-to-memorize-at-test-time-2/) | 未核官方训练器 | 论文用 FineWeb-Edu，具体批次未核 | 未核官方权重，第三方实现不作原结果证据 |
| 17 | [MemP 3066a1b2](https://github.com/zjunlp/MemP/tree/3066a1b280a39c7433ae37d9a745861903a5d3c4) | 部分，程序建库和更新可查 | [ETO 轨迹来源](https://github.com/Yifan-Song793/ETO)，原库未核齐 | 无需新神经权重，模型 API 和路径配置有缺口 |
| 18 | [MemCon aa15afc9](https://github.com/ericjiang18/MemCon/tree/aa15afc9406aab8854b957ebfea08816997de882) | 部分，在线控制器及评测可查 | 环境另取，完整顺序及初始库未核 | 学习 Q 表，LLM 另接，交互入口覆盖受限 |
| 19 | [RoboMME 89e34829](https://github.com/RoboMME/robomme_benchmark/tree/89e348293bb15d831e5203c423c97540bb313c84)，[策略 ac846a9a](https://github.com/RoboMME/robomme_policy_learning/tree/ac846a9a4aec841e483b1dc5d620dfe426bde853) | 部分，基准及 14 变体主链可查，实机与其余基线未核齐 | [1,600 条示范](https://huggingface.co/datasets/Yinpei/robomme_data_h5) | [MME-VLA](https://huggingface.co/Yinpei/mme_vla_suite)，作者称符号与感知权重齐备，[循环变体仅部分公开](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/README.md#L179-L201) |
| 20 | [RMBench 25b56cfe](https://github.com/RoboTwin-Platform/RMBench/tree/25b56cfeddc1880ed1b69448afef62a34a78d083)，[Mem-0 e17e8b09](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e) | 部分，基准及策略训练可见 | [任务与获取方式](https://github.com/RoboTwin-Platform/RMBench) | 补发重训权重，原始 checkpoint 已失，注意 v4 累计判定 |

<a id="more"></a>

## 三　其他工作的分组入口

同一表格中的辅助工作按阅读层级区分。带 GitHub 的条目链接到所核仓库，可能只覆盖个别调用路径。没有核实官方实现的条目只给论文或附卷，避免由同名项目代填。

| 范围 | 论文及实现入口 | 对照时应分开的量 |
|---|---|---|
| [语言代理的文本记忆](MEMORY_AGENT_STUDIES.md#context) | [Reflexion 218cf0ef](https://github.com/noahshinn/reflexion/tree/218cf0ef1df84b05ce379dd4a8e47f17766733a0)、[ExpeL e41ec9a2](https://github.com/LeapLabTHU/ExpeL/tree/e41ec9a24823e7b560c561ab191441b56d9bcefc)、[AWM 8c0ff8cd](https://github.com/zorazrw/agent-workflow-memory/tree/8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1)、[Generative Agents fe05a71d](https://github.com/joonspk-research/generative_agents/tree/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4)、[MemGPT d6115d65](https://github.com/letta-ai/letta/tree/d6115d65d43aef592b9a7b755efbc771c5ecc494)、[Letta 8816d3a8](https://github.com/letta-ai/letta/tree/8816d3a8516893bfdc0fa14bfb1235226012e295) | 同题重试、跨题规则、工作流、反思与上下文分层 |
| [语言代理的训练信号](MEMORY_AGENT_STUDIES.md#skillrise) | [SkillRise 2b38da3a](https://github.com/Within-yao/SkillRise/tree/2b38da3ad7b64414305d39609484803b07d3b9b0)、[Memory-R1 f5ca10a4](https://github.com/yansikuan/memory-r1/tree/f5ca10a45a08320b60575010c622fed6d3b3c686)、[CoD 所在框架 66006a96](https://github.com/agentscope-ai/Trinity-RFT/tree/66006a9626ea805095d423b5b4b6f7d77623e9ce) | 写入者、行动者分别获得何种未来奖励 |
| [导航与层级控制](MEMORY_NATIVE_VLA_STUDIES.md#n3) | [Liu 等 MemVLN](MEMORY_NATIVE_VLA_STUDIES.md#n3)、[Wang 等 MemVLN 48eeaa96](https://github.com/MemVLN/MemVLN/tree/48eeaa9620b217f51559eeb94918a7c788de36f0)、[MemER fb6dbd0e](https://github.com/memer-policy/memer/tree/fb6dbd0e37a8dd76c965ff3f1344f9b448b61911)、[RAEM、DrillMem、EventSync](MEMORY_NATIVE_VLA_STUDIES.md#n5) | 历史分辨率、位姿、关键帧提名、事后价值或完成验证 |
| [统一自回归接口](MEMORY_NATIVE_VLA_STUDIES.md#g05) | [G0.5 89f2322b](https://github.com/OpenGalaxea/GalaxeaVLA/tree/89f2322b4ad016e192437adc1a2c253b05bab246) | 多帧视觉编码、推理与动作词元，区分主配置和可选动作路径 |
| [跨试次与持续训练](MEMORY_TRANSFER_STUDIES.md#rts) | [IOM](MEMORY_EMBODIED_STUDIES.md#iom)、[Retrieve-then-Steer c65a25f8](https://github.com/ZJC25127/Retrieve-then-Steer/tree/c65a25f8fdb65345742d657356f60894eaf425da)、[PHASER](MEMORY_TRANSFER_STUDIES.md#phaser) | 少试探一次、成功块引导采样与跨任务专家重放 |
| [视频与多会话问答](MEMORY_VIDEO_WORLD_STUDIES.md#ma) | [MA-LMM ffe9fa9e](https://github.com/boheumd/MA-LMM/tree/ffe9fa9e89757e4433012029f19286c3c280ab1d)、[SVMemAgent](https://arxiv.org/abs/2609.18540v1)、[MemLens](https://arxiv.org/abs/2605.14906v1) | 视觉压缩、未知未来问题时选帧与多会话证据汇总 |
| [预测与执行](MEMORY_VIDEO_WORLD_STUDIES.md#map) | [MaP-WAM 说明 3ff1472f](https://github.com/aipixel/MaP-WAM/tree/3ff1472f8421ea8658fe2879a2920368c4b4d2c0)、[DreamerV3 e01491fa](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c)、[WorldMemory ef15573d](https://github.com/liujiahao2077/WorldMemory/tree/ef15573d65bf8eb2996ab86fd43f260bccad0ca1)、[WorldMem](https://arxiv.org/abs/2504.12369v3)、[Mem-World](https://arxiv.org/abs/2606.18960v3) | 预测误差、可重建性、重访一致性与真实动作结果 |
| [递归、长程读写](MEMORY_NEURAL_STUDIES.md#gdn) | [Gated DeltaNet b53d6d3a](https://github.com/NVlabs/GatedDeltaNet/tree/b53d6d3a161267432a79c1c04af69fa52bddc921)、[TTT JAX 6f529b12](https://github.com/test-time-training/ttt-lm-jax/tree/6f529b124c7fb5879b33c06926408b15add1d82f)、[TTT PyTorch cd831db1](https://github.com/test-time-training/ttt-lm-pytorch/tree/cd831db10c8c9a0f6340f02da5613316a8a92b67)、[Memorizing Transformers 相关实现 cc1aef50](https://github.com/google-research/meliad/tree/cc1aef50bdcda007e7ea15be9b9a89b95996d17a)、[Infini-attention](MEMORY_NEURAL_STUDIES.md#infini)、[RMT e2895080](https://github.com/booydar/LM-RMT/tree/e2895080868afc390386220f2b68a56c4a218126) | 关联矩阵、样本内学习、显式近邻表和段间状态 |
| [旧激活和常驻参数](MEMORY_NEURAL_STUDIES.md) | [Transformer-XL 44781ed2](https://github.com/kimiyoung/transformer-xl/tree/44781ed21dbaec88b280f74d9ae2877f52b492a5)、[Persistent Memory](https://arxiv.org/abs/1907.01470v1) | 输入相关的缓存与跨样本共享的可训练参数 |
