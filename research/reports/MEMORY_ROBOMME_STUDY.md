# 专题附卷｜RoboMME 的任务、数据划分与 14 个策略变体

[返回主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [与 Mem4Act、MemoryVLA 对读](MEMORY_REPRESENTATION_STUDIES.md)

<a id="robomme"></a>

## 19 · RoboMME 为什么需要分任务看成功率

在同一组仿真任务中，均匀采样历史帧、逐层调制动作的策略平均 44.51%，但在遮挡跟踪组仅 25.11%。用关键帧推断带坐标子目标的 MemER 总平均 42.38%，遮挡跟踪组达到 53.17%。**平均分相近会掩盖两种策略对任务的不同适应性。** 这套数据还混合了执行前看示范、执行中维持状态、复现运动和按时完成控制等要求。下文追踪每类信息何时可见、模型怎样读取，以及计分时有哪些额外约束。

### 1　文献、版本与代码身份

Yinpei Dai、Hongze Fu、Jayjun Lee、Yuejiang Liu、Haoran Zhang、Jianing Yang、Chelsea Finn、Nima Fazeli、Joyce Chai，密歇根大学、斯坦福大学与 Figure AI。[RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies](https://arxiv.org/abs/2603.04639)<!--ref:dai2026robomme--><!--anchor:section:Abstract-->。**Peer-reviewed / Published · Code Partially Available**。仿真基准与 14 个变体的主训练、评测路径公开。评级覆盖整篇工作，未核齐独立基线、真机环境和全部检查点。

- [ICML 2026 正式论文集](https://proceedings.mlr.press/v306/dai26c.html) 收入 PMLR 306，22396–22450 页。[作者项目](https://robomme.github.io/) 和[基准仓库公告](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/readme.md#L12-L13) 标注 **ICML 2026 Oral**。会议收录与口头报告类型取证分开，会议日程页本次未能独立复核口头场次。
- [v1，2026-03-04](https://arxiv.org/html/2603.04639v1#S3) → v2，05-17 → [v3，05-26](https://arxiv.org/html/2603.04639v3#S3)。对读首末版的任务、主要策略和表 3，四组任务、14 变体和主要结论延续。v3 补充 OpenVLA-OFT、MemoryVLA、Diffusion Policy 等训练细节，以及记忆利用和预算分析。v2 只核时间，以下数字据 v3。
- [RoboMME/robomme_benchmark](https://github.com/RoboMME/robomme_benchmark/tree/89e348293bb15d831e5203c423c97540bb313c84) 固定于 `89e348293bb15d831e5203c423c97540bb313c84`，下称环境库。[RoboMME/robomme_policy_learning](https://github.com/RoboMME/robomme_policy_learning/tree/ac846a9a4aec841e483b1dc5d620dfe426bde853) 固定于 `ac846a9a4aec841e483b1dc5d620dfe426bde853`，下称策略库。后者包含学习与推理实现，前者主要规定场景、动作和计分。

### 2　要记住什么，什么时候看得到

[§3.1 表 1](https://arxiv.org/html/2603.04639v3#S3.SS1)<!--ref:dai2026robomme--><!--anchor:section:3.1--> 给的是**信息需求**。时间记忆 T 关乎顺序、次数和动作时刻，空间记忆 S 关乎不可见时的位置延续，对象记忆 O 关乎指称和身份，程序记忆 P 关乎示范中采用的策略与轨迹。P 在这里指当前回合模仿，不要求跨回合习得永久技能。下表的步数是论文报告的平均总长度，含有示范的任务不应把它直接当作闭环执行长度。

| 组 | 任务 | 类型 | 平均步数 | 完成动作前需要的历史证据 |
|---|---|---|---:|---|
| Counting | PickXTimes | T | 538 | 同色方块已抓放几轮 |
| Counting | BinFill | T | 604 | 新物体出现过程中，符合颜色的入箱数 |
| Counting | SwingXTimes | T | 435 | 两点之间已完成的往返次数 |
| Counting | StopCube | T | 317 | 物体第几次到达目标及正确按键窗口 |
| Permanence | VideoUnmask | S | 217 | 视频里遮挡之前的颜色与位置 |
| Permanence | ButtonUnmask | S | 267 | 自己按键使物体遮住之前的位置 |
| Permanence | VideoUnmaskSwap | S | 348 | 预录视频中盖子交换后的对应关系 |
| Permanence | ButtonUnmaskSwap | S | 400 | 在线遮挡与交换后，正确盖子在哪里 |
| Reference | PickHighlight | O | 346 | 一度高亮过的物体集合 |
| Reference | VideoRepick | O+T | 687 | 视频中被移动的那个物体及后续重复次数 |
| Reference | VideoPlaceButton | O+T | 974 | 与按键事件有文字指定先后关系的目标 |
| Reference | VideoPlaceOrder | O+T | 1,134 | 视频中第几个放置目标 |
| Imitation | MoveCube | P | 394 | 先前使用了抓、推还是工具拖动 |
| Imitation | InsertPeg | P+O | 479 | 哪根杆、哪一端、哪个插入方向 |
| Imitation | PatternLock | P | 208 | 经过哪些点、按什么次序走线 |
| Imitation | RouteStick | P | 370 | 如何绕过立柱及绕行方向 |

[§3.2](https://arxiv.org/html/2603.04639v3#S3.SS2)<!--ref:dai2026robomme--><!--anchor:section:3.2--> 规定 4 个 Imitation 任务和 5 个 Video 前缀任务在 reset 时给历史视频及对应本体状态。另 7 项从单个观测起步。进入执行后，每步都仅提供当前观测。因此 VideoUnmaskSwap 与 ButtonUnmaskSwap 虽然都需要空间跟踪，前者测试给定序列的编码和保留，后者还要求策略自己触发事件并在线更新。这两类数据均未要求从上一个失败回合改变下一次尝试。

### 3　端到端架构与观察边界

```text
ManiSkill 场景和固定种子 → reset → 示范前缀（9 项）或当前观测（7 项）
                                 ↓ 本回合缓存，执行时追加观测
                  ┌─ SimpleSG / GroundSG → 子目标文字，可含坐标
指令与当前双视图 ─┼─ FrameSamp / TokenDrop → 历史视觉位置
                  └─ RMT / TTT → 递归读出
         符号分支扩展语言输入。后两类各选 Context / Modul / Expert
                                 ↓
           π0.5 当前观测前缀 + 动作专家 → 连续动作 20 步
                                 ↓
                    执行前 16 步 → 更新缓存并重规划
                                 ↓
                    每回合场景判定 → 分任务成功率 → 宏平均
```

环境使用 7 自由度 Franka Panda。正面与腕部各一张 $256\times256$ RGB，另有关节、末端位姿和夹爪状态。可用 8 维绝对关节目标（7 关节和夹爪）或 7 维绝对末端目标（位置、欧拉角和夹爪）。[策略评测实例](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/env_runner.py#L26-L65) 选择关节模式。环境能输出的量与策略实际读取的量需要分开看，例如[默认帧采样配置](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/config/robomme/perceptual-framesamp-modul.yaml#L1-L22) 的历史只用一个视角，关闭历史状态输入。

### 4　表示、写入、读取和更新

[§4.1](https://arxiv.org/html/2603.04639v3#S4.SS1) 与[附录 B.2](https://arxiv.org/html/2603.04639v3#A2.SS2)<!--ref:dai2026robomme--><!--anchor:section:B.2--> 给出设计。下面区分论文中的预算与公开实现真正维护的对象。

| 表示 | 写入规则与检索行为 | 源码核对和局限 |
|---|---|---|
| SimpleSG / GroundSG | 高层读当前图及已有子目标历史，生成下一段行为描述。GroundSG 还包含目标位置。低层看到任务与子目标 | [预测器](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/subgoal_predictor.py#L157-L196) 与 [Oracle](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/subgoal_predictor.py#L230-L242) 分路。模拟器标签可直接给出训练时的精确状态，部署时的预测器会累积错误。显式监督落在子目标，不是完整推理链 |
| FrameSamp | 覆盖当前时间之前的观测序列，按均匀位置取最多 32 帧。每帧压到 $4\times4$，单视角得到最多 512 个位置，短序列用右填充和掩码 | [索引与填充](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/shared/mem_buffer.py#L299-L335)。这里限制的是单次读出量。随轨迹积累的底层缓存仍可增长 |
| TokenDrop | 首帧的 64 个位置获高分，以约 8 步步距在 $8\times8$ 格上比较归一化 RGB 的平均绝对变化，跳过小于 $10^{-4}$ 的位置。堆中保留高变化候选，按当前时刻过滤后取最后 512 个高分项，再按时间排序 | [候选容量 2,048](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/shared/mem_buffer.py#L26-L46) 与[打分和筛选](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/shared/mem_buffer.py#L150-L210)。亮度或背景运动也可能入选，静态目标未必留下。离线若以整段轨迹统一截堆，晚期变化可能挤出早期候选。过滤了未来帧不等于已验证在线、离线候选完全一致 |
| RMT | 512 个学习槽随帧段更新。旧槽与新特征参与注意力，残差更新并按有效位屏蔽填充，最后读最终槽 | [RMT 更新](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/representation/rmt.py#L127-L197) 和[读出](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/representation/recur_mem.py#L59-L101)。槽数是状态分辨率，无法直接换算为可精确重放的原始帧数 |
| TTT | 两头线性快权重在每批 64 个位置上更新。对键 $K$ 拟合 $\mathrm{LN}(KW+b)\approx V-K$，按位置学习率累加 $W,b$ 的梯度更新，查询读出。最后送出最近 512 个位置的特征 | [内层目标及更新](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/representation/ttt.py#L270-L373)、[配置](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/config/robomme/recurrent-ttt-modul.yaml#L21-L41)。测试时的自监督信号来自当前序列，没有成功回报或跨次纠错目标 |

**两个影响解释的实现差异。** 第一，附录 B.2 写感知特征用最大池化，但[缓存构建调用](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/shared/mem_buffer.py#L92-L120) 与[池化函数默认值](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/shared/data_utils.py#L135-L164) 对应均值池化。仅靠论文无法确认发布权重训练时用的是哪条路径。第二，[循环输入准备](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/shared/mem_buffer.py#L417-L450) 对历史抽帧并限制最多 64 帧，包含当前帧，对示范段另有限额，短历史左填充。[策略内的调用](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/integration/history_pi0.py#L395-L408) 没把跨动作块递归状态传入，返回的状态也未继续传给下一次调用。沿这条路径，系统保留的是历史观测并在所选序列上重算递归表示。不能把表中 TTT 或 RMT 的成绩解释成无限流式更新且总存储固定时的上限。

### 5　记忆怎样进入动作，以及为什么恰好是 14 个策略

[§4.2](https://arxiv.org/html/2603.04639v3#S4.SS2)<!--ref:dai2026robomme--><!--anchor:section:4.2-->、[策略枚举](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/scripts/finetune_mme_vla_suite.sh#L1-L18) 和[融合实现](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/integration/history_gemma.py#L135-L185) 合看，训练的低层策略数是 $2+2\times3+2\times3=14$。两种符号策略各可换用真值 Oracle、仅提示 Gemini-2.5-Pro 或监督微调 Qwen3-VL-4B，故结果表的符号部分有六行。改变高层预测器没有增加低层策略的种类。

| 入口 | 信息流与代价 |
|---|---|
| 符号 | 扩展语言长度，让子目标与任务进入统一文本前缀。附录中的 512 个语言位置还要容纳指令 |
| Context | 读出投到 2,048 维，[拼入前缀](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/integration/history_pi0.py#L432-L444)。基础 512 个当前视觉位置与 64 个语言位置再加 512 个历史位置，共 1,088。历史可改变当前的多模态表示 |
| Modul | 1,024 维记忆供动作分支每层前馈之前交叉注意力读取，再生成缩放和平移，额外约 80M 参数。主视觉语言通路无需读历史 |
| Expert | 独立宽度 1,024、18 层的记忆分支，增加约 190M。动作可看视觉语言与记忆两个分支，两者互不可见。信息隔离同时改变了模型容量 |

[训练前向](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/integration/history_pi0.py#L557-L638) 使用 $x_t=t\epsilon+(1-t)A$，用均方误差让专家预测速度 $\epsilon-A$。[推理](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/integration/history_pi0.py#L641-L695) 缓存条件前缀，[动作迭代](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/models/integration/history_pi0.py#L729-L760) 默认 10 步欧拉积分。这个缓存主要避免同一动作块去噪时重复编码，和跨时刻的历史库职责不同。跨架构迁移时，选帧和子目标接口可直接变成输入条件。Modul 和 Expert 则要求能访问动作分支的中间层或注意力掩码。

### 6　数据构造、划分、监督及训练量

环境按预设路点产生稠密轨迹，加入约 5% 路点扰动再恢复，按杂乱程度、时长和动力学划难度。只保留规划器能完成的情形。1,600 条示范约 77 万步，包含恢复片段，但没有将一次独立的失败尝试与下一次重试配对。[环境划分说明](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/readme.md#L87-L114) 和[配置解析](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/src/robomme/env_record_wrapper/episode_config_resolver.py#L145-L171) 给出固定种子下的数据入口。

| 集合 | 每任务 / 全部 16 项 | 用途和边界 |
|---|---:|---|
| train | 100 / 1,600 | 成功示范用于多任务训练 |
| val | 50 / 800 | 仓库给出独立验证入口。主表按最后三个检查点汇总，未查到用验证集选最好检查点的依据 |
| test | 50 / 800 | 固定评测种子，论文说明与训练不同。未逐项核遍全部 JSON 种子或场景重复 |
| ood_test | 20 / 320 | 后续配置外推集，默认执行 1,500 步。另有 RoboMME-Plus，均不计入 v3 主表 |

[轨迹转换器](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/dataset_builder/build_robomme_dataset.py#L254-L305) 从 H5 按步读入，缓存前置示范和执行期的特征，动作监督样本来自执行段。由此能区分“以示范为历史”与“要求逐帧预测示范者的动作”。[训练样本分支](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/training/dataset.py#L190-L249) 还会选择子目标来源，并可对坐标施加扰动。

- **符号高层。** [附录 B.1 表 5](https://arxiv.org/html/2603.04639v3#A2.SS1)<!--ref:dai2026robomme--><!--anchor:section:B.1--> 报告 Qwen3-VL-4B-Instruct，用标注的下一子目标做监督微调，LoRA 秩 16、缩放系数 32，学习率 $10^{-4}$，2 轮、预热占 5%、ZeRO-2、batch 48。[公开脚本](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/scripts/finetune_vlm_subgoal_predictor.sh#L16-L45) 冻结视觉与对齐模块，最大长度 3,200，4 进程 × 每卡 4 × 累积 4，按通常单节点数据并行计算有效 batch 为 64。这个脚本不能原样当作表 5 的训练记录。
- **低层策略。** [附录 B.2 表 6](https://arxiv.org/html/2603.04639v3#A2.SS2) 报告从 π0.5 初始化，冻结 SigLIP 视觉编码器并预计算历史视觉特征，更新视觉语言专家、动作专家和记忆参数，去掉本体状态输入。FSDP、AdamW，$\beta=(0.9,0.95)$，权重衰减 0，梯度裁剪 1，预热 10k 至 $5\times10^{-5}$ 后保持，EMA 0.999。80k 次更新，符号和感知 batch 64，循环 batch 16。[默认配置](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/training/config.py#L590-L618) 的调度虽命名为余弦，峰值与终值相同。[训练入口](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/scripts/train.py#L348-L367) 读取具体策略配置，[损失聚合](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/scripts/train.py#L230-L231) 取均值。
- **循环训练。** 随机取轨迹和时间步，执行段约每 16 步取帧，示范段最多 40 帧，合并后至多 64 帧 × 64 个位置。通过 64 个递归步反传，RMT 监督落在末步，TTT 读出最后 8 步。论文给出的 TTT 快权重为 $512\times512$，基础学习率 0.01，进行查询和键的归一化，内层裁剪为 5。这里的 512 个输出位置最多来自 4,096 个输入位置。
- **成本。** 论文的符号、感知、TTT 各用 4 张 A40，约 3 天、3–4 天、5–6 天。RMT 用两张 H100 约 2–3 天。相同步数下名义样本抽取次数为 512 万与 128 万，循环策略只有四分之一。固定读出 512 个位置没有固定输入历史、训练样本数、参数或算力。
### 7　闭环评测和计分的实际路径

1. [种子与步数解析](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/src/robomme/env_record_wrapper/episode_config_resolver.py#L97-L128) 的普通环境通用上限是 10,000 步。[基准示例](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/scripts/evaluation.py#L61-L90) 与[论文用的策略包装](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/env_runner.py#L26-L65) 选 test 并显式限制到 1,300 步。直接使用构造器默认值会改变允许试错和等待的时间。
2. [评测器初始化](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/eval.py#L79-L124) 按回合重置，处理可能存在的示范。[推理循环](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/eval.py#L167-L216) 把新观测送到缓存，再请求动作。[策略端](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/src/mme_vla_suite/policies/policy.py#L103-L154) 区分重置与追加。训练预测 20 步，评测执行前 16 步。即使策略记对了目标，也有可能在下一次规划前错过时机。
3. [终止包装器](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/src/robomme/env_record_wrapper/DemonstrationWrapper.py#L678-L699) 区分成功、失败、超时、继续和异常。[StopCube](https://github.com/RoboMME/robomme_benchmark/blob/89e348293bb15d831e5203c423c97540bb313c84/src/robomme/robomme_env/StopCube.py#L320-L376) 的错误轮次、过早按下或错过期限会触发失败。这项的正确计数与按时控制在最终得分中不可分。
4. [结果写入与聚合](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/examples/robomme/eval.py#L314-L352) 按回合保存，恢复时跳过已记录项。每任务先取成功比例，再等权平均。异常可能写成字符串 `error`，仍留在数值汇总里将影响求和。不能把未完成的日志直接解释为完整的 800 次结果。
5. [§5.1](https://arxiv.org/html/2603.04639v3#S5.SS1)<!--ref:dai2026robomme--><!--anchor:section:5.1--> 规定主套件按 3 个随机种子、每种子最后 3 个检查点共 9 组汇总，其他方法按 3 组。连续检查点共享训练过程，因此没有 9 个独立的训练种子。论文的 ± 按原表保留，不将其换算为独立重复下的置信区间。

### 8　结果、任务依赖性和反例

表中是作者报告的成功率百分比。14 个低层变体各占一行，符号策略先用 QwenVL。对照为套件之外的方法。[主表 3](https://arxiv.org/html/2603.04639v3#S5.SS2)<!--ref:dai2026robomme--><!--anchor:section:5.2--> 给出逐任务均值，[附录 C.2 表 12](https://arxiv.org/html/2603.04639v3#A3.SS2)<!--ref:dai2026robomme--><!--anchor:section:C.2--> 给出下列分组值和波动。

| 策略 | 入口 / 高层 | 计数 | 遮挡跟踪 | 指称 | 模仿 | 总体 |
|---|---|---:|---:|---:|---:|---:|
| 1 SimpleSG | QwenVL | 44.61 | 19.61 | 25.22 | 26.56 | 29.00 ± 0.39 |
| 2 GroundSG | QwenVL | 38.00 | 39.34 | 31.56 | 21.89 | 32.70 ± 0.61 |
| 3 TokenDrop | Context | 57.89 | 26.89 | 23.72 | 29.43 | 34.50 ± 0.89 |
| 4 TokenDrop | Modul | 52.33 | 26.83 | 34.72 | 38.28 | 38.04 ± 0.82 |
| 5 TokenDrop | Expert | 59.44 | 23.61 | 25.33 | 31.06 | 34.86 ± 0.93 |
| 6 FrameSamp | Context | 50.14 | 23.31 | 20.95 | 28.33 | 30.68 ± 1.17 |
| 7 FrameSamp | Modul | 65.22 | 25.11 | 36.33 | **51.39** | **44.51 ± 0.77** |
| 8 FrameSamp | Expert | **66.78** | 25.17 | 24.11 | 28.94 | 36.25 ± 0.68 |
| 9 TTT | Context | 36.06 | 21.39 | 22.00 | 9.67 | 22.28 ± 1.57 |
| 10 TTT | Modul | 34.53 | 22.17 | 20.42 | 10.72 | 21.96 ± 2.39 |
| 11 TTT | Expert | 36.00 | 22.95 | 19.67 | 10.78 | 22.35 ± 1.74 |
| 12 RMT | Context | 32.17 | 15.39 | 19.72 | 10.56 | 19.46 ± 2.73 |
| 13 RMT | Modul | 34.14 | 15.78 | 21.11 | 9.67 | 20.17 ± 1.27 |
| 14 RMT | Expert | 34.39 | 15.72 | 14.34 | 7.75 | 18.05 ± 1.66 |
| 对照 π0.5 | 当前观测 | 28.78 | 17.00 | 17.17 | 8.78 | 17.93 ± 0.61 |
| 对照 SAM2Act+ | 关键帧动作和规划器 | 35.33 | 26.00 | 16.83 | 7.33 | 21.37 ± 1.82 |
| 对照 MemER | 关键帧、坐标子目标与 GroundSG | 48.83 | **53.17** | **38.00** | 29.50 | 42.38 ± 0.33 |

**原表差异。** RMT+Expert 在主表 3 写成 18.15，表 12 为 18.05。TokenDrop+Modul 在表 3、12 是 38.04，表 16 为 38.02。保留各表口径，未靠四舍五入强行统一。π0.5 附加过往动作在表 3 为 19.73，比基础模型高 1.80 个百分点。

**能不能用文字记住关键信息，取决于谁写文字。** SimpleSG 和 GroundSG 用 Oracle 时为 49.58 ± 1.33 和 84.08 ± 1.86。换成仅提示 Gemini 后为 23.25 ± 0.35 和 11.56 ± 0.97。带坐标的真值子目标能显著降低下游难度，预测坐标也会引入新的失败来源。QwenVL 接收任务内标注微调，Gemini 没有，差距同时包含训练条件。作者复现的 MemER 还使用了带坐标的标注和 GroundSG 执行器，不能视为原论文模型直接测试的分数。

**看同一功能，结论还会改变。** [附录 C.3 表 13–14](https://arxiv.org/html/2603.04639v3#A3.SS3) 按功能重分组。显著离散事件上 SimpleSG+QwenVL 为 84.96，FrameSamp+Modul 为 68.22。持续运动上二者分别为 7.34 和 54.95。动态场景改变时 MemER 为 54.67，FrameSamp+Modul 为 22.07。长视频组 TokenDrop+Modul 为 47.78，略高于 FrameSamp+Modul 的 46.00，正文笼统称后者在长时任务最佳需要收窄。该组只有两项，时间敏感组仅有 StopCube。

**预算、注意力与因果证据。** [附录 C.5 表 16–18](https://arxiv.org/html/2603.04639v3#A3.SS5)<!--ref:dai2026robomme--><!--anchor:section:C.5--> 的预算从 64、128、256、512 到 1,024，FrameSamp+Modul 依次 30.42、36.54、42.90、44.51、45.87，TokenDrop+Modul 依次 18.11、32.76、36.36、38.02、40.17。另在 160 个回合分析注意力，FrameSamp+Expert 平均分给记忆 1.3%，跨层峰值 21.8%。调制分支也会产生非零缩放和平移。这些分析与历史有用相符，但无法判断某一条历史事实是否改变正确动作。图 4 估计 GroundSG+QwenVL、MemER 的单次前向计算约为 π0.5 的 3、5 倍，不能代替实机毫秒延迟。

**跨骨干检验。** [附录 C.4 表 15](https://arxiv.org/html/2603.04639v3#A3.SS4) 报告 OpenVLA-OFT 上 SimpleSG 与 GroundSG 配 QwenVL 分别为 21.6 和 19.5，TokenDrop 与 FrameSamp 配 Context 为 9.1 和 9.6。DP-Unet、MemoryVLA 的该文重训结果都低于 10%。这里还改变了策略架构和训练实现，不能以此断言视觉历史对别的动作模型普遍无效。

**实机证据。** [表 4](https://arxiv.org/html/2603.04639v3#S5.SS2) 与[附录 D](https://arxiv.org/html/2603.04639v3#A4)<!--ref:dai2026robomme--><!--anchor:section:D--> 另采 350 条 Franka 示范，15 Hz、50k 步，记忆预算 2,048，用右肩相机建历史。PutFruits 有 50 条，其余各 100 条。按 PutFruits、TrackCube、RepickBlock、DrawPattern 次序，各测 10 次，π0.5 成功 2、1、1、0 次，GroundSG+QwenVL 为 9、3、5、2 次，FrameSamp+Modul 为 6、5、6、8 次。合计 4/40、19/40、25/40。PutFruits 可有人为干预，且该项与 DrawPattern 未给坐标监督。实机使用新数据训练，每项相差一次就是 10 个百分点。

### 9　复现边界和独立判断

- **数据与权重。** [原始 H5 数据目录](https://huggingface.co/datasets/Yinpei/robomme_data_h5/tree/main) 约 56.4 GB。[高层子目标模型目录](https://huggingface.co/Yinpei/vlm_subgoal_predictor/tree/main) 约 3.25 GB。[策略合集](https://huggingface.co/Yinpei/mme_vla_suite/tree/main) 约 118 GB。虽可见 14 个变体的目录，[recurrent-ttt-modul](https://huggingface.co/Yinpei/mme_vla_suite/tree/main/recurrent-ttt-modul) 所见只有 24 字节的配置文本。[作者发布说明](https://github.com/RoboMME/robomme_policy_learning/blob/ac846a9a4aec841e483b1dc5d620dfe426bde853/README.md#L141-L201) 明确循环模型仅发布部分。另核到[单独的 FrameSamp+Modul](https://huggingface.co/Yinpei/perceptual-framesamp-modul/tree/main) 中的 `79999.zip`。未核齐预处理缓存、每个随机种子和最后三个检查点。
- **能复核到哪一步。** 仿真任务、轨迹转换、14 种训练配置的选择、代表性模型的读写路径和计分器均有可追踪源码。真机采集与部署、独立基线的全部适配、模型文件兼容性和报告的随机波动仍缺实跑核验。不能声称已独立复现全表。
- **最有迁移价值的区分。** 在决定哪种表示值得保留之前，先区分历史中需要找回的是单个显著事件、被遮挡对象的身份、事件发生的准确次序，还是连续动作的细节。预录视频对应历史读取，自己触发的场景变化还要求在线写入。二者可以按同一能力分组，证据意义不同。该基准能检验策略在一个回合内是否从历史输入受益，没有直接测量经历第 $k$ 次失败后第 $k+1$ 次尝试能否进步。

### 检索与审计记录

核查截止 2026-12-26。按题名、arXiv、正式论文集、作者站和两个仓库交叉检索。对读首末版正文，重点核 v3 表 1、3–6、12–18、附录 B–D 与具体任务规则。源码按以上两个固定提交静态追踪，重点为 StopCube、划分、缓存、策略前向和评测汇总。Hugging Face 只核页面可见的目录和文件。本文没有下载权重、运行第三方代码或执行仿真。数值是作者报告，样本量换算、实现差异的影响与可迁移性为本调研判断。
