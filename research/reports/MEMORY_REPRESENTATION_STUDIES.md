# 专题附卷｜控制策略如何压缩历史与读取双路记忆

[返回主报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [原生视频与统一流对照](MEMORY_NATIVE_VLA_STUDIES.md) · 核查截止 2026-12-26

[Mem4Act](#mem4act) 对采样历史重新划窗，向控制器交付固定数量的连续向量。[MemoryVLA](#memoryvla) 在每次决策时先读出过去的感知与语义特征，再更新两路库。**前者限制每次交给动作专家的表示长度，后者还限制每路在线保存的条目数。** 两者都有回合内闭环实验，均未证明把一次失败保存到下一回合就能持续改善策略。

| 技术问题 | Mem4Act | MemoryVLA |
|---|---|---|
| 哪些历史有机会被读到 | 采样范围内所有第三视角，给不同时段分配读槽 | 本回合至今仍在库中的视觉或语义特征，超限会合并 |
| 如何定义内容 | 训练时要求能回答进度问题、重建关键帧的 DINO 表征 | 直接区分视觉底层与多模态高层，由动作损失训练读取器 |
| 怎样接入动作 | 每层读出后调制连续流匹配专家的前馈分支 | 认知向量进入扩散序列，感知向量供 DiT 交叉注意力读取 |
| 对利用的直接证据 | 当前观测不变，替换同任务历史前缀 | 换融合、合并方式及记忆长度的消融，缺少等价的前缀替换 |
| 公开证据 | 完整方法与消融，仓库只有静态项目页及素材 | 两条主要代码分支和另一个评测分支，可核训练及推理路径 |

<a id="mem4act"></a>

## R1 · Mem4Act 把历史覆盖、保留内容和策略使用分开验证

**1　文献与发布核查。** Yun Zhang、Zhiyu Huang、Tianhui Cai、Chen Tang、Wei Wang、Jiaqi Ma，加州大学洛杉矶分校与北卡罗来纳州立大学。[Mem4Act: Learning Effective Latent Memory for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2610.22323)<!--ref:zhang2026mem4act--><!--anchor:section:Abstract-->。**Preprint · Code Not Yet Released**。arXiv 只有 2026-10-15 的 v1。[CoRL 2026 Memory for Robot Foundation Models 工作坊](https://corl2026-memory.github.io/papers.html) 明示非归档，所列[同名稿第 1 页](https://corl2026-memory.github.io/papers/027.pdf#page=1) 的三项设计及三组总成绩与 v1 一致。未核实主会或期刊收录，以下数字均按 arXiv v1。

[项目页](https://handsomeyun.github.io/Mem4Act/) 的 [Code 按钮](https://github.com/HandsomeYun/Mem4Act/blob/32a8eeac2b2a9f8882f58af8fbef576100a6dfc9/docs/index.html#L76-L82) 指回 [HandsomeYun/Mem4Act 唯一可见分支 main](https://github.com/HandsomeYun/Mem4Act/tree/32a8eeac2b2a9f8882f58af8fbef576100a6dfc9)，核查提交 `32a8eeac2b2a9f8882f58af8fbef576100a6dfc9`（2026-10-18）。递归树共 65 个路径，含目录、README、站点 HTML/CSS/JavaScript、图和视频。没有模型、训练、数据生成、推理或评测源码。[README](https://github.com/HandsomeYun/Mem4Act/blob/32a8eeac2b2a9f8882f58af8fbef576100a6dfc9/README.md#L22-L26) 将数据标为待发布。公开基准可单独获取，本次未核到作者额外发布的真机轨迹、完整派生监督或模型权重。没有可追踪的类名或函数，以下为**论文分析**，未独立复现。

**2　研究问题。** 如果两段历史下一步都要伸手拿同一个积木，单靠这步的动作损失无法区分「还差一块」和「还差三块」。即使前缀在输入中，许多学习槽也可能都关注同一次显眼动作。如果早期历史表示不稳定，动作专家还能走当前图像的捷径。作者用窗口约束、辅助标签和分阶段优化分别处理上述三种问题。[§3.1–3.5，图 2](https://arxiv.org/html/2610.22323v1#S3)<!--ref:zhang2026mem4act--><!--anchor:section:3-->

**3　从相机到动作。** 记忆和当前视觉共享冻结的 SigLIP。训练问答与视觉还原分支在推理时退出。

```text
第三视角历史 → 共享 SigLIP → 每帧 16 个空间特征 + 状态、帧龄、阶段与位置
         512 个学习槽 → 局部交叉注意力（32 → 16 → 8 个时间窗）→ 全局槽间自注意力
                                                           ↓ M [512,1024]
       ┌───────────────────────────┬────────────────────────┴────────────┐
    训练时投影至 2048 维      带相对时间的关键帧查询                 每层用动作隐状态读 M
    PaliGemma 做 QA           两层 Perceiver 预测 DINO 网格          逐通道缩放和平移
       └─ 答案损失                 └─ 特征重建损失             ↑ 当前多视角、指令 → π0.5 → 动作块
```

**4　表示与时间覆盖。** [§3.2 式 (1)–(3)](https://arxiv.org/html/2610.22323v1#S3.SS2) 与 [附录 A 式 (S1)](https://arxiv.org/html/2610.22323v1#A1)<!--ref:zhang2026mem4act--><!--anchor:section:A--> 给出 $M_t=f_\phi(O_{1:t})\in\mathbb R^{512\times1024}$。224² 输入经 SigLIP So400m/14 得 $16\times16\times1152$，投影至 2,048 维。对不重叠的 $4\times4$ 区域求均值，再映射到 1,024 维。每张历史图编码为 16 个向量，加入二维位置、关节状态、相对秒数的正弦特征以及示范或执行阶段嵌入。这里未见历史动作指令作为独立字段，实际动作结果由图像和本体感受间接体现。指令直接条件化 QA 和控制，文中式 (1) 的压缩器输入是历史。

设有效帧数为 $N$，某层有 $G$ 个窗。第 $g$ 个窗的左端 $l_g=\lfloor gN/G\rfloor$，右端 $r_g=\max(\lfloor(g+1)N/G\rfloor,l_g+1)$。同组的 $512/G$ 个槽仅从 $[l_g,r_g)$ 的历史特征读出，经过残差与前馈层再进入更粗的分组。三层依次每窗 16、32、64 个槽。$N<G$ 时相邻窗可能重复同一帧。最后的全局自注意力允许跨窗交换。该设计保证每个时段有读取机会，无法保证遮挡前的细小色块经过池化仍然可辨。

**5　历史生命周期。** [附录 A、B](https://arxiv.org/html/2610.22323v1#A2)<!--ref:zhang2026mem4act--><!--anchor:section:B--> 将首帧、等步长中间帧和当前帧组成时间序列，短序列右填充后掩去。前置示范接在执行观测之前。作者称所测轨迹未触发截断。历史里只取前视或头部视角，腕视角只进当前策略。

| 数据 | 来源与采样 | 帧上限 / 池化后历史位置 | 监督关键帧上限 | 输出动作块 |
|---|---|---:|---:|---|
| RoboMME | 30 Hz，每 15 帧，约 2 Hz | 164 / 2,624 | 16 | $20\times8$，7 关节与夹爪 |
| RMBench | 30 Hz，每 30 帧，约 1 Hz | 128 / 2,048 | 12 | $50\times14$，双侧各 6 关节与夹爪 |
| YAM 真机 | 30 Hz RGB，90 Hz 关节插值对齐，头图约 1 Hz | 128 / 2,048 | 未单独核实 | 同场比较的学习策略共用关节动作接口 |

相对年龄和分窗边界均随决策时刻改变，文中每次从学习槽读取已采样历史。没有交代将上一步的 512 个槽原封不动接回下一步的递推式，也未核实线上特征缓存、溢出淘汰和 reset 实现。按公式推算，若仅计算有效配对，$N\ge G$ 时每层槽到图像的注意力配对数为 $16NS/G$，其中 $S=512$，另有末层 $S^2$。若用稠密掩码可能仍按 $16NS$ 分配。即使只保留一份 bf16 的 $M_t$ 也需 1 MiB，未计历史、动作层 K/V 与模型。**固定长度约束作用于策略入口，不能推出整机内存或编码时间恒定。**

**6　训练如何指定记忆内容。** [§3.3–3.5 式 (4)–(10)](https://arxiv.org/html/2610.22323v1#S3.SS3) 与 [附录 A 图 S1、式 (S2)、表 S1](https://arxiv.org/html/2610.22323v1#A1)<!--ref:zhang2026mem4act--><!--anchor:section:3.3--> 将三类目标作用在同一个 $M_t$。

- **QA。** 根据指令和带边界的子目标生成过去事件、当前进度、下一步计划和示范内容。提问次序随机，只有答案位置平均负对数似然。示范阶段问题截在可见时刻，执行期的下一子目标可以作为计划标签。后者带有离线任务知识，部署时没有这份答案输入。冻结语言模型仍能向记忆投影和压缩器传梯度。
- **DINO。** 只监督已出现的首帧及子目标边界。冻结 DINOv3 ViT-L/16，预先缓存 224² 直缩放图像的 $196\times1024$ patch 特征。学习查询加相对时间编码，两层 Perceiver 通过交叉注意力和自注意力读槽。每帧输出 $C_j\in\mathbb R^{196\times16}$、$B_j\in\mathbb R^{16\times1024}$，还原 $\hat D_j=C_jB_j/4+P$，其中 $P$ 是共享空间偏置。只对有效帧、patch 和通道计算均方误差。这个目标约束过去视觉语义，未要求逐像素可逆。
- **动作。** $x_\tau=(1-\tau)A+\tau\epsilon$，以 $\epsilon-A$ 为速度目标做均方误差，$\epsilon$ 为高斯噪声。第 1 阶段 20k 步，训练压缩器、记忆到 VLM 投影和 DINO 解码器，QA 与 DINO 权重各 1，冻结 π0.5。第 2 阶段 60k 步，语言主干、动作专家、记忆及调制与辅助头联合训练，$L=L_{\rm act}+0.05L_{\rm QA}+0.05L_{\rm DINO}$。仅记忆编码器使用 0.1 倍学习率，SigLIP 全程冻结。

两套仿真分别训练，8×RTX PRO 6000 Blackwell，RoboMME 全局 batch 64，RMBench 为 128。AdamW，$\beta=(0.9,0.95)$、$\epsilon=10^{-8}$、权重衰减 $10^{-10}$、全局梯度裁剪 1.0。每阶段重启调度，线性预热 1,000 步到 $5\times10^{-5}$，余弦降至 $5\times10^{-6}$。控制变量比较见[附录 C.5](https://arxiv.org/html/2610.22323v1#A3.SS5)<!--ref:zhang2026mem4act--><!--anchor:section:C.5-->。未核 checkpoint 选择与独立训练种子数。

**7　推理与动作读取。** [§3.4、附录 A 式 (S3)](https://arxiv.org/html/2610.22323v1#S3.SS4)<!--ref:zhang2026mem4act--><!--anchor:section:3.4--> 的 PaliGemma 语言主干为 Gemma-2B，18 层宽 2,048。Gemma-300M 动作专家 18 层宽 1,024，普通注意力 8 头，读取记忆用 4 头。每层通过 $[\gamma,\beta]=W_{\rm mod}\operatorname{CA}(H,M_t,M_t)$ 取得通道调制量，令 $\tilde H=\operatorname{RMSNorm}_{\rm mem}(H)\odot(1+\gamma)+\beta$。前馈分支对其再归一化并通过时间门控接回残差。10 步流匹配推理，输出相对当前关节位置的归一化位移与绝对夹爪命令。历史训练有语言监督，执行无须先生成解释或子任务。

**8　证据。** 下表均为作者给出的总体成功率，单位为 %。除另注外均为 RoboMME，16 项联合训练、每项 100 条成功示范、50 个留出环境种子、每次最多 1,300 步。

| 假设和来源 | 比较结果 | 支持范围 |
|---|---|---|
| [表 4，覆盖](https://arxiv.org/html/2610.22323v1#S4.SS3) | 512 槽时，全历史无时窗掩码 33.25，单层 32 窗 36.00，三层等宽 36.88，32→8 为 43.13，16→8→4 为 45.13，32→16→8 为 49.88，64→32→16 为 47.00 | 固定层数比较，默认多尺度优于重复单尺度。无掩码项仍有 512 槽瓶颈，不能据此拒绝原生长上下文 |
| [表 4，容量](https://arxiv.org/html/2610.22323v1#S4.SS3) | 默认层次下，128 / 256 / 512 / 1,024 槽分别为 40.13 / 44.25 / 49.88 / 42.75 | 容量收益非单调。128 槽结构化方案也高于无时窗 512 槽 |
| [表 5a、附录 B 表 S3，内容](https://arxiv.org/html/2610.22323v1#A2.SS2) | 两阶段仅 QA 辅助 43.25，仅 DINO 45.38，双辅助 49.88。语义组 QA 58.80 对 DINO 55.60，感知组 DINO 50.67 对 QA 45.33，双辅助在感知组 50.33 | 双辅助在同时需要两类信息的子集为 37.60，两个单辅助为 25.20 与 28.80。感知组并未全面超过单 DINO |
| [表 5b、附录 C.5，利用](https://arxiv.org/html/2610.22323v1#S4.SS3)<!--ref:zhang2026mem4act--><!--anchor:section:4.3--> | 正确历史 → 同任务别的轨迹前缀。单阶段全损失 33.38 → 16.63，两阶段冻结记忆 18.38 → 6.75，全速 43.25 → 19.63，0.1 倍 49.88 → 16.13 | 当前视图、本体状态与指令保持不变。最优配置损失 33.75 个百分点，表明行为依赖本回合证据。错配也引入不连续的状态，降幅本身不能量化纯信息价值 |

同为 80k 更新，单阶段动作损失 31.50%，单阶段再加两个辅助损失 33.38%，只差 1.88 点。直接拿 31.50% 与 49.88% 作差会把时间安排、骨干冻结、学习率、调度重启和辅助监督混在一起。两阶段内部比较冻结、全速和 0.1 倍，才更有助于判断预训练表示是否仍需适配动作。[表 5、附录 C.5](https://arxiv.org/html/2610.22323v1#A3.SS5)

| 场景和来源 | 主要对照 | 影响解释的条件 |
|---|---|---|
| [RoboMME 表 1](https://arxiv.org/html/2610.22323v1#S4.SS2)<!--ref:zhang2026mem4act--><!--anchor:section:4.2--> | Mem4Act 49.88%，FrameSamp+Modul 44.51%，MemER 42.38%，π0.5 17.93% | 同样向专家提供 512 个位置，FrameSamp 只给 32 张各 16 个 token 的图。空间保持组 MemER 53.17%，明显高于 Mem4Act 的 31.50% |
| [RMBench 表 2 及附录 C.1、C.3](https://arxiv.org/html/2610.22323v1#A3) | 9 项，各 50 条示范、100 次测试。总分 61.0%，NativeMEM 48.7%，Mem-0 42.0%。$M(1)$ 为 76.8% 对 NativeMEM 75.8%，$M(n)$ 为 41.3% 对 14.8% | Mem4Act 联合训练，NativeMEM 三项引用原值、六项逐任务重训。Observe 为 22% 对 44%，Put Back 同为 100%。表中逐项为 7 胜 1 平 1 负，与正文「8 项超过」有差异 |
| [YAM 表 3、附录 B.4 与 C.4](https://arxiv.org/html/2610.22323v1#A2.SS4) | 4 项各 70 条示范、50 次测试。Cover、Swap、Rearrange、Put Back 为 78%、70%、100%、78%，合计 163/200。FrameSamp+Modul 42%，π0.5 28%，远程零样本策略 42.5% | 学习策略同用 280 条轨迹与相同动作接口，约 10% 示范含恢复并无特殊权重。远程策略直接下笛卡尔目标，数据和动作接口均不同 |
| [附录 D 表 S5–S6](https://arxiv.org/html/2610.22323v1#A4) | A6000、batch 1，Mem4Act 3.548B、489 GFLOPs、7.2 GiB、每周期 335 ms。FrameSamp+Modul 421 G、7.0 GiB、340 ms。π0.5 239 G、6.7 GiB、131 ms | 包含视觉、历史处理和动作块生成。Mem4Act 的 37 次失败中 34 次归为错误行为，3 次进入不可恢复状态。归因按最早决定性失败，成功样本完成时间不能代替全样本控制性能 |

**9　独立判断。** 最有说服力的是把窗口结构、记忆训练和测试时前缀扰动分开报告。辅助监督可以服务其他动作架构，适用条件是有可对齐的子目标及过去关键帧。时间窗分配也可在策略外运行。当前的仿射调制、流时间门控与反向积分依赖连续专家，迁移到纯自回归流时需要另行定义记忆可见性和作用位置。现有结果没有说明未知事件时间、分布外干扰、超容量运行或跨回合纠错时的表现。无法通过项目页验证掩码实现、真实重算范围和训练材料的完整性。

<a id="memoryvla"></a>

## R2 · MemoryVLA 的双路记忆库与两个代码版本

**1　文献、版本和模型身份。** Hao Shi、Bin Xie、Yingfei Liu、Lin Sun、Fengrong Liu、Tiancai Wang、Erjin Zhou、Haoqiang Fan、Xiangyu Zhang、Gao Huang，清华大学、Dexmal、旷视、天津大学、哈尔滨工业大学和阶跃星辰等。[MemoryVLA: Perceptual-Cognitive Memory in Vision-Language-Action Models for Robotic Manipulation](https://arxiv.org/abs/2508.19236)<!--ref:shi2026memoryvla--><!--anchor:section:Abstract--> · [ICLR 2026 官方收录清单](https://iclr.cc/Downloads/2026) · [项目页](https://shihao1895.github.io/MemoryVLA/)。**Peer-reviewed / Published · Code Partially Available**。代码评级按全部实验覆盖，主要策略与仿真训练和评测入口已公开，原始真机轨迹及完整部署环境未核齐。

| 时间或分支 | 核实的范围 |
|---|---|
| [v1，2025-08-26](https://arxiv.org/html/2508.19236v1#S3) 与 [v2，2026-01-30](https://arxiv.org/html/2508.19236v2#S3) | 对读 §3、v1 附录 B 表 7 和 v2 附录 C 表 8，两版都使用双路读取、门控、相邻合并与 16 步扩散动作描述。v2 新增 Mikasa-Robo、额外消融、推理效率和时序基线。后文实验据 v2 |
| [原版 openvla-codebase](https://github.com/shihao1895/MemoryVLA/tree/d732ea9072bc063399ccc817aed74ab172eb50be) | `d732ea9072bc063399ccc817aed74ab172eb50be`，下称 O。另查 [mikasa-robo](https://github.com/shihao1895/MemoryVLA/tree/082ce257bf6f858c127cdbeaa3087df6cb1f618a) 的训练脚本和动作切片 |
| [MemoryVLA+ · dexbotic-codebase](https://github.com/shihao1895/MemoryVLA/tree/4c1cdea0681a105484a77b487f44feaa0df1731f) | `4c1cdea0681a105484a77b487f44feaa0df1731f`，下称 D。加号代表另一个实现。arXiv 版本号与代码分支没有一一对应关系 |
| [MemoryVLA++](https://shihao1895.github.io/MemoryVLA-PP-Web/) | [原仓库发布说明](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/README.md#L12-L45) 另列为扩展工作，相关代码、数据、权重在这一快照仍未打勾。以下不引用 ++ 的数字评价 O 或 D |

**2　问题。** 一个语言末位向量可以表示任务语义，却未必记得同类物体各自的精确位置。密集视觉特征保留局部信息，但难以单靠外观判断任务进度。作者将两类特征都作为当前工作记忆，并令每一路分别查询自己的历史。这里的认知记忆是语言模型计算出的向量，未要求输出可读事件文本。[§3.2–3.3](https://arxiv.org/html/2508.19236v2#S3.SS2)<!--ref:shi2026memoryvla--><!--anchor:section:3.2-->

**3　原版架构。** 图中每一路先读旧库再决定写入值。两条横线的查询与合并分别计算。

```text
第三视角 RGB → DINOv2 + SigLIP ─┬→ SE 压缩 → p → 感知库读出 → 门控 → p̃ → DiT 交叉注意力
                                └→ 投影 + 指令 → LLaMA → c → 认知库读出 → 门控 → c̃
                                                               ↓                  ↓
                       两路独立存储（写原值或融合值）← 选择写入值      噪声时刻嵌入 + c̃
                         超长时各合并相似邻项                         ↓
                                                动作噪声 → 去噪 Transformer → 连续动作
```

**4　表示、读取和门。** [§3 式 (2)–(9)](https://arxiv.org/html/2508.19236v2#S3.SS3)<!--ref:shi2026memoryvla--><!--anchor:section:3.3--> 与 [附录 C、G](https://arxiv.org/html/2508.19236v2#A7) 给出 $p\in\mathbb R^{256\times256}$ 与 $c\in\mathbb R^{1\times4096}$。前者 256 个位置、每位置 256 个通道，后者是 7B Prismatic 语言侧最后有效位置的隐状态。工作记忆就是当步的 $(p,c)$。容量为 $L$ 的 Perceptual-Cognitive Memory Bank（PCMB）分别存带回合内时刻的历史特征。$L=16$ 时感知读取最多访问 4,096 个位置，认知读取最多访问 16 个。若每元素两字节，单条轨迹的特征载荷约 2.125 MiB，$L=256$ 时为 34 MiB，未计模型及临时张量。

对 $x\in\{p,c\}$，以 $x$ 为初始查询，将同路历史沿位置展开，键取 $m_i+\operatorname{TE}(t_i)$，值取 $m_i$，两层交叉注意力加前馈得到 $H_x$。门由当前特征和读出拼接，经投影与 sigmoid 得到。论文写 $\tilde x=g\odot H_x+(1-g)\odot x$。O 的 [GateFusion](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L139-L155) 与[调用顺序](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L316-L320) 则为 $\tilde x=g_{\rm code}\odot x+(1-g_{\rm code})\odot H_x$。可令 $g_{\rm code}=1-g$ 对齐，两者表达能力一致。解读可视化时方向却相反，数值越大越偏向**当前**信息。源码的 `add` 也是等权平均。

**5　生命周期与实现差异。** 同一动作损失可训练读者与当步表征。已落库的张量被切断梯度，未来决策没有沿着整段历史回传。记忆特征与时间的合并还可能影响事件绑定。

| 环节 | O 原版 | D 加号版 |
|---|---|---|
| 视觉来源 | [Prismatic 取投影前 patch](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/prismatic/models/vlms/prismatic.py#L370-L379)，[BottleneckSE](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L402-L410) 压缩 DINOv2 与 SigLIP 拼接结果 | [hook 提取多模态投影器输出](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L747-L758)，[前向](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L602-L631) 以它为感知压缩输入 |
| 两路实现 | [CogMemBank 与 PerMemBank](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L335-L356)，[构造两份对象](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L412-L434) | [PerCogMemBank](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L195-L258) 按角色保存独立的库、读出层与门。统一容器没有将两路合并为一个向量 |
| 注意力和空库 | [单组投影，SDPA 的 dropout 为 0](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L71-L102)。[空库](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L290-L320) 直接把当前值当作检索结果，首步门不改变特征 | [4 头，默认 dropout 0.1](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L82-L132)，[空库仍以当前特征作 K/V，加入此刻编码并执行读取器](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L363-L400)。即使首步没有过去，也可改变输出 |
| 写入什么 | [训练默认值](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/train.py#L68-L80)、[构造与路由](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/train.py#L159-L171) 和[写入分支](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L322-L330) 指向 `update_fused=false`。[Bridge 权重配置](https://huggingface.co/shihao1895/memvla-bridge/blob/main/config.yaml) 与 [Mikasa 配置](https://huggingface.co/shihao1895/memvla-mikasa/blob/main/config.json) 也为 false，写入当步原值 | [默认 true](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/exp/memvla_exp.py#L198-L236)，[按标志选择](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L395-L410)，[LIBERO Spatial 检查点](https://huggingface.co/shihao1895/memvla-plus-libero-spatial/blob/main/checkpoint/config.json) 确为 true，融合结果可递归影响更远时刻 |
| 合并与时间 | [相邻条目按对应位置余弦相似度取平均](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L211-L251)，选择分数最高的一对。特征等权平均，保留早时刻，删除后一项 | [相同特征合并规则，时间也取均值](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L264-L305)。两边均用 `detach().clone()`，未按已合并条目的原始帧数加权 |
| 训练回合隔离 | [group 每批清理、组边界再清理，stream 依据 episode ID 换库](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L267-L289) | [模型含 group、stream 和 parallel_stream 分支](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L329-L361)，但[该版本采样器](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/exp/mem_trainer.py#L289-L298) 只实现 group，其他模式显式抛出未实现异常 |

**最重要的论文与代码差异是写回值。** 论文图 3 和式 (9) 描述将融合值入库。O 的两份公开训练配置都选择融合前特征。这仍然允许当前动作读取过去，但并不会把这次检索结果再编码进下一条记录。D 的一个公开 checkpoint 与论文的融合写回一致，却同时更换视觉、语言主干和读出层。只看两个分支的成绩无法确定写回选择的贡献。

另一个会影响复核的细节是 D 的注意力直接传入 `dropout_p=self.dropout`，构造时没有显式改写默认值。[PyTorch 的 SDPA 说明](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html) 要求推理时显式传 0 才关闭该函数的 dropout。按所读调用路径，单靠 `eval()` 仍可能有额外随机性，未实测影响幅度。

**6　训练、样本时序与目标。** [论文 §4.1、附录 C](https://arxiv.org/html/2508.19236v2#A3)<!--ref:shi2026memoryvla--><!--anchor:section:C--> 采用 8×A100、FSDP、每卡 32、全局 batch 256、学习率 $2\times10^{-5}$、最大梯度范数 1.0、每条动作重复 4 次采扩散噪声。O 的 [Bridge 脚本](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/script/train/bridge/train_bridge.sh#L26-L50) 与 [FSDP 优化分支](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/training/strategies/fsdp.py#L255-L275) 对应 AdamW、常数学习率。上述 Bridge 训练配置记录视觉和语言均未冻结、权重衰减 0。按 [O 的训练说明](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/README.md#L194-L227)，LIBERO 用 OpenVLA-7B 初始化，Bridge 与 Fractal 用 CogACT-Large。

| 数据与入口 | 训练和选模 | 实现核对 |
|---|---|---|
| Bridge v2 / Fractal RT-1 | 50k / 80k 步，每 2.5k / 5k 验证并报最佳，$L=16$ | [物化入口](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/materialize.py#L66-L93) 和 [StreamRLDSDataset](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/datasets/datasets.py#L293-L314) 按 episode 顺序展开帧，跨 batch 可延续同回合库 |
| LIBERO | Spatial、Object、Goal 各 20k；Long-10 和 Long-90 联训 40k，每 1k 验证，单任务 50 次测试 | [训练入口](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/script/train/libero/train_libero_100.sh#L26-L45) 走 group。[抽样逻辑](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/datasets/rlds/dataset.py#L714-L735) 每条抽 16 帧后按时间排序，短轨迹重复末帧。这种组内邻接未必是物理上相邻两帧 |
| Mikasa-Robo | 5 项各 250 示范，共 1,250 条，联合 20k 步，每 1k 验证，单项测 100 回合 | [独立脚本](https://github.com/shihao1895/MemoryVLA/blob/082ce257bf6f858c127cdbeaa3087df6cb1f618a/script/train/mikasa/train_mikasa.sh#L9-L44) 和[该分支动作切片](https://github.com/shihao1895/MemoryVLA/blob/082ce257bf6f858c127cdbeaa3087df6cb1f618a/vla/memory_vla.py#L569-L572) 是 `future_action_window_size=3` 加当步，即 **4 步**。公开模型配置亦为 3，不能套用主文统一的 16 步 |
| 真机 Franka、WidowX | 一般任务每项 50–150 示范，长任务每项 200–300 条，5k–20k 步；一般任务 $L=16$，长任务 $L=256$ | [真机例程](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/script/train/real_world/train_real.sh#L39-L46) 显式采用 stream 与 256。未核真机所有任务的独立运行参数 |

[训练循环](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/training/strategies/base_strategy.py#L164-L181) → [MemoryVLA.forward](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L521-L565) → [ActionModel.loss](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/action_model/action_model.py#L56-L74)。从 attention mask 找最后有效位置，提取感知特征，两库按 batch 内顺序读写完才重复动作与条件。对每份样本重新采样扩散步 $k$ 和噪声 $\epsilon$，令 $A_k=q(A_0,k,\epsilon)$，实际监督为
$$
L_{\rm O}=\mathbb E\|\epsilon_\theta(A_k,k,\tilde c,\tilde p)-\epsilon\|^2.
$$
论文 §3.4 概括为预测动作与目标动作的 MSE，**实际训练目标是噪声**。D 也走[动作头损失](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/action_model/action_models.py#L70-L90)，[模型返回](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L633-L660) 虽名为 CausalLM，仍由连续动作损失训练。未见以语言化记忆质量、检索正确性或下一回合回报作为独立目标。

**7　闭环推理与动作专家。** [SimplerEnv 评测](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/evaluation/simpler_env/maniskill2_evaluator.py#L98-L114) 在每回合首步传字符串 `'True'`，[策略包装层](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/evaluation/simpler_env/vla_policy.py#L135-L151) 将它送给 [predict_action](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/vla/memory_vla.py#L755-L833)，清理两路库并把步号归零。随后 episode ID 固定为 0，每次模型调用递增计数。该时钟是查询次序，不必等于真实执行的每个控制 tick。在重置依赖外部标志时，把两个调用者的请求交错到同一个策略实例有串库风险。D 的[首帧与 DDIM 路径](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/dexbotic/model/memvla/memvla_arch.py#L665-L745) 同样依赖显式标志。

[DiT.forward](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/action_model/models.py#L279-L301) 先把认知嵌入与扩散时间嵌入相加，前置到动作 token。每个 [DiTBlock](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/action_model/models.py#L153-L163) 对整段自注意力，再以感知 token 为 K/V 做交叉注意力。O 的默认控制输出为 $16\times7$，含三维末端位移、旋转和夹爪。DDIM 10 步，CFG 1.5。无条件分支只替换认知向量，感知特征同样存在于两半样本中。按[附录 D](https://arxiv.org/html/2508.19236v2#A4)<!--ref:shi2026memoryvla--><!--anchor:section:D-->，Bridge、Fractal 还做自适应动作集成，窗口分别为 7、2；LIBERO 和 Mikasa 不做集成。

**8　实验结果与核查。** 指标按论文，原版和加号版分开。论文对多次验证取最佳的说明意味着分数有选模效应，未核实所有评测种子是否和选模完全隔离。

| 原始表和评价条件 | 作者结果 | 支持与限制 |
|---|---|---|
| [表 1–3，仿真](https://arxiv.org/html/2508.19236v2#S4.SS2)<!--ref:shi2026memoryvla--><!--anchor:section:4.2--> | Bridge 71.9%，CogACT-Large 57.3%，CronusVLA 60.4%，π0-Beta 68.4%。Fractal 的 VM/VA 为 77.7/67.7%，平均 72.7%。LIBERO 五套件 96.5%，CogACT 93.2% | Bridge 相对 CogACT 的 +14.6 点不等于相对表内最强数字的差距，后者为 3.5 点且观察输入不同。LIBERO 另有四套件口径，不能混表 |
| [表 4，Mikasa](https://arxiv.org/html/2508.19236v2#S4.SS4)<!--ref:shi2026memoryvla--><!--anchor:section:4.4--> | 平均 41.2%，π0 29.4%，OpenVLA-OFT 28.4%。ShellGameTouch 为 88% 对 OpenVLA-OFT 的 47% | 原文称所有任务均领先，与表格不符。Intercept 为 24%，π0 为 42%。RememberColor3 为 44%，OpenVLA-OFT 为 59% |
| [表 5，真机](https://arxiv.org/html/2508.19236v2#S4.SS5) | 6 项一般任务 85%，CogACT 76%。6 项长时任务 83%，CogACT 57%。摘要给出总体 84% | 一般任务各 15 次，水果任务 25 次。长任务各 10–15 次，按子目标分步给分。83% 不能解释为完全成功的轨迹比例 |
| [表 6–7 与附录 G 表 10–14](https://arxiv.org/html/2508.19236v2#A7)<!--ref:shi2026memoryvla--><!--anchor:section:G--> | Bridge 仅认知 63.5%，仅感知 64.6%，双路 71.9%。去时间位置 69.8%，等权融合 67.7%，FIFO 66.7%。长度 4/16/64 为 67.7/71.9/67.7% | Clean Table & Count 长度 64/256/512 对应 78/84/81 分。LIBERO Long-90 的 16 与 32 同为 95.6%，合并相对 FIFO 只多 0.7 点。收益依赖任务 |
| [附录 H 表 15](https://arxiv.org/html/2508.19236v2#A8) | bf16，重复 300 次，4090 上基线 187 ms，双路 194 ms，报告显存 15.8 → 16.6 GB。H20 上 236 → 246 ms | $16/0.194\approx82.5$ 是按动作样本折算的每秒吞吐，重规划约每秒 5.15 块。未核计时对应哪个库长 |

[O 仓库对照表](https://github.com/shihao1895/MemoryVLA/blob/d732ea9072bc063399ccc817aed74ab172eb50be/README.md#L61-L87) 的 Bridge 为 O 71.9%、D 84.4%，LIBERO 分套件均分均为 96.5%，D 混训为 97.1%。D 的 [Simpler 示例](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/playground/benchmarks/simpler/simpler_memvla.py#L33-L71) 改为 Dexbotic-Base-Cont、DiT-B、组采样和 5 epoch。D 的 [LIBERO Spatial 示例](https://github.com/shihao1895/MemoryVLA/blob/4c1cdea0681a105484a77b487f44feaa0df1731f/playground/benchmarks/libero/libero_spatial_memvla.py#L32-L63) 则为 Dexbotic-Base、DiT-L、75 epoch。对应的 [D 检查点配置](https://huggingface.co/shihao1895/memvla-plus-libero-spatial/blob/main/checkpoint/config.json) 标注 Qwen2.5-7B、CLIP ViT-L/14-336、隐层宽度 3,584、动作维 7、块长 16。仅凭分支名不能推断所有任务一定用同一组骨干与动作专家。

**9　独立判断与迁移边界。** 可分离的机制包括按抽象层次分别存储，以当步上下文查询局部细节与高层语义，独立合并相邻冗余条目，并对近期和历史表示做按通道门控。两路各自合并可能丢失同一时刻的精确配对。当前工作没有显式保存「发出的动作—观测后果」或验证跨回合错误修正。原版的认知向量与噪声时间叠加、整块非因果去噪、感知侧交叉注意力及 CFG 依赖独立专家。统一自回归序列可以接收这些历史向量，但必须另外确定哪些前缀位置可见、写回发生在动作前还是观察到结果之后，以及该读出与动作监督的连接方式。加号分支同样保留扩散头，不能作为自回归动作流已经受益的证据。

### 数据与权重审计

[作者集合](https://huggingface.co/collections/shihao1895/memoryvla) 下可看到模型和日志。已检查 [O 的 Bridge 权重文件](https://huggingface.co/shihao1895/memvla-bridge/tree/main/checkpoints)（单个约 33.5 GB 的 .pt）、[D 的 Bridge 权重目录](https://huggingface.co/shihao1895/memvla-plus-bridge/tree/main/checkpoint)（4 个 safetensors 分片，约 16.8 GB）。检查了 [O 的 LIBERO](https://huggingface.co/datasets/shihao1895/libero-rlds/tree/main)、[Bridge](https://huggingface.co/datasets/shihao1895/bridge-rlds/tree/main)、[Fractal](https://huggingface.co/datasets/shihao1895/fractal-rlds/tree/main) 三个 RLDS 目录和 [D 的 LIBERO 目录](https://huggingface.co/datasets/shihao1895/libero-dex/tree/main)。[Mikasa 仓库](https://huggingface.co/shihao1895/memvla-mikasa/tree/main) 可见模型目录和训练配置，检查点子目录此次未能逐文件确认。链接和大小不构成下载校验、权重兼容性验证或全表复现。

## 阅读记录与转引规则

- **Mem4Act** 对读 arXiv v1 §3–4、表 1–5、附录 A–D 的架构、标签、协议、预算和失败表，工作坊收录页与同名稿首面，检查官方分支、仓库树、README 与网站按钮。未发现可以独立审计的训练实现。
- **MemoryVLA** 对读 arXiv v1/v2 的核心方法、超参数，核查 v2 主实验、附录 C、D、G、H、J，ICLR 清单、作者主页、三个代码分支和上述模型与数据目录。检查范围覆盖采样、前向、缓存更新、扩散目标和首帧重置。未对 ++ 做同等深度审计。
- **方法** 按题名、作者、arXiv、会议与 GitHub 标识交叉检索，GitHub 行链接以快照固定，Hugging Face 页面为所见目录或配置。所有实验数值由作者报告，容量换算与机制评议由本调研给出。没有下载权重、安装环境、执行源码或训练、评测模型。
