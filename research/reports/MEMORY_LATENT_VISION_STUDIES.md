# 视觉语言模型的连续记忆｜知识压缩与生成中调用

[返回总报告](MEMORY_FOR_MULTIMODAL_OMNI_ACTION_MODELS_SURVEY.md) · [CoMEM](#comem) · [VisMem](#vismem) · [证据边界](#audit)

**两种方法都生成连续向量，但读取的证据和训练信号不同。** CoMEM 先检索外部图文，再让固定的读者通过答案监督教会压缩器。VisMem 在回答途中用特殊 token 触发隐状态重编码，论文用两阶段强化学习分别优化形成和调用。前者可以预计算知识条目，后者依赖此刻正在生成的内容。两者均未展示让后一个测试回合读取前一次机器人操作结果。

<a id="comem"></a>

## CoMEM　每条图文知识压成 8 个前缀向量

### 1　出版、版本与材料

**Peer-reviewed / Published · Code Partially Available。** Wenyi Wu、Zixuan Song、Kun Zhou、Yifei Shao、Zhiting Hu、Biwei Huang，加州大学圣迭戈分校。[Towards General Continuous Memory for Vision-Language Models](https://papers.nips.cc/paper_files/paper/2025/hash/bb1eb100a213d2eddc45422afd1a28e5-Abstract-Conference.html)，NeurIPS 2025 主会，DOI 10.52202/085713-4287。[arXiv 2505.17670](https://arxiv.org/abs/2505.17670) 于 2025-05-23 首发，2025-07-07 v2，2026-10-31 v3。对读 [v1 §3](https://arxiv.org/html/2505.17670v1#S3)、[出版版](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=5) 及 [v3](https://arxiv.org/html/2505.17670v3#S3)，共享压缩层、每条 8 个查询、训练配方及两行主结果延续。相对初版，出版版与 v3 附录增加向量数、生成与推理迁移、吞吐等分析。

[项目及源码](https://github.com/WenyiWU0111/CoMEM/tree/65de8588ce7fe6d12c1e1e2845858165bd917fdf)，快照 `65de8588ce7fe6d12c1e1e2845858165bd917fdf`。[README](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/README.md#L20-L80) 给出 [WIT](https://github.com/google-research-datasets/wit)、预检索结果、训练数据外链和三种权重。已看到 [Qwen2.5-VL 权重清单](https://huggingface.co/WenyiWU0111/continuous-memory-qwen2.5-800/tree/main) 的七个 safetensors 分片。另列 [Qwen2-VL](https://huggingface.co/WenyiWU0111/continuous-memory-qwen2-800) 和 [LLM](https://huggingface.co/WenyiWU0111/continuous-memory-qwen2.5-llm)，未核齐它们的分片和外部数据文件。仓库有训练、检索、推理、评测代码，入口存在下述缺口。

### 2　问题和假设

给查询图 i 和问题 q，从库中提取可供原 VLM 使用的知识。直接拼接检索结果会引入成千上万个位置和无关信息。同源 VLM 已有图文对齐能力，作者据此尝试让它编码自身能读的表示。检索质量与表示可读性仍然是两个可分离的因素。[§2、表 2](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=3)

### 3　架构与接口

```text
查询图 → 冻结 CLIP → WIT 图像索引 → n 个图文对
                                    ↓ 逐条处理
                    同源 Qwen-VL 编码器 + LoRA → 最后一层序列
                                    ↓ 共享 Q-Former，8 个可学习查询
                           n 组连续记忆向量
                                    ↓
原图与问题 → 原始嵌入 → 前置记忆、重排位置 → 冻结 Qwen-VL 读者 → 文本答案
                                    ↑                             │
                          训练时梯度穿过读者 ← 答案交叉熵 ──────────┘
```

这里的“自身”指使用同源预训练表示。Qwen2.5-VL 路径另行实例化 `model_inf`，由编码分支提供知识隐状态。冻结读者参数仍可对送入读者的浮点向量求导。两条路径的激活与显存开销不能按单次前向估算。[构造函数](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qwenVL_compressor.py#L18-L35) · [训练分支](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/train.py#L129-L190)

### 4　表示、维度和位置

令条目 t 的最终隐状态为 `Eₜ ∈ ℝ^{Lₜ×d}`，初始查询 H₀ 为可训练的 8×d 矩阵。[式 1](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=5) 用相同的层反复更新查询。[PerceiverAttention](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qformer.py#L50-L112) 与 [QFormer](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qformer.py#L115-L169) 将这一过程具体化为

```text
X = W_in Eₜ
U = H + Attention(Q=norm(H), K,V=[norm(X),norm(H)])
H ← U + FFN(U)                     重复 8 轮，权重共享
Vₜ = LayerNorm(W_out H)            [B,8,3584]
reader_input = [V₁,…,Vₙ,E(i,q)]    [B,8n+L_query,3584]
```

默认 16 头，每头 224 维，注意力权重形状为 `[B,16,8,Lₜ+8]`，屏蔽知识 padding，查询之间可互看。8 个槽没有逐帧时间戳、动作或结果标签。条目带有上游视觉位置线索，但[前缀位置函数](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/utils.py#L4-L57)给三个位置轴相同的递增编号，再整体平移原输入位置，未显式保留原二维坐标。原图文仍在外部库。论文按每条平均 643.7 个位置算出约 80 倍压缩，不能据此推断原文件存储、整题长度或端到端耗时同倍缩减。

### 5　生命周期

1. **写库。** 从已有 WIT 图文离线建立图像索引。当前答案不会成为下一题的库项。[附录 B](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=15) 描述冻结 CLIP 余弦检索。[检索脚本](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/retrieval/run_clip_retrieval.py#L96-L123) 加载预提取向量，以 FAISS `IndexFlatL2` 搜索 20 个候选。单位归一化后两种排序等价，所读片段未确认上游所有向量的范数。
2. **读取。** [训练数据入口](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/data.py#L185-L221)保留至多 3 个有效知识图像，[整理批次](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/data.py#L390-L428)分别填充知识并构造 mask。[编码器](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qwenVL_compressor.py#L503-L533)逐条压缩后沿序列维拼接，3 条共 24 个位置。[主评测 §4.1](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=7)约定取 10 条，共 **80 个前缀位置**。候选数、保留条数、每条槽数是三个量。
3. **使用。** [InfoSeek 推理](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-inference/infoseek/run_infoseek_finetunekv_clip.py#L60-L117)装载 checkpoint，按 `similar_num` 截取图文并生成答案。未见结果验证后更新、遗忘或在线策略训练。

### 6　训练信号与运行条件

[§3.3–3.4](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=6) 用 InfoSeek、EVQA、OK-VQA 训练问题及检索结果提示 Qwen2.5-VL，筛留答对的 13.8k 例。抽取其中 200 例，经 GPT-4o-mini 翻译到九种语言，追加 1.8k 例，共 15.6k。有效标签上的目标为 `−Σⱼ log p_frozen(aⱼ | V₁:ₙ,i,q,a<ⱼ)`。[标签与知识分离](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/data.py#L252-L348) → [Trainer 传参](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/trainer.py#L238-L269) → [去掉前缀 logits 后移位交叉熵](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qwenVL_compressor.py#L384-L421)。没有未来任务奖励、重建项或显式检索效用损失。原始训练问题与正式评测分开，未核到独立调参集和逐条去重清单。

论文报告只训练共享压缩器与编码器 rank-16 LoRA，约 200M 参数，占其报告口径的 1.2%，单 H100 约 20 小时，一轮足以得到较好结果。[发布脚本](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/scripts/train/finetune_lora_vision_vlm.sh#L5-L61)采用双卡、每卡 1、梯度累积 8、全局 16、2 轮、bf16、学习率 5×10⁻⁵、权重衰减 0.1、3% 预热和余弦衰减。[参数默认](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/params.py#L8-L20)为 AdamW。LoRA α=32，dropout 0.05，脚本启用视觉 LoRA。训练文件先开启压缩器梯度，再将它和读者排除在 LoRA 目标外，PEFT 包装后实际可训练集合未实测。

### 7　推理与复现障碍

[预填充与解码](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qwenVL_inference.py#L393-L431)支持现场压缩或读已算好的连续向量。后续单步复用本次 `past_key_values`，未见跨题 KV。此路径在单步位置上固定加 8000，不能直接解释为 80 位前缀的长度补偿。还须注意 [train.py 顶层导入](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/train.py#L8-L14) 引入的[压缩类第 12 行](https://github.com/WenyiWU0111/CoMEM/blob/65de8588ce7fe6d12c1e1e2845858165bd917fdf/CoMEM-train/src_vlm/training/qwenVL_compressor.py#L1-L15)要求 `src_test.training.qformer`，快照树中没有该目录，实际文件在 `src_vlm/training`。脚本尚有路径占位。权重存在也不能证明发布命令原样可用。

### 8　指标、消融与成本

| 证据 | 作者报告 | 可支持的解释 |
|---|---|---|
| [表 3](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=8) 六项知识问答 | Qwen2-VL 原版 / RAG / CoMEM 均分 27.8 / 31.1 / 38.7，Qwen2.5-VL 为 30.8 / 27.6 / 35.4 | 同骨干压缩方案提高总体得分，但 Qwen2-VL 的 MRAG 分项为 39.3 / 40.4 / 35.1。ReflectiVA 缺测部分列，不能直接按均分判胜负。 |
| [表 4–5](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=9) 多语言与迁移 | Qwen2.5-Instruct 在 InfoSeek、OVEN 的表列均分从 3.1 到 RAG 的 7.0、VLM 压缩的 17.8 | 有把视觉知识传给语言读者的证据，范围限于所测编码器和读者组合。 |
| [表 6](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=16) InfoSeek | 4、8、16、24 槽分别为 29.48、32.74、30.96、31.10 | 本表峰值在 8，不能推出随规模或任务变化仍最优。 |
| [表 10–11](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=18) InfoSeek | Qwen2-VL 原版 / RAG / CoMEM 为 55.93 / 40.71 / 48.93 token/s，平均位置数 357.6 / 6163.8 / 416.8 | 单 H100 随机 100 例吞吐。压缩减少读者负担，仍低于无检索基线。没有分离索引、压缩、首 token 三段时延。 |

### 9　独立判断

最可靠的结论是固定读者能用学习过的低维接口读取外部知识。普通 RAG 未获得同等答案监督，故相对提升还可能来自蒸馏和筛选答对样本。WIT 与 Wikipedia 来源问题可能共享事实，允许查库时这是可用证据，但不等于模型能记住亲身经历。原表缺少多种子误差。作者[附录 G](https://papers.nips.cc/paper_files/paper/2025/file/bb1eb100a213d2eddc45422afd1a28e5-Paper-Conference.pdf#page=19)也指出动态噪声与跨模型传递限制。对统一自回归架构，前缀和间接梯度路径可迁移。若目标从答题换成控制，压缩器是否保存接触位置、时序及动作后果，单凭上述指标无法确定。

<a id="vismem"></a>

## VisMem　生成过程中选择何时调用哪类表示

### 1　出版、版本与材料

**Peer-reviewed / Published · Code Partially Available。** Xinlei Yu、Chengming Xu、Guibin Zhang、Zhangquan Chen、Yudong Zhang、Yongbo He、Peng-Tao Jiang、Jiangning Zhang、Xiaobin Hu、Shuicheng Yan，新加坡国立大学、复旦大学、清华大学、浙江大学、中国科学技术大学及 vivo。[VisMem: Latent Vision Memory Unlocks Potential of Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=1)，CVPR 2026，31544–31555 页。[arXiv 2511.11007](https://arxiv.org/abs/2511.11007) 于 2025-11-14 首发，2026-02-05 v2。

[v1 表 1](https://arxiv.org/html/2511.11007v1#S4)的原版 / VisMem 均分为 51.0 / 62.8。[作者变更记录](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/README.md#L1-L12) 明确将 Math-Vision 换成 MathVista。[v2](https://arxiv.org/html/2511.11007v2#S4) 与 [CVPR 表 1](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=6) 为 54.5 / 65.5。式 5–8 的形成、调用机制延续，跨版本差值包含基准变化。[旧代码地址](https://github.com/YU-deep/VisMem)已转到 [xlyu0106/VisMem](https://github.com/xlyu0106/VisMem/tree/5654d9ef377d3d6d971813ccd191460cb7290477)，核查 `5654d9ef377d3d6d971813ccd191460cb7290477`。[说明](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/README.md#L27-L69)和[数据接口](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/data/jsonl_dataset.py#L7-L31)接受自备的图像、提示和答案 JSONL。未核到作者发布的最终训练清单或 VisMem 权重，基础 Qwen 权重不能替代。

### 2　问题和假设

生成较长答案时，模型可能丢失对图像细节的依赖，也可能缺乏解释视觉内容的语义知识。作者希望当前生成状态能指示何时补充何种线索。本文的长短主要指**感知与语义功能**，没有给两类向量指定不同的跨会话存活期。

### 3　架构

```text
图像、提示 → Qwen2.5-VL 策略 → 下一 token ── 普通 token ──→ 继续解码
                │                 └── 短 / 长调用标记
视觉和最近一段生成的隐状态 → 共享 Query Builder → 8 个查询
                                      ├→ 短期 Former → 投影 → 8 个向量
                                      └→ 长期 Former ─────→ 16 个向量
                        写入当前生成序列 → 补结束标记 → 继续解码
```

[CVPR 图 2、§3.2–3.3](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=4) 把短分支 LoRA 放在视觉编码器，长分支放在语言模型。**仓库默认路径有差异。** [构造函数](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/model/model.py#L33-L79)允许两个 Tiny Transformer 或同一 PEFT 基座上的两个 adapter。[形成函数](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/model/model.py#L113-L156)默认均通过 `inputs_embeds` 送入同一模型，切换 adapter，短分支尝试外接投影，找不到投影或抛出异常时原样返回。这条路径无法确认短期分支确实执行了独立的视觉塔 LoRA。

### 4　表示

令视觉及最近一段文字隐状态分别有 y、z 个位置。按[式 5–6](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=5)，省略 batch 维后有

```text
H = [V,Y]                            [(y+z),d]
Q = Builder([H,Q_init])[-K:]          [K,d]，K=8
Mⱼ = Formerⱼ([Xⱼ,Q,M_initⱼ])[-Nⱼ:]   [Nⱼ,d]，j ∈ {短,长}
```

[QueryBuilder](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/model/query_builder.py#L7-L50) 默认两层八头，学习一维位置表，上限 2048。查询可看 H，H 不能看尾部查询。生成时[视觉位置截取](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/model/model.py#L85-L110)取首个视觉起止区间，文字侧最多保留最近 1024 个状态。多图任务额外视觉区间如何直接进入这条路径值得注意。形成器参数和初始槽可学习，每次触发生成连续表示，无原始图像存档、动作结果表或跨回合状态差分。

### 5　写入、读取与生命周期

[特殊标记](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/constants.py#L1-L6)为 `<ms_I>`、`<ms_E>`、`<ml_I>`、`<ml_E>`。模型输出调用标记，控制流根据类型构造查询，写入连续向量，自动补结束标记，然后正常解码。短、长一次各占 10、18 个位置，含两端标记。这里的“读”是根据当前隐状态从参数化模块生成内容。一次回答结束后，没有将这些向量写到可供下一例检索的库。

### 6　论文训练目标与实现对读

[CVPR §3.4 式 7–8](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=5)将训练分两阶段。对同一输入生成候选组，S 为任务评分，τ₀ 为无记忆轨迹，τᵣ 为替换调用类型的轨迹。

```text
第一阶段  R₁ = S(τ) − S(τ₀)
第二阶段  R₂ = R₁ − α [max(0,S(τᵣ)−S(τ)) + max(0,mean(S)−S(τ))]
```

先冻结策略，在分隔符处随机调用短或长模块，之后扩展到分隔符之间，更新 Builder 和两个 Former。再冻结形成路径，训练部分策略参数，惩罚选错类型及低于组均值的轨迹。[v2 附录 §7.2 式 12–15](https://arxiv.org/html/2511.11007v2#S7) 给出组内标准化、截断概率比与 KL 正则。若同组共用无记忆基准，减去该常数后再组内中心化，优势不变。文中未充分说明连续 Q、M 的随机分布及概率比实现，以及惩罚如何进入标准化流程。

[附录 §8、表 4](https://arxiv.org/html/2511.11007v2#S8) 列出两阶段复用可用基准的训练划分，另加 Visual CoT、Mulberry，无训练划分的任务只评测。LoRA rank 16、α=32、dropout 0.1，q/v 投影，AdamW、余弦调度、batch 8、2 轮、组大小 16、裁剪 0.2。阶段一 / 二学习率 5×10⁻⁵ / 10⁻⁵，预热比例 0.2 / 0.1，KL 系数 0.015 / 0.030。主实验用 8 张 H200 141GB，未核到总卡时。**表 4 写短 4、长 8，正文及表 11 联合项为短 8、长 16。** 此处架构图按正文绘制。

| 静态核验位置 | 公开路径与论文的差异 |
|---|---|
| [配置文件](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/configs/vismem_qwen25vl7b.yaml#L8-L37) · [配置解析](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/common.py#L13-L42) | YAML 以 `vismem` 作键，读取端取 `main`。默认 K=8、短 8、长 16 恰好相同，但不能按 YAML 推定 LoRA 目标层已生效。 |
| [阶段一入口](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/train_stage1.py#L41-L82) · [stage1_loss](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/trainer/stage1_memory_formation.py#L11-L42) | 固定调用 short，目标为真实答案交叉熵减去已截断梯度的基准交叉熵。因此有效梯度来自带记忆答案，无论文描述的双类型随机调用、轨迹分组或概率比。训练产物写入 epoch 子目录。 |
| [阶段二装载与冻结](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/train_stage2.py#L55-L96) · [采样与更新](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/train_stage2.py#L101-L159) | 从指定目录读 main.pt，输入嵌入梯度只保留四行，结束行乘 0.1。正向和反转调用各一次，按[文本完全匹配](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/trainer/rewards.py#L5-L14)评分，用移动均值代替组均值。更新代码缩进在样本循环之外。 |
| [变量声明](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/train_stage2.py#L19-L36) · [损失入口](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/train_stage2.py#L138-L152) · [SimpleGRPOTrainer](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/trainer/grpo.py#L33-L60) | `reward_ema` 在函数内赋值前先引用，未声明 global，执行到该行将有局部变量错误。即使越过这一处，传入的奖励只有一个值，`rewards − rewards.mean()` 恒为零，策略梯度项消失，另有可选 KL。未见论文的裁剪比值。 |

### 7　推理

[权重与词表](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/utils/qwen_vl.py#L45-L70) 从基座增补特殊标记，新增行默认基于 EOS 加扰动。[生成循环](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/model/model.py#L185-L206) 初始化本次 KV，[调用段](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/model/model.py#L228-L286) 将连续向量作为 `inputs_embeds` 续写同一个 KV。段隐状态清空，KV 仍保留到本次回答结束。触发条件按批量 `any()` 判断，多样本异步触发不具备逐样本独立保证。[infer 入口](https://github.com/xlyu0106/VisMem/blob/5654d9ef377d3d6d971813ccd191460cb7290477/main/cli/infer.py#L14-L43) 接受单条 prompt 和图像，未见加载阶段二 main.pt 的对应步骤。所读代码不足以独立恢复训练好的调用行为。

### 8　结果、习得与代价

- [CVPR 表 1](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=6) 在 Qwen2.5-VL-7B 上给出 12 项均分从 54.5 到 65.5，绝对增加 11.0 分，较 Vision-R1 的 62.5 高 3.0 分。理解、推理、生成三组分别为 68.2、60.2、68.3。部分对照沿用专门数据，未核到逐项多种子区间。
- [表 3](https://openaccess.thecvf.com/content/CVPR2026/papers/Yu_VisMem_Latent_Vision_Memory_Unlocks_Potential_of_Vision-Language_Models_CVPR_2026_paper.pdf#page=8) 的 MV-Math 原版 18.9，每个分隔符都调用降至 17.5，仅短 29.6，仅长 36.1，自适应双分支 41.4。MuirBench 上仅短 65.6 高于仅长 60.2。跳过某类调用会改变总计算量，不能证明两条分支只存各自声称的内容。
- [v2 表 8、9、12](https://arxiv.org/html/2511.11007v2#S9) 的 MMVet 顺序训练从阶段 0 的 78.6 到阶段 3 的 72.1，仍有遗忘。单样本推理 MMVet 从 0.76 到 0.84 秒，MV-Math 从 5.47 到 7.87 秒。MultiTrust 的完整模型耗时在表 9、12 分别为 5.85、3.85 秒，不能合并为一个精确值。

### 9　独立判断

最重要的对照是强制高频调用可能同时拖慢生成、拉低正确率。动态调用对长推理有价值，但尚未分离额外训练、计算量和语义分工各自的贡献。声明按原有数据划分训练有助控制泄漏，缺少训练实例与逐例输出使去重、反事实评分和增益难以独立检查。统一自回归模型具有触发标记和连续插入的接口条件。迁移到连续控制后，每次插入是否造成时延抖动、当前观测是否因解码等待而过期，属于图文问答未覆盖的技术问题。

### 与控制模型的接口对照

将两篇与 [Mem4Act 的阶段监督](MEMORY_REPRESENTATION_STUDIES.md#mem4act) 放在一起，能看出同样的连续表示究竟接收了哪一层反馈。

| 对象 | 谁指定记忆应保留什么 | 谁约束模型使用记忆 | 能直接排除的解释 |
|---|---|---|---|
| CoMEM | 筛选后答案的损失间接约束每条压缩向量 | 固定读者的梯度回到编码器，没有单独学习是否调用 | 读者本身无需为这次压缩训练再调参。仍可能主要受益于答案筛选 |
| VisMem | 论文以带记忆预测相对无记忆的得分训练形成器 | 换类型与低于组均值的惩罚作用于调用策略 | 无条件高频插入并不总有效。缺少等调用预算下的完整训练器核验 |
| Mem4Act | 历史问答和关键帧 DINO 特征重建提供直接目标 | 第二阶段由示范动作速度场及保留的辅助项共同反传 | 机器人上有闭环对照，仍无法据此认为 512 个槽都被读取或可处理下一回合 |

对统一推理与动作流，CoMEM 的前缀需要与接收模型的嵌入宽度、位置和预填充边界兼容。VisMem 的生成中插入还要决定哪些连续位置进入后续推理与动作的共同历史。若只有动作前缀的语言表现改善，仍可能在控制节拍、目标定位或完成判定上失效。三篇原文没有共同测试实时统一动作流，相关收益、混合递归状态适配和跨回合改善均未核实。

<a id="audit"></a>

### 审阅范围

截至 2026-12-26，以论文编号、题名和作者链接交叉核对会议论文集、初版与最新 arXiv、项目仓库及模型卡。CoMEM 主读出版版 §2–4、附录 B–G，VisMem 主读 CVPR §3–4 及 arXiv v2 §7–9。版本比较限于方法、报告口径与列出的结果。源码审计沿上述两条 Qwen2.5-VL 路径进行，未运行程序或下载权重。核心模块公开程度、训练命令能否直跑、数字能否复现分开判断。本文图示为据原文与静态接口重绘，指标均由作者报告。
