# Memless-DPO 与 A0 的训练对照

2026-12-29 · Amax · `b31c1160c992c2e33b24faa95c5a207847bd6122` · [CPU 验收记录](memless-dpo-cpu-preflight.json)

要检验的是沿用同一 LoRA 训练配方时，移除记忆路径后，共享的 BC 和偏好学习能否解释闭环收益。比较对象为 A0 的 `a0_fsq_mean`，不把 Memless-BC 当作同目标训练的对照。

| 项目 | A0 与 Memless-DPO 匹配结果 |
|---|---|
| 策略与参考的 LoRA 起点 | `w411_memless_fail/final`，all_lm，r=16，alpha=32，LoRA dropout=0 |
| 策略规模 | 152 个投影，304 个张量，18,112,512 个可训练标量。与 A0 首轮 LoRA 的键和形状全等 |
| Train | 同 25 对胜负轨迹，400 个失败转移通过对齐检查。25 对同开场，7 对首动作不同且启用初始偏好项 |
| 训练顺序 | order seed 42，逐个胜负轨迹目录核对 A0 的 100 次配对使用，28 步学习率逐项相等 |
| 目标 | FSQ 条件均值偏好。BC 对 FSQ、Route、Think、首块额外读出的权重为 1、1、0.25、0。整轨 DPO 权重 0.04、β=20，首块 DPO 权重 0.02、β=2 |
| 更新 | AdamW，weight decay 0.01，LR 1.5e-5，2 步预热后沿用 A0 余弦计划，梯度裁剪上限 1，BPTT 窗口 4 轮。每轮 6 批各 4 对、末批 1 对，共 4 轮 |

**对照边界**　Memless-DPO 只有 chosen 和 rejected 两条空上下文路径。无编码器、无记忆包装、无错配分支、无 CT，BC 每次均为空上下文。A0 的 20% 空 BC 掩码在此没有额外作用。训练对齐检查仍读原始失败记录，但不会送入模型。A0 参考策略带初始记忆，Memless-DPO 的参考得分按空上下文重新计算。两臂匹配 LoRA，编码器带来的总参数量、裁剪时参与的参数集合和前向计算量不同。该对照估计移除整套记忆路径的差别，无法单独识别 CT 或前缀的效应。

**冻结与复现**　首批首对 1043 同时用于双遍重放门控，要求初始两项偏好差均为零且梯度有限、非零。首批四对的参考值取未更新策略的首次打分，其余 21 对在首次优化器更新之前全部计算并持久化。参考只保存脱离计算图的分数与各通道统计。训练输出 `checkpoints/memless_dpo_fsq_mean/{epoch_1,epoch_2,epoch_3,epoch_4,final}`，现有目标目录拒绝覆盖。Arena 已注册 `memless_dpo_ep1` 至 `memless_dpo_ep4` 及 `memless_dpo_final`，表示类型均为 `none`。

**CPU 实测**　Amax 隐藏所有 GPU 后，wave4_mem 全套 122 项通过，含 6 项 Memless-DPO 测试。真实 9B 权重配合合成开场及一轮动作，双遍回放 loss 10.75743164，LoRA 梯度范数 37.99735641。按推理方式重载后 304 个张量与初始权重逐项相等，没有编码器。另用标量可微模型完成 28 次 AdamW 更新，核对冻结参考、末批大小、逐轮保存及 final 等于第四轮。这些检查覆盖实现和协议，不能用于推断策略效果。

在 Amax 以原生训练环境、独立 Git 检出和 `CUDA_VISIBLE_DEVICES="" ORA_MEMLESS_CPU_CHECK=1` 复核。运行 `python -Bu -m research.lifelong_memory.wave4_mem.memless_dpo check-data`，随后运行 `python -Bu -m unittest discover -s "$ORA_REPO/research/lifelong_memory/wave4_mem" -t "$ORA_REPO" -p 'test_*.py' -v`。真实训练通过授予的单卡入口运行 `memless_dpo train`。训练数据和参考分数沿用原采集协议。以后闭环比较需先在同一时钟版本列出共同 Dev 种子交叉表。
