# Step 4：Episodic Visual-Motor Video-Experience ICL

用户授权执行的机制试点；运行前锁定此文件。代码、测试、统计仅在 Amax 执行。

- 假说：同任务自身成功经验经原生视频 ICL 前填，能提高冻结 Ora 的闭环终局成功率。
- 竞争解释：视频前填、额外 chat 或采样轮次改变带来通用扰动。D1 使用另一任务成功视频，走相同视觉检索与注入链路；D0 为原生 B0。D2−D0 与 D2−D1 同时报告，D1−D0 诊断通用扰动。
- 两任务 hang_mug_on_mug_rack / load_plates_into_dish_rack；诊断 seed 2100..2109；策略 seed 0；每局原生 768 块。此前 Step 1/2 已使用这些诊断种子，故不是未见过的最终测试集。
- Support 1000..1019 按 seed 升序选已知成功局，B0 重采集到 min(历史 total_chunks, 历史 sustained_success_chunk+18)。以本次截断局 final_success 为准，失败保留并取下一 seed；每任务最终恰好 5 条。截断成功不能证明此后一直成功。
- 保存当前原生 top/base_0_rgb RGB 帧包，每动作块 1 帧，6 Hz。采样复用 plan_chat_video，6144 视频视觉 token 上限、max_fps=6。BICUBIC antialias resize 与官方严格解码分支对齐；帧包没有额外有损视频编码。测试用可控帧源比较官方 decode_chat_video 的返回字节，不声称与任意外部编码视频字节相同。
- 检索只取初始三视图冻结视觉特征均值的余弦相似度（既有特征提取器，float16 key）；文本特征虽由既有提取器返回，不参与距离。D1 在另一任务库也取视觉最近邻。无 Query 轨迹入库。
- 原生观察/本体状态 + 视频 + 原生任务指令和字面 follow the demo；复用 adapter.prepare_text_prefix、Policy.prepare_media 内 eviction_step_ranges、SglangSession.infer_chat 和 HFSession。中间视频段 evict，末段保留，随后 FreshOra.step 原生动作闭环。各段 base、prefill、evict 与 8 个 KV 层长度全部记录。动作流使用原生 30 Hz 动作、每块 5 帧；6 Hz 是经验视频采样频率，不是模型墙钟实时速率。
- Stage A：10 条成功视频；独立 smoke seed 9000，每任务 D2 24 块。门槛为 2/2 正常 think 闭合、连续 24 动作块、完整 GDN/KV reset、视频 <=6144 tokens、每进程峰值 <34 GiB、确实存在被 evict 的中间段且末段保留。每卡 2 lane，分配器上限 34 GiB；不以 smoke 成功率选参数。
- Stage B 必须人工审读 smoke 文本与日志后单独启动，只有 60 个固定单元。单一运行 SHA，库索引摘要锁定。异常保留日志；修复仍遵守本地改代码→GitHub→Amax。
- 统计：终局与曾经成功；三组配对差、挽救/退化；10 个共享种子列作 block，20,000 次 bootstrap 95% CI；精确双侧种子列符号翻转。三任务组（两个任务+汇总）×三个对比的终局检验共 9 项，补报 Holm 校正。共同终局成功对的 Δfirst_success_chunk（负值更快）单独报告，空 bootstrap 不填零。这是条件于结果的描述，不能推断普遍加速。
- Go 仅指值得扩大独立种子验证：技术/审计全部通过，汇总 D2−D0、D2−D1 均至少 +10 pp，两任务对两参照均无负差。否则 No-Go 当前配置。该阈值是资源决策规则，不是显著性/SOTA 声明；CI/p 完整报告。全平局的零宽 bootstrap 不等于等效证据。
- frozen inventory：权重/FSQ、ABC、四套历史实验、run_card/reserve、当前 checkout 的 ora/serving/models。忽略 .git、__pycache__；禁写 bytecode。所有产物在 lifelong-icl-video 下。结束需五张授权卡均恢复 79,872 MiB。
