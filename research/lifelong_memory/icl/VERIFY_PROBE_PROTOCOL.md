# Step 3A：执行前固定协议

仅 Amax 离线图像推理，不导入或启动 MuJoCo station，不执行 Step 3B。
180 局 Support（9 任务 × 1000..1019）原生 prompt 与 final-0/1/2.jpg，三臂各 180 次独立 Fresh-GDN 会话。
复用冻结 Ora-BF16、原生 prepare_chat、start("",0)/close_episode；空 proprioception，贪婪 temperature=0、top_k=1。
V0/V1 问题逐字相同，仅 enable_thinking=False/True；V2 仅追加用户给定经验原文，不为满足约数而改写。
1024 token 统一上限，保留原始文本、token IDs、截断状态、GDN/KV 开关快照。540 次是自回归单轮生成数，不是底层 token forward 数。

解析只看最终答复开头，thinking 臂必须正常闭合 </think>。大小写、格式不合要求、重复 verdict、截断均单列 unparsed；不补问，不按真值重跑。
TP/FN/TN/FP 不含 unparsed。主要 Recall_fail=TP/全体失败，Spec_win=TN/全体成功，FPR_win=FP/全体成功；另给 parsed-only 比例。
若有 abstention，Spec_win+FPR_win 不必等于 1，F1 的失败分母包含 unparsed_fail；明确报告计数。
单类任务的另一类指标与 BA 为 null，不填零。

每任务、重点四任务、全体分别输出混淆矩阵、BA/Precision/F1、耗时、输出 token 数及 Recall/FPR Wilson 95% CI。
V2−V1、V1−V0 对 Accuracy/Recall/Spec/FPR/BA 分别作配对差、精确 McNemar（BA 不适用）、共享 seed 列整列精确符号翻转。
配对检验只用两臂均可解析样本，显式输出 eligible 数；有缺失时不冒充全样本比较。
所有有效 seed 检验组成一个 Holm family，同时保留原始 p；同种子跨任务可能相关，以 seed-block 检验为主。
样例按任务、臂、TP/FP、seed 升序各取前两条，不按文本是否支持假说选择。

探索性 Step 3B Go 门槛在推理前固定：至少一臂在重点 80 局全部解析，失败召回≥50%，成功误报≤5%。
这是研究决策门槛，不是用户提供的阈值或闭环安全证明；小样本区间、任务异质性与末帧到触发时刻的分布差异必须报告。
V2 经验效用另据 V2−V1 判断，不要求为了 Go 而宣称显著。
Fresh-GDN 没有与旧状态比较，不识别清空状态的因果效应；提示使用 Support 失败形态，不是独立泛化留出。

本地只编辑与 Git；所有单测、推理、统计均在 GitHub 同步且 HEAD 一致后的独立 Amax checkout。
模型/codec（模型目录内）、ABC、三套既有实验、run_card/reserve 文件作前后 SHA256 清单（排除 .git 与 __pycache__），不修改。
五卡仅经 followup-01/run_card.py，每卡 3 独立纯推理 worker；结束等待全部恢复 79,872 MiB。
