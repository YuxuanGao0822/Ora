# Step 2 闭环 Oracle-Experience Ceiling Test

用户于 2026-12-25 指定的固定诊断设计：挂杯、扫纸屑、装盘，每任务 2100–2119，C0/C1/C2 逐字复用 opening_probe_spec.py 的 P0/P4/P5。仅在原 user 指令末尾一次追加；不检索、不写卡、不使用 Query 结果改句子。策略 seed=0；官方 abc_crank 原生预算均768块，保留模型 done / 上下文耗尽的原生终止，不将已经成功当提前终止条件。诊断种子与 Step 1 相同，与 Support 和 V1 Query 互斥，不能称为未经开局筛选的全新测试集。

核心假设：绕开当前检索且采用固定具体经验后，C2 相对 C0 能获得净终局成功或效率改善。竞争解释：通用提示本身已经解释变化，或具体经验在不同场景产生相抵的挽救和退化。C2−C1 区分两者，但措辞、语义和少量长度同时变化，不能识别纯语义机制。

运行前固定主要比较 C2−C0，辅助 C1−C0、C2−C1；逐任务及总计均报告。共同终局成功子集上的效率为条件性描述，不代表全部episode。种子列整列重采样20,000次、95%百分位区间及双侧精确符号翻转；不将“不显著”视为等效或非劣效。没有预注册最小收益或非劣效边界，Go/No-Go是对此固定方案是否值得继续的研究决策，不能把失败宣称为冻结模型利用所有经验的数学上限。开局字符、框数及动作变化仍需实测，Step 1不证明零扰动。

Amax 独立 checkout：/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-ceiling/src。所有执行与测试在 Amax，经 GitHub 同步完整运行 SHA 后进行。仅复用 followup-01/run_card.py 的 GPU 1/3/4/5/6，每卡3 lane。复用 Step 1 的跨进程 station 初始化 flock 和进程池；复用 lifelong_runner.Station.trial 的原生闭环和 completion。所有输出重定向到 lifelong-icl-ceiling，模型、FSQ、官方ABC、V1、Step1与两个调度/预留脚本在运行前后内容哈希核验。保留各episode的 GDN/KV/session reset快照、全部token轨迹及逐块完成日志。

CPU测试：native venv 的 python -B -m research.lifelong_memory.icl.ceiling_test test（先重定向复用测试的临时路径到本轮目录）。控制器：station venv 的 python -Bu -m research.lifelong_memory.icl.ceiling_test run FULL_SHA。不修改预留脚本；结束后核验五卡各79,872 MiB。控制器硬超时8小时、单局1小时，仅清理自己的进程组。断点只跳过同运行SHA且episode与chunk日志齐全的完成局，不重跑已完成局。

regrasp_count沿用V1的夹爪从开到闭阈值过渡次数，是动作代理量，不能当作真实接触重抓次数。wall_s与首次成功墙钟受3 lane共享GPU和任务时长影响；臂顺序按seed轮转，不能将微小计时差宣称为固有推理加速。
