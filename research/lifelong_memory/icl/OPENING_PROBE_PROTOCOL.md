# Step 1 开局注入与通道筛选

本探针继承 `3d3ee32` 的开局统计口径，只实施用户指定的六臂、五任务、诊断种子 `2100..2119`，策略种子 0。短句逐字固定在 `opening_probe_spec.py`。P1 不追加空格；P2/P3 在短句后追加一个换行；P4/P5 在原指令末尾追加 `\nPrior note: <短句>`。

## Amax 执行入口

本机只编辑与 Git 操作。先推送 `research/ora-bf16-baseline`，在 Amax 的对应 checkout 从 GitHub 同步并核对完整 SHA；保留服务器未提交修改，有冲突时使用独立 checkout。下列命令只在 Amax、已核对 SHA 的仓库根目录执行。CPU 离线测试不加载模型或使用 GPU。

```sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native/venv-native/bin/python -B -m unittest research.lifelong_memory.icl.test_opening_probe -v
```

测试通过后，使用实际推送的完整 SHA 替换 `PUSHED_SHA`，运行控制器并保存 stdout/stderr 到新运行目录的 `logs/controller.log`：

```sh
/data1/workspace/gaoyuxuan2/ora-runtime/sim-v1/station/bin/python -Bu -m research.lifelong_memory.icl.opening_probe run PUSHED_SHA
```

控制器仅通过现有 `followup-01/run_card.py` 获取 GPU 1、3、4、5、6，各三条 station/policy lane。每局调用一次 `FreshOra.step`，同一开局观察可经过多个文本轮，直到首个五槽 FSQ 块或模型结束/上下文耗尽；至多提交一次物理动作，关闭本局。不调用写卡、检索或任何 Step 2 入口。总运行硬超时 30 分钟，异常保留已完成局和日志，不自动重跑；已有 manifest 时拒绝覆盖。

## 输出与校验

所有新运行文件仅写入 `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-probe/`。模型目录包含 FSQ 文件，运行前后与官方 ABC 源树、V1 历史目录、调度/预留脚本逐文件比较内容摘要；忽略 `.git` 和 `__pycache__`。不改 `reserve_v2.py`，退出后等待并记录五卡 `79,872 MiB`。

逐局保留真实 prompt/prefix/suffix、全部首动作前生成轨迹及 token ID、解码动作数组、首轮 prefill 耗时、初始图像摘要、完整 GDN/KV/session 复位快照。`prepared_input_delta_P0` 是实际首轮输入长度配对差；另报句子本身、think 前缀和 user 附加串的 token 数，避免把 `Prior note:` 的开销隐去。

600 局完成并释放 GPU 后，在 Amax 运行：

```sh
/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native/venv-native/bin/python -B -m research.lifelong_memory.icl.audit_opening_probe /data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-probe /data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-probe/evidence
```

审计要求完整 600 格、单一运行 SHA、复位通过，并逐任务/种子核对六臂初始指令、状态、三相机图像一致。导出 `episodes.csv`、`summary.csv`、`token_audit.csv`、`samples.csv`、`audit.json`；之后取回数值证据，撰写中文 `ICL_OPENING_PROBE.md` 并一起提交。测试日志、冻结比较、GPU 预留核验也须随报告留证。

统计只计首轮 `</think>` 之前新生成内容；注入前缀和标签后回复不计入字符/框数。与 V1 一致，先对整段开局 strip，再分割 close tag；截断行主表字符/框数缺失，原文仍保存。FSQ 不同率以获得两侧完整五槽的配对为分母，另报分母；动作 L2 是原生解码动作数组的 Frobenius 范数，包含不同量纲的末端目标/夹爪分量，不冒充物理关节距离。

## 判定边界

优先比较 P1−P0 是否复现 V1 的螺母框数激增与抽屉描述坍缩，再比较 P2/P3 与 P4/P5 的任务内字符、框数、异常闭合/截断和动作变化。真实经验对通用句的差异只在同一通道内解释。通道建议须依据五任务结果；如没有满足条件的通道，明确判为无合格通道，不强行选优。

本轮只筛开局形式，不能证明闭环净收益或把动作变化都视为负面。100 个诊断开局未见某种异常也不证明其概率为零；“原生分布最接近”与“逐种子文本/动作完全相同”分别报告。完成 Step 1 报告、推送、Amax SHA 同步与 GPU 核验后停止。
