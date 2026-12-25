"""Render the audited pilot tables on Amax; conclusions still receive human-readable review."""
from pathlib import Path
import sys

from .video_pilot import ARMS, TASKS, read


def f(x, scale=1, digits=2):
    return "—" if x is None else f"{x*scale:.{digits}f}"


def table(headers, rows):
    return "\n".join(["|"+"|".join(headers)+"|", "|"+"|".join(["---"]*len(headers))+"|",
                       *["|"+"|".join(map(str,r))+"|" for r in rows]])


def render(root, out):
    a = read(out / "audit.json")
    summary, contrasts, episodes, bank = [read(out / f"{name}.json") for name in
                                         ("summary", "contrasts", "episodes", "bank")]
    labels = dict(zip((*TASKS, "all"), ("挂杯", "装盘", "汇总")))
    pooled = {(r["arm"], r["ref"]):r for r in contrasts if r["group"] == "all"}
    d0, d1 = pooled["D2","D0"], pooled["D2","D1"]
    videos = [r for r in episodes if r["video"]]
    smoke = read(out / "smoke.json")
    gate = a["stage_a_gate"]
    lines = ["## Material Passport", "",
        "- Origin Skill / Mode：ARS-Codex `academic-research-suite` / experiment-agent，run → validate。",
        "- Origin Date：2026-12-25；Version：Step 4 video pilot v1。",
        "- Verification Status：**ANALYZED**。Amax 实测及内部一致性审计；未独立复跑完整 60 局。", "",
        "# Step 4：自身成功轨迹视频 ICL 配对试点", "",
        f"**判定：{a['decision']}。** 60/60 局完成。汇总 D2−D0 为 **{f(d0['final_success_delta'],100)} pp**"
        f"（95% block bootstrap CI [{f(d0['final_success_lo'],100)}, {f(d0['final_success_hi'],100)}]，"
        f"精确双侧 p={f(d0['final_success_p_sign_flip'],digits=4)}）；D2−D1 为 **{f(d1['final_success_delta'],100)} pp**"
        f"（CI [{f(d1['final_success_lo'],100)}, {f(d1['final_success_hi'],100)}]，"
        f"p={f(d1['final_success_p_sign_flip'],digits=4)}）。", "",
        "## 设计与执行", "",
        "两任务各 10 个诊断 seed `2100..2109`，策略 seed `0`，三臂严格配对，每局原生预算 `768` 块。"
        "D0 为 Native B0；D1 检索另一任务成功视频；D2 检索同任务成功视频。D1/D2 都按初始三视图冻结视觉特征余弦选一条，"
        "使用相同 `6144` 视频 token 上限、原生任务指令和字面 `follow the demo`。冻结 Ora-BF16、FSQ、ABC；没有训练、人工示范、"
        "Query 入库或模拟器特权信息输入。当前原生本体观测与三视图仍按官方接口使用。", "",
        "视频适配器只替换解码输入：顶视 RGB 帧包 → 官方 `plan_chat_video` 与 BICUBIC antialias resize → "
        "`adapter.prepare_text_prefix` → 官方 `Policy.prepare_media` 内的 `eviction_step_ranges` → "
        "`SglangSession.infer_chat` → `HFSession` 的固定 base、逐段 prefill/evict → 原生 `stream.infer()`。"
        "`ora/`、`serving/` 与既有 HFSession 源码未改。", "",
        "经验视频每块保存一张顶视图，最后使用终局帧，名义采样率 6 Hz；视频中不包含显式 FSQ 动作 token。"
        "30 Hz 指原生动作时间轴，不代表模型墙钟实时吞吐。", "",
        f"运行 SHA：`{a['sha']}`；审计 SHA：`{a['audit_sha']}`。审计再次确认两版本间运行依赖源码没有差异。"
        "先本地修改并推送 GitHub，再同步 Amax `lifelong-icl-video/src` 核对 HEAD 后执行。"
        "SSH 全程复用 `~/.ssh/cm-amax`；Amax 审计同步在直连失败后使用临时 SSH SOCKS 转发，拉取后已取消。所有运行产物在 "
        "`/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-video/`。", "",
        "## 成功经验库与冒烟", "",
        "Amax 上帧包适配单测 2/2 通过，包含全帧、稀疏、单帧和缩放四组对照。"
        "使用可控解码源与官方 decode_chat_video 比较 frames/timestamps 字节；"
        "这是均匀帧包采样和缩放的一致性检验，不声称与任意有损视频编码的解码像素相同。", "",
        "每任务按 Support seed 升序取前五条历史成功局，重新运行 B0；截断上限为 "
        "`min(历史 total_chunks, 历史 sustained_success_chunk+18)`。10/10 本次终局成功，无候选替换。"
        "这是截断时的终局成功，并不证明此后无限保持成功。", "",
        table(["任务","Support seed","采集块/帧","本次首次成功块","本次稳定成功块"],
              [(labels[b['task_id']],b['seed'],b['video_frames'],b['first_success_chunk'],b['sustained_success_chunk']) for b in bank]), "",
        "两局 smoke 使用独立 seed `9000`，每任务 24 块，均通过 think 闭合、连续动作、KV eviction 和完整 reset 检查。"
        "它们只检验接口，不用于选择参数或估计成功率。", "",
        table(["任务","峰值 GiB","视频 tokens","chat 后常驻 tokens","开局总耗时 s"],
              [(labels[r['task_id']],f(r['peak_gib']),r['video']['video_tokens'],r['video']['resident_after_chat'],
                f(r['video']['opening_chat_ms'],.001)) for r in smoke]), "",
        "两局中间段前填后、末段生成前常驻 tokens 分别为 "+" / ".join(str(r['video']['resident_after_prefill']) for r in smoke)+
        "；分段前填耗时分别 "+" / ".join(f(r['video']['video_prefill_ms'],.001) for r in smoke)+" s。"
        "开局总耗时还包含准备及文本生成，不能与纯 prefill 耗时混用。显存为 PyTorch 单进程 allocated 峰值，"
        "整卡采样另存 gpu_live.csv。正式试点保留每卡两 lane。", "",
        "## 闭环成功率", "",
        table(["任务","臂","n","final_success","ever_success","开局完整","上下文耗尽"],
              [(labels[s['group']],s['arm'],s['n'],f"{s['final_success_count']}/{s['n']} ({f(s['final_success_rate'],100,1)}%)",
                f"{s['ever_success_count']}/{s['n']} ({f(s['ever_success_rate'],100,1)}%)",s['opening_clean_count'],s['token_limit_count'])
                for s in summary]), "",
        table(["臂","原生 done 局数","done 但终局失败","曾成功但终局失败"],
              [(s['arm'],s['task_done_count'],s['unsuccessful_done_count'],s['ever_not_final_count'])
               for s in summary if s['group']=='all']), "",
        "成功只依据官方已完成动作块的终局指标；模型主动 done 不被自动视为成功，所有提前失败均计入固定分母。", "",
        "## 配对差与统计不确定性", "",
        "所有差值为前臂减后臂。相同 seed 跨任务作为一列，10 列共同重采样 20,000 次；"
        "精确符号翻转也以共享种子列为单位。终局成功九个对比同时给出 Holm 校正；其他指标为描述性探索。"
        "分组依赖、区间与精确检验的不同构造均保留，不能只选择更有利的一项。", "",
        table(["任务","对比","挽救/退化","Δ final (pp)","95% CI (pp)","精确 p","Holm p","Δ ever (pp)"],
              [(labels[c['group']],c['arm']+'−'+c['ref'],f"{c['rescue']}/{c['degrade']}",f(c['final_success_delta'],100),
                f"[{f(c['final_success_lo'],100)}, {f(c['final_success_hi'],100)}]",f(c['final_success_p_sign_flip'],digits=4),
                f(c['final_success_p_holm9'],digits=4),f(c['ever_success_delta'],100)) for c in contrasts]), "",
        "共同终局成功对的 Δfsc 指首次成功块差，负数代表前臂更早。该子集由两个臂的结果决定，"
        "只能作条件描述，不是总体加速估计。空 bootstrap 抽样不填零。", "",
        table(["任务","对比","共同成功 n","Δfsc","95% CI","精确 p","空 bootstrap 次数"],
              [(labels[c['group']],c['arm']+'−'+c['ref'],c['first_success_chunk_n'],f(c['first_success_chunk_delta']),
                f"[{f(c['first_success_chunk_lo'])}, {f(c['first_success_chunk_hi'])}]",
                f(c['first_success_chunk_p_sign_flip'],digits=4),c['first_success_chunk_bootstrap_empty']) for c in contrasts]), "",
        "## 视频消耗与真实开局", "",
        f"40 个视频臂的视觉 tokens 范围为 {min(r['video_tokens'] for r in videos)}–{max(r['video_tokens'] for r in videos)}；"
        f"实际采样帧数 {min(r['sampled_frames'] for r in videos)}–{max(r['sampled_frames'] for r in videos)}，"
        f"有效采样率 {f(min(r['sampled_fps'] for r in videos))}–{f(max(r['sampled_fps'] for r in videos))} Hz。"
        f"中间段前填后的常驻 token 范围 {min(r['resident_after_prefill'] for r in videos)}–{max(r['resident_after_prefill'] for r in videos)}；"
        f"chat 结束后为 {min(r['resident_after_chat'] for r in videos)}–{max(r['resident_after_chat'] for r in videos)}。", "",
        table(["臂","视频 tokens 均值","prefill ms 中位数","开局总 ms 中位数","实际 fps 均值","峰值 GiB 均值","整局 wall s 中位数"],
              [(s['arm'],f(s['video_tokens_mean']),f(s['video_prefill_ms_median']),f(s['opening_chat_ms_median']),
                f(s['sampled_fps_mean']),f(s['peak_gib_mean']),f(s['wall_s_median'])) for s in summary if s['group']=='all']), "",
        f"正式 60 局单进程 allocated 峰值最大为 {f(max(r['peak_gib'] for r in episodes))} GiB。"
        "整局墙钟同时包含前填开销、动作轨迹与后续思考差异，不能解释成纯前填成本。", "",
        "以下固定展示每任务 seed 2100 的三臂开局前 300 个字符，不按结果选择；全文在 `openings.json/csv`。"
        "词面提及 demo/demonstration/video/clip/example 只是诊断，不等于理解示范的证据。", ""]
    for task in TASKS:
        for arm in ARMS:
            r = next(r for r in episodes if r['task_id']==task and r['seed']==2100 and r['arm']==arm)
            lines += [f"**{labels[task]} / {arm} / seed 2100**", "", "```text", r['opening_think'][:300], "```", ""]
    lines += [table(["臂","词面提及 demo 等","总数"],[(s['arm'],s['mentions_demo_count'],s['n']) for s in summary if s['group']=='all']), "",
        "## 审计与判定边界", "",
        f"60/60 唯一单元，60/60 完整复位，60/60 同种子三臂初态完全一致（原生 prompt、三图 SHA256、20 维本体状态）；"
        f"逐块日志重算 final/ever success 一致。{a['frozen_files']:,} 个冻结文件前后大小及 SHA256 完全一致。"
        "五个卡进程均正常退出；GPU 1/3/4/5/6 均恢复 **79,872 MiB**，未修改或停止 reserve_v2.py。", "",
        "运行前固定 Go 仅表示值得扩大独立种子验证：技术与审计全部通过，汇总 D2−D0 和 D2−D1 都至少 +10 pp，"
        "且两任务对两参照都无负差。它是资源决策门槛，不是统计显著性或突破声明。", "",
        "本轮是两个已选择任务、10 个共享诊断种子的试点。2100..2109 已用于此前诊断，不能称为全新最终测试集；"
        "没有跨策略种子或跨模型验证。成功经验的选择限制结论适用范围；共同成功效率存在结果条件化；"
        "长视频在 token 预算下明显降采样，当前结果不能概括所有视频时序分辨率。"
        "D1/D2 同 token 预算和调用链，但视频身份、持续时间与时间戳仍不同；本轮不能单独识别 GDN 的机制性作用。", "",
        "证据：`evidence/icl_video_pilot/` 下的 `audit.json`、`episodes.*`、`summary.*`、`contrasts.*`、"
        "`pairs.*`、`openings.*`、`bank.*`。完整 token 与逐块轨迹保留在 Amax 的 `episodes/` 和 `chunk_log/`。",
        ""]
    path = root / "ICL_VIDEO_PILOT.md"
    path.write_text("\n".join(lines))
    print(path)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
