"""Wave 2 fast architectural probes on Amax (5 GPUs, ~6 minutes total).

Probe 1 (fold-probe):
  Fresh-GDN Native Motor Mode (`open_motor` + `step`) on all 180 saved Support final frames
  across 9 tasks, testing whether native motor routing + decoded 5x20 displacement separates
  true WIN vs FAIL final frames (vs Step 3A's failed 52-88% FPR text VQA), comparing:
    - F0: Bare Fresh-GDN <fold>
    - F1: Fresh-GDN <fold> + Top-1 Failure Card retrieved from current final-frame RGB (LOO)

Probe 2 (kv-video-probe):
  2x2 causal decoupling of ROMA Hybrid Memory (24 GDN vs 8 Full-Attention KV) on Step 4's
  exact 20 hallucination scenes (hang_mug + load_plates, seeds 2100..2109):
    - A0: Native B0 (KV=0, GDN=0)
    - A1: Step-4 native video (KV=evicted, GDN=6144)
    - A3: Compact keyframe demo kept in BOTH (KV=1024, GDN=1024)
    - A2: ROMA Decoupled Memory (KV=1024 kept, 24 GDN layers zeroed before current frame!)
"""
from __future__ import annotations

import asyncio
from base64 import b64decode, b64encode
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np

from ..icl import lifelong_runner as native
from ..icl import opening_probe as infra
from ..icl.opening_probe_spec import opening_metrics
from .bank import ExperienceBank, TIERS
from .retriever import make_key, retrieve

VIDEO_TASKS = ("hang_mug_on_mug_rack", "load_plates_into_dish_rack")

V1_ROOT = native.R / "lifelong-icl-v1"
V21_ROOT = native.R / "lifelong-icl-v2_1"
VID_ROOT = native.R / "lifelong-icl-video"
ROOT = native.R / "lifelong-wave2-probes"
MODULE = "research.lifelong_memory.icl_v2.wave2_probes"

_COMPLETE_RE = re.compile(
    r"\b(already|all\s+\w+\s+(?:are|stand|hang|rest|inside|sorted|placed|cleared)|"
    r"return(?:ing)?\s+(?:both\s+)?arms?\s+to\s+(?:rest|neutral)|"
    r"neutral\s+pose|table(?:top)?\s+is\s+clear|task\s+is\s+complete|nothing\s+(?:left|remains))\b",
    re.I,
)
_ACTIVE_RE = re.compile(
    r"\b(i'?ll\s+(?:grasp|pick|lift|hang|load|sweep|open|pull|sort|stage|move\s+my|approach|re-?grasp|reacquire|collect|place|turn|pass)|"
    r"bbox_2d)\b",
    re.I,
)


def zero_gdn_states(cache) -> int:
    """Zero all 24 GDN LinearAttentionLayer conv & recurrent states while keeping 8 Full-Attn KV."""
    import torch

    zeroed = 0
    with torch.inference_mode():
        for layer in cache.layers:
            if type(layer).__name__ == "LinearAttentionLayer":
                for k, t in layer.conv_states.items():
                    if t is not None:
                        t.zero_()
                for k, t in layer.recurrent_states.items():
                    if t is not None:
                        t.zero_()
                for k in list(layer.has_previous_state.keys()):
                    layer.has_previous_state[k] = False
                zeroed += 1
    return zeroed


def action_kinematics(actions, ref_state: list[float]) -> dict:
    """Compute physical displacement of decoded 5x20 action chunk vs current 20D robot state."""
    if actions is None:
        return dict(has_action=False, max_ee_disp_m=0.0, mean_ee_disp_m=0.0, chunk_path_m=0.0, max_grip=0.0)
    a = np.asarray(actions, dtype=np.float32).reshape(-1, 2, 10)
    s = np.asarray(ref_state, dtype=np.float32).reshape(2, 10)
    disp = np.linalg.norm(a[:, :, :3] - s[None, :, :3], axis=-1)  # [T, 2]
    path = float(np.linalg.norm(np.diff(a[:, :, :3], axis=0), axis=-1).sum()) if len(a) > 1 else 0.0
    grip = float(a[:, :, 9].max())
    return dict(
        has_action=True,
        max_ee_disp_m=round(float(disp.max()), 4),
        mean_ee_disp_m=round(float(disp.mean()), 4),
        chunk_path_m=round(path, 4),
        max_grip=round(grip, 4),
    )


def classify_opening_intent(text: str, done_flag: bool) -> dict:
    has_comp = bool(_COMPLETE_RE.search(text))
    has_act = bool(_ACTIVE_RE.search(text))
    declares_complete = bool(done_flag or (has_comp and not has_act))
    return dict(has_complete_cue=has_comp, has_active_cue=has_act, declares_complete=declares_complete)


def canonical_neutral_state() -> list[float]:
    ref = V21_ROOT / "eval" / "hang_mug_on_mug_rack" / "B0-2200.json"
    return native.read(ref)["initial_state"]


# ==================== PROBE 1: NATIVE MOTOR-MODE FRESH-GDN <fold> ====================

def run_fold_shard(gpu_idx: int, total_gpus: int):
    from ..icl.cot_injector import FrozenOra

    neutral = canonical_neutral_state()
    jobs = []
    for task_id in TIERS:
        for seed in range(1000, 1020):
            src = V1_ROOT / "support" / task_id / f"B0-{seed}.json"
            fdir = V1_ROOT / "frames" / "support" / task_id / f"B0-{seed}"
            if src.exists() and (fdir / "final-0.jpg").exists():
                jobs.append((task_id, seed, src, fdir))

    shard = [j for i, j in enumerate(jobs) if i % total_gpus == gpu_idx]
    native.log(f"fold-shard {gpu_idx}/{total_gpus}: {len(shard)} of {len(jobs)} final frames")

    async def _run():
        ora = FrozenOra(native.MODEL)
        tok = ora.backend.policy.tokenizer
        try:
            for idx, (task_id, seed, src, fdir) in enumerate(shard, 1):
                row = native.read(src)
                final_imgs = [(fdir / f"final-{i}.jpg").read_bytes() for i in range(3)]
                source_ep = f"support/{task_id}/B0-{seed}"

                # Build LOO failure-only bank for F1 active mid-episode retrieval
                bank_path = V21_ROOT / "banks" / "support" / f"{task_id}.jsonl"
                fail_bank = ExperienceBank(task_id, bank_path)
                fail_bank.cards = [
                    c for c in fail_bank.cards
                    if c["source_episode"] != source_ep and c["outcome_type"] == "failure"
                ]

                for arm in ("F0", "F1"):
                    out_p = ROOT / "fold_probe" / task_id / f"{arm}-{seed}.json"
                    if out_p.exists():
                        continue
                    t0 = perf_counter()
                    suffix, hit_ids, top1 = "", [], None
                    if arm == "F1" and fail_bank.cards:
                        key = make_key(ora, row["prompt"], final_imgs)
                        ora.backend.policy.encoder._observation_layouts.clear()
                        ora.backend.policy.encoder._positions.clear()
                        hit = retrieve(fail_bank, key, tok, "B3_always", seed=seed, top_k=1, use_mmr=False)
                        suffix, hit_ids, top1 = hit.suffix, hit.ids, hit.top1_score

                    eff_prompt = row["prompt"] + suffix if suffix else row["prompt"]
                    opened = await ora.open_motor(eff_prompt, "", "think")
                    hf = ora.stream.session
                    actions, err = None, None
                    try:
                        ans = await ora.step(images=final_imgs, state=neutral)
                        actions = ans.get("actions")
                    except RuntimeError as exc:
                        err = str(exc)
                    finally:
                        ended = await ora.close_episode()

                    om = opening_metrics(hf.trace, tok, hf.protocol.stop_token_id)
                    kin = action_kinematics(actions, neutral)
                    intent = classify_opening_intent(om["opening_new_before_close"], bool(ora.done))
                    native.write(out_p, dict(
                        task_id=task_id, tier=TIERS[task_id], seed=seed, arm=arm,
                        true_final_success=bool(row["final_success"]),
                        true_ever_success=bool(row["ever_success"]),
                        hit_ids=hit_ids, top1_score=top1,
                        done=bool(ora.done), error=err,
                        reset=opened["fresh"] and ended["released"],
                        wall_s=round(perf_counter() - t0, 2),
                        **om, **kin, **intent,
                    ))
                    ora.native.torch.cuda.empty_cache()
                if idx % 6 == 0 or idx == len(shard):
                    native.log(f"fold-shard {gpu_idx}: {idx}/{len(shard)} done")
        finally:
            ora.shutdown()

    asyncio.run(_run())


def summarize_fold_probe():
    files = sorted((ROOT / "fold_probe").glob("*/*.json"))
    rows = [native.read(f) for f in files]
    focus = ("hang_mug_on_mug_rack", "load_plates_into_dish_rack", "sweep_away_paper_scraps_from_table", "put_plastic_bottles_in_bin")
    summary = {}
    for scope_name, pred in [("ALL_9_TASKS", lambda r: True), ("FOCUS_4_TASKS", lambda r: r["task_id"] in focus)]:
        summary[scope_name] = {}
        for arm in ("F0", "F1"):
            ds = [r for r in rows if r["arm"] == arm and pred(r)]
            wins = [r for r in ds if r["true_final_success"]]
            fails = [r for r in ds if not r["true_final_success"]]
            # Predict "incomplete / needs recovery" when NOT declares_complete
            # (or when max_ee_disp_m >= thresh)
            tpr_text = sum(not r["declares_complete"] for r in fails) / max(1, len(fails))
            fpr_text = sum(not r["declares_complete"] for r in wins) / max(1, len(wins))
            ba_text = 0.5 * (tpr_text + (1.0 - fpr_text))
            tpr_done = sum(not r["done"] for r in fails) / max(1, len(fails))
            fpr_done = sum(not r["done"] for r in wins) / max(1, len(wins))
            win_disp = [r["max_ee_disp_m"] for r in wins]
            fail_disp = [r["max_ee_disp_m"] for r in fails]
            # Find best displacement threshold
            best_disp = max(
                (
                    (0.5 * (sum(x >= thr for x in fail_disp) / max(1, len(fail_disp))
                            + sum(x < thr for x in win_disp) / max(1, len(win_disp))),
                     thr,
                     sum(x >= thr for x in fail_disp) / max(1, len(fail_disp)),
                     sum(x >= thr for x in win_disp) / max(1, len(win_disp)))
                    for thr in np.linspace(0.02, 0.45, 44)
                ),
                key=lambda z: z[0],
            )
            summary[scope_name][arm] = dict(
                n=len(ds), n_win=len(wins), n_fail=len(fails),
                text_tpr=round(100 * tpr_text, 1), text_fpr=round(100 * fpr_text, 1), text_ba=round(100 * ba_text, 1),
                done_win_rate=round(100 * (1 - fpr_done), 1), done_fail_rate=round(100 * (1 - tpr_done), 1),
                mean_disp_win_m=round(float(np.mean(win_disp)), 4) if win_disp else None,
                mean_disp_fail_m=round(float(np.mean(fail_disp)), 4) if fail_disp else None,
                best_disp_thr=round(float(best_disp[1]), 3),
                best_disp_tpr=round(100 * best_disp[2], 1),
                best_disp_fpr=round(100 * best_disp[3], 1),
                best_disp_ba=round(100 * best_disp[0], 1),
            )
    # Per-task breakdown for F0
    per_task = {}
    for t in TIERS:
        ds = [r for r in rows if r["arm"] == "F0" and r["task_id"] == t]
        wins = [r for r in ds if r["true_final_success"]]
        fails = [r for r in ds if not r["true_final_success"]]
        per_task[t] = dict(
            n_win=len(wins), n_fail=len(fails),
            win_declared_complete=sum(r["declares_complete"] for r in wins),
            fail_declared_active=sum(not r["declares_complete"] for r in fails),
            win_disp=round(float(np.mean([r["max_ee_disp_m"] for r in wins])), 4) if wins else None,
            fail_disp=round(float(np.mean([r["max_ee_disp_m"] for r in fails])), 4) if fails else None,
        )
    out = dict(total=len(rows), scopes=summary, per_task_F0=per_task)
    native.write(ROOT / "fold_probe_summary.json", out)
    native.log("FOLD_PROBE_SUMMARY:", json.dumps(out, ensure_ascii=False))


# ==================== PROBE 2: GDN-ZEROED KV-ONLY CROSS-EPISODE VIDEO MEMORY ====================

async def inject_video_decoupled(ora, bank_entry: dict, root: Path, *, token_budget: int = 1024, zero_gdn: bool = True) -> dict:
    """Prefill demo video into 8 Full-Attention KV layers (evict=False), then optionally zero 24 GDN layers."""
    import torch
    from ora.data.types import BaseObservation, Message, TextContent
    from ..icl.video_content import frame_video

    p, hf = ora.backend.policy, ora.stream.session
    with np.load(root / bank_entry["video_path"], allow_pickle=False) as pack:
        frames = torch.from_numpy(pack["frames"])
    video, audit = frame_video(frames, p.adapter.cfg, token_budget=token_budget)
    observation = BaseObservation(kind="vlm", messages=[Message(role="user", content=[
        TextContent(type="text", text="Historical demonstration video from a previous episode (different scene objects; reference strategy only):"),
        video,
        TextContent(type="text", text="End of previous episode demonstration."),
    ])])
    prepared = p.adapter.prepare_text_prefix(observation, enable_thinking=False)
    ids = prepared["input_ids"]
    vid_toks = int((ids == p.video_token_id).sum())
    # Wrap prepared dict into the PreparedPrompt-compatible object expected by HFSession.generate
    from types import SimpleNamespace
    prep_obj = SimpleNamespace(
        input_ids=ids,
        position_ids=prepared["position_ids"],
        pixel_values=prepared.get("pixel_values"),
        image_grid_thw=prepared.get("image_grid_thw"),
        video={k: v for k, v in prepared.items() if k in ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts")},
    )
    t0 = perf_counter()
    await hf.generate(
        prep_obj,
        (0.0, 1, 0.0, 1),
        force=p.protocol.stop_token_id,
        prefill=True,
        evict=False,
    )
    zeroed = zero_gdn_states(hf.cache) if zero_gdn else 0
    kv_lens = [int(x.get_seq_length()) for x in hf._kv]
    audit.update(
        video_tokens=vid_toks,
        prefill_total_tokens=int(ids.numel()),
        zeroed_gdn_layers=zeroed,
        kv_lengths_after=kv_lens,
        elapsed_ms=round(1000 * (perf_counter() - t0), 1),
    )
    return audit


def capture_kv_frames():
    """Capture 20 initial frames (hang_mug + load_plates, 2100..2109) once via STATION python."""
    from ..policy import policy_input

    infra.ROOT = ROOT
    infra.Station = native.Station
    out_dir = ROOT / "kv_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(t, s) for t in VIDEO_TASKS for s in range(2100, 2110)]
    missing = [(t, s) for t, s in jobs if not (out_dir / f"{t}-{s}.json").exists()]
    if not missing:
        return
    world = infra.make_station()
    try:
        for task_id, seed in missing:
            info = world.station.reset(seed, task_id)
            cap = world.station.capture(jpeg=world.jpeg)
            frame = policy_input(cap)
            prompt = world.suite.resolve_prompt(task_id, info["prompt"], world.suite.cfg.get("prompt_overrides", {}).get(task_id))
            native.write(out_dir / f"{task_id}-{seed}.json", dict(
                task_id=task_id, seed=seed, prompt=prompt,
                state=frame["state"],
                images_b64=[b64encode(x).decode("ascii") for x in frame["images"]],
            ))
    finally:
        world.station.close()
    native.log(f"Captured {len(missing)} kv_frames")


def run_kv_video_shard(gpu_idx: int, total_gpus: int):
    """Run A0/A1/A3/A2 on Step 4's 20 scenes (hang_mug + load_plates, 2100..2109)."""
    from ..icl.cot_injector import FrozenOra
    from ..icl.experience_retriever import make_key as v1_make_key
    from ..icl.video_content import inject as video_inject_standard
    from ..icl.video_pilot import select as video_select

    bank_index = native.read(VID_ROOT / "bank" / "index.json")
    jobs = [(t, s) for t in VIDEO_TASKS for s in range(2100, 2110)]
    shard = [j for i, j in enumerate(jobs) if i % total_gpus == gpu_idx]
    native.log(f"kv-video-shard {gpu_idx}/{total_gpus}: {len(shard)} scenes")
    if not shard:
        return

    captured = []
    for task_id, seed in shard:
        d = native.read(ROOT / "kv_frames" / f"{task_id}-{seed}.json")
        frame = dict(state=d["state"], images=[b64decode(x) for x in d["images_b64"]])
        captured.append((task_id, seed, d["prompt"], frame))

    async def _run():
        ora = FrozenOra(native.MODEL)
        tok = ora.backend.policy.tokenizer
        try:
            for task_id, seed, prompt, frame in captured:
                v1_key = v1_make_key(ora, prompt, frame["images"])
                ora.backend.policy.encoder._observation_layouts.clear()
                ora.backend.policy.encoder._positions.clear()
                entry, ret = video_select(bank_index, task_id, "D2", v1_key)

                for arm in ("A0", "A1", "A3", "A2"):
                    out_p = ROOT / "kv_video_probe" / task_id / f"{arm}-{seed}.json"
                    if out_p.exists():
                        continue
                    t0 = perf_counter()
                    opened = await ora.open_motor(prompt, "", "think")
                    hf = ora.stream.session
                    vid_audit, err, actions = None, None, None
                    try:
                        if arm == "A1":
                            vid_audit = await video_inject_standard(ora, frame, entry, VID_ROOT)
                            ans = await ora.step(**frame)
                            actions = ans.get("actions")
                        elif arm == "A3":
                            vid_audit = await inject_video_decoupled(ora, entry, VID_ROOT, token_budget=1024, zero_gdn=False)
                            ans = await ora.step(**frame)
                            actions = ans.get("actions")
                        elif arm == "A2":
                            vid_audit = await inject_video_decoupled(ora, entry, VID_ROOT, token_budget=1024, zero_gdn=True)
                            ans = await ora.step(**frame)
                            actions = ans.get("actions")
                        else:
                            ans = await ora.step(**frame)
                            actions = ans.get("actions")
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
                    finally:
                        ended = await ora.close_episode()

                    # Extract opening thought (for A1, video_inject_standard runs a chat turn first, then step)
                    thoughts = []
                    for turn in hf.trace:
                        if turn["prefill"] or turn["kind"] == "action":
                            continue
                        ids = [i for i in turn["ids"][1:] if i not in (hf.protocol.stop_token_id, hf.protocol.done_token_id)]
                        if ids:
                            thoughts.append(tok.decode(ids, skip_special_tokens=False).strip())
                    first_act = next((x["ids"] for x in hf.trace if x["kind"] == "action"), [])
                    native.write(out_p, dict(
                        task_id=task_id, seed=seed, arm=arm,
                        demo_seed=entry["seed"], demo_frames=entry["video_frames"],
                        error=err, reset=opened["fresh"] and ended["released"],
                        first_action=first_act,
                        opening_think=thoughts[-1] if thoughts else "",
                        all_thoughts=thoughts,
                        vid_audit=vid_audit,
                        wall_s=round(perf_counter() - t0, 2),
                    ))
                    ora.native.torch.cuda.empty_cache()
                native.log(f"kv-video-shard {gpu_idx}: finished {task_id} s={seed}")
        finally:
            ora.shutdown()

    asyncio.run(_run())


def launch_5gpu(submode: str):
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    run_card = native.R / "followup-01" / "run_card.py"
    procs = []
    for idx, gpu in enumerate(native.GPUS):
        log_path = ROOT / "logs" / f"{submode}-gpu{gpu}.log"
        py = native.STATION if submode == "kv-video-shard" else native.NATIVE
        # Note: kv-video-shard needs BOTH station (for DaAbcStation) and native? Wait: station lacks torch/transformers;
        # run kv-video-shard via NATIVE by capturing frames first or passing SIM/layout? Let's check!
        cmd = [
            sys.executable, str(run_card), str(gpu),
            str(native.NATIVE), "-Bu", "-m", MODULE, submode,
            str(idx), str(len(native.GPUS)),
        ]
        env = dict(
            os.environ,
            PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            ABC_PREFETCH="0",
            ABC_MJB_CACHE="0",
            ABC_SIM_CACHE_DIR=str(ROOT / "cache"),
        )
        f = log_path.open("w")
        procs.append((gpu, subprocess.Popen(cmd, cwd=str(native.R), env=env, stdout=f, stderr=subprocess.STDOUT), f))
    exits = {}
    for gpu, proc, f in procs:
        exits[gpu] = proc.wait()
        f.close()
    for _ in range(120):
        st = infra.gpu_status()
        if all(st.get(g) == 79872 for g in native.GPUS):
            break
        sleep(1)
    native.log(f"GPU status after {submode}:", infra.gpu_status())
    if any(code != 0 for code in exits.values()):
        raise RuntimeError(f"{submode} failed: {exits}")


def run_final_vis_shard(gpu_idx: int, total_gpus: int):
    """Extract frozen Ora 2x2 spatial-grid visual embeddings for all 180 Support final frames."""
    from ..icl.cot_injector import FrozenOra

    jobs = []
    for task_id in TIERS:
        for seed in range(1000, 1020):
            src = V1_ROOT / "support" / task_id / f"B0-{seed}.json"
            fdir = V1_ROOT / "frames" / "support" / task_id / f"B0-{seed}"
            out_p = ROOT / "final_vis" / task_id / f"B0-{seed}.json"
            if src.exists() and (fdir / "final-0.jpg").exists() and not out_p.exists():
                jobs.append((task_id, seed, src, fdir, out_p))
    shard = [j for i, j in enumerate(jobs) if i % total_gpus == gpu_idx]
    native.log(f"final-vis-shard {gpu_idx}/{total_gpus}: {len(shard)} of {len(jobs)}")
    if not shard:
        return
    ora = FrozenOra(native.MODEL)
    try:
        for task_id, seed, src, fdir, out_p in shard:
            row = native.read(src)
            final_imgs = [(fdir / f"final-{i}.jpg").read_bytes() for i in range(3)]
            key = make_key(ora, row["prompt"], final_imgs)
            ora.backend.policy.encoder._observation_layouts.clear()
            ora.backend.policy.encoder._positions.clear()
            native.write(out_p, dict(
                task_id=task_id, seed=seed,
                final_success=bool(row["final_success"]),
                ever_success=bool(row["ever_success"]),
                key=key,
            ))
            ora.native.torch.cuda.empty_cache()
    finally:
        ora.shutdown()


def summarize_final_vis():
    """LOO linear prototype & kNN outcome verification accuracy on Support final frames (zero leakage)."""
    from .bank import unpack_vec
    from .retriever import _centered_cosines

    rows = [native.read(p) for p in sorted((ROOT / "final_vis").glob("*/*.json"))]
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_id"]].append(r)

    report = {}
    all_y, all_scores_proto, all_scores_knn = [], [], []
    focus = ("hang_mug_on_mug_rack", "load_plates_into_dish_rack", "sweep_away_paper_scraps_from_table", "put_plastic_bottles_in_bin")
    foc_y, foc_proto, foc_knn = [], [], []
    for t in TIERS:
        ds = sorted(by_task[t], key=lambda x: x["seed"])
        y = np.array([int(not d["final_success"]) for d in ds])  # 1 = FAIL (needs recovery), 0 = WIN
        if y.sum() == 0 or y.sum() == len(y):
            report[t] = dict(n=len(ds), n_fail=int(y.sum()), note="single-class in support")
            continue
        X = np.stack([unpack_vec(d["key"]["k_vis_grid"]) for d in ds], axis=0)
        # Strict LOO centered prototype difference (cos(x, fail_proto) - cos(x, win_proto)) & 3-NN vote
        p_scores, k_scores = [], []
        for i in range(len(ds)):
            mask = [j for j in range(len(ds)) if j != i]
            Xtr, ytr = X[mask], y[mask]
            mu = Xtr.mean(axis=0)
            Xc = Xtr - mu
            xc = X[i] - mu
            xc_n = xc / max(float(np.linalg.norm(xc)), 1e-8)
            if (ytr == 1).sum() > 0 and (ytr == 0).sum() > 0:
                pf = Xc[ytr == 1].mean(axis=0); pf /= max(float(np.linalg.norm(pf)), 1e-8)
                pw = Xc[ytr == 0].mean(axis=0); pw /= max(float(np.linalg.norm(pw)), 1e-8)
                p_scores.append(float(xc_n @ (pf - pw)))
            else:
                p_scores.append(0.0)
            cos = _centered_cosines(X[i], Xtr)
            top3 = np.argsort(-cos)[:3]
            k_scores.append(float(ytr[top3].mean()))
        p_arr = np.array(p_scores)
        k_arr = np.array(k_scores)
        # AUROC via rank sum
        def auroc(yt, sc):
            pos = sc[yt == 1]; neg = sc[yt == 0]
            return round(float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))), 4)
        # At threshold 0.0 for prototype diff
        tpr_p = float(np.mean(p_arr[y == 1] > 0.0))
        fpr_p = float(np.mean(p_arr[y == 0] > 0.0))
        report[t] = dict(
            n=len(ds), n_fail=int(y.sum()), n_win=int((y == 0).sum()),
            proto_auroc=auroc(y, p_arr), knn3_auroc=auroc(y, k_arr),
            proto_tpr_at_0=round(100 * tpr_p, 1), proto_fpr_at_0=round(100 * fpr_p, 1),
            proto_ba_at_0=round(50 * (tpr_p + 1 - fpr_p), 1),
        )
        all_y.extend(y.tolist()); all_scores_proto.extend(p_scores); all_scores_knn.extend(k_scores)
        if t in focus:
            foc_y.extend(y.tolist()); foc_proto.extend(p_scores); foc_knn.extend(k_scores)

    for label, yt, ps, ks in [("ALL_MIXED", all_y, all_scores_proto, all_scores_knn), ("FOCUS_4", foc_y, foc_proto, foc_knn)]:
        yt = np.array(yt); ps = np.array(ps); ks = np.array(ks)
        pos, neg = ps[yt == 1], ps[yt == 0]
        auc = round(float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :]))), 4)
        tpr = float(np.mean(pos > 0.0)); fpr = float(np.mean(neg > 0.0))
        # Also check strict low-FPR operating point (score > 0.15)
        tpr_hi = float(np.mean(pos > 0.15)); fpr_hi = float(np.mean(neg > 0.15))
        report[label] = dict(
            n=len(yt), n_fail=int(yt.sum()), n_win=int((yt == 0).sum()),
            proto_auroc=auc,
            at_0=dict(tpr=round(100 * tpr, 1), fpr=round(100 * fpr, 1), ba=round(50 * (tpr + 1 - fpr), 1)),
            at_015=dict(tpr=round(100 * tpr_hi, 1), fpr=round(100 * fpr_hi, 1), ba=round(50 * (tpr_hi + 1 - fpr_hi), 1)),
        )
    native.write(ROOT / "final_vis_summary.json", report)
    native.log("FINAL_VIS_SUMMARY:", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    native.ROOT = ROOT
    infra.ROOT = ROOT
    infra.MODULE = MODULE
    mode, *args = sys.argv[1:]
    if mode == "fold-probe":
        launch_5gpu("fold-shard")
        summarize_fold_probe()
    elif mode == "fold-shard":
        run_fold_shard(int(args[0]), int(args[1]))
    elif mode == "capture-kv-frames":
        capture_kv_frames()
    elif mode == "kv-video-probe":
        env = dict(
            os.environ,
            PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
            PYTHONDONTWRITEBYTECODE="1", ABC_PREFETCH="0", ABC_MJB_CACHE="0",
            ABC_SIM_CACHE_DIR=str(ROOT / "cache"),
        )
        subprocess.run([str(native.STATION), "-Bu", "-m", MODULE, "capture-kv-frames"], check=True, env=env)
        launch_5gpu("kv-video-shard")
    elif mode == "kv-video-shard":
        run_kv_video_shard(int(args[0]), int(args[1]))
    elif mode == "final-vis-probe":
        launch_5gpu("final-vis-shard")
        summarize_final_vis()
    elif mode == "final-vis-shard":
        run_final_vis_shard(int(args[0]), int(args[1]))
    else:
        raise ValueError(mode)
