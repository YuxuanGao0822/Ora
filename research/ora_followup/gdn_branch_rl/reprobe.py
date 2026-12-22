r"""Stage 2. Refit 07's L28-last probes under two trained adapters.

From ora-runtime with venv-native/bin/python -IBu and an absolute script path:

  python3 followup-01/run_card.py 1 ... reprobe.py SHA extract --gate /.../metrics.json \
       --A /.../adapter.pt SHA256 --B /.../adapter.pt SHA256
  CUDA_VISIBLE_DEVICES="" ... reprobe.py SHA stats

Both accept --out DIR below followup-08-gdn-branch-rl. The GPU pass replays
the *recorded* full policy history from zero separately for each adapter.
Only Layer 28 at the last input token is retained, before the recorded action.
The reference is 07's A1, not a new-policy rollout. No cache from a training
snapshot, modified GDN state, simulator, optimizer or sampled action is used.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"probe3d"), str(HERE.parent/"rl_native")]
from experiment import RT, P, DEADLINE, check, gpu_lock, guard, put, read, sha


SEVEN = RT / "followup-07-memory-ablation"
SIX = RT / "followup-06-3d-probe"
THREE = RT / "followup-03-deep-audit"
F7 = SEVEN / "features/tray"
S7 = SEVEN / "stats/tray"
PIN = "a6ca8173f7c99d1277d6012e7b6fb0c1e1690554f826eb9a5d75d68af2df7e00"
REV = "88b958391af7f29bcbbd166727d104d45391b713"
TASK = "ball_tray_balancing"
ARMS = ("Base", "A", "B")


def below(p, root=P):
    p = Path(p)
    assert p.is_absolute() and p.is_relative_to(root) and p.resolve() == p
    return p


def checked(p, digest):
    assert p.resolve(strict=True) == p and sha(p) == digest, p
    return p


def reference():
    old = read(checked(S7/"manifest.json", PIN))
    assert old["task"] == "tray" and old["n"] == 100
    checked(HERE.parent/"probe3d/probes.py", old["probes_sha256"])
    checked(HERE.parent/"memory_ablation/stats.py", old["stats_sha256"])
    index = read(checked(F7/"index.json", old["index_sha256"]))
    checked(F7/"A1_l28_last.npy", old["features"]["A1_l28_last.npy"])
    checked(SIX/"data/tray.jsonl", old["source_sha256"])
    assert index["task"] == "tray" and index["revision"] == REV
    samples = index["samples"]
    assert len({r["row"] for r in samples}) == len(samples) == 100
    assert Counter(r["seed"] for r in samples) == {i:10 for i in range(10)}
    for name in ("folds.csv", "seeds.csv", "samples.csv", "tuning.csv", "labels.csv"):
        checked(S7/name, old["files"][name])
    return old, index


def training(gate, specs):
    """Read gate and checkpoint identities only. No held-out selection here."""
    gate = below(gate)
    info = read(gate)
    assert info["stage"] == "gate" and info["gate_pass"] is True and info["revision"] == REV
    assert not info["optimizer_step"] and all(info["tests"].values())
    verified, continued = set(), False
    for f in (P/"done").glob("*.json"):
        row = read(f)
        if row["mode"] == "collect" and row["saved"]:
            rec = read(below(row["saved"])/"verified.json")
            assert rec["seed"] == row["seed"] and 20 <= rec["seed"] < 60
            verified.add(rec["seed"])
            continued |= bool(rec["resume_test"])
    assert len(verified) >= 8 and continued
    records = {}
    for arm in ("A", "B"):
        name, digest = specs[arm]
        path = checked(below(name), digest)
        meta = path.parent/"metrics.json"
        m = read(meta)
        assert m["stage"] == "train" and m["arm"] == arm and m["revision"] == REV
        assert m["iteration"] > 0 and not m["should_stop"]
        assert m["adapter"] == str(path) and m["adapter_sha256"] == digest
        assert m["options"]["arm"] == "gdn_only" and m["options"]["rank"] == 16
        assert m["options"]["alpha"] == 32
        records[arm] = dict(path=str(path), sha256=digest, metrics=str(meta), metrics_sha256=sha(meta),
                            iteration=m["iteration"], update_sha=m["sha"], optimizer_step=m["optimizer_step"])
    return dict(gate=str(gate), gate_sha256=sha(gate), verified_snapshots=len(verified), adapters=records)


def setup_cache(out):
    for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME", "TORCH_EXTENSIONS_DIR",
                "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "TORCHINDUCTOR_CACHE_DIR", "NUMBA_CACHE_DIR",
                "MPLCONFIGDIR", "TORCH_COMPILE_DEBUG_DIR"):
        path = below(out/"cache"/key.lower())
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TORCHINDUCTOR_COMPILE_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="2", ORA_RUNTIME=str(RT), ORA_REPO=str(HERE.parents[2]))


def plans(samples):
    """Only the 10 archived Base episodes that supply the 07 tray anchors."""
    import history
    manifest = read(SIX/"data/tray.json")
    assert manifest["sha256"] == sha(SIX/"data/tray.jsonl")
    wanted = {s["row"]: s for s in samples}
    labels = {i:r for i,r in enumerate(history.rows(SIX/"data/tray.jsonl")) if i in wanted}
    assert labels.keys() == wanted.keys()
    result, sources = [], []
    for seed in range(10):
        guard()
        take = {s["chunk"]:s for s in samples if s["seed"] == seed}
        assert len(take) == 10
        meta = manifest["source"][seed]
        ep = below(meta["source"], THREE/"attempts")
        path = THREE/"control"/f"base-{TASK}-{seed}.json"
        ctl = read(checked(path, meta["sha256_control"]))
        assert ctl["eligible"] and not ctl["changed"] and not ctl["privileged"]
        assert meta["seed"] == seed and ctl["path"] == str(ep)
        files = {}
        for name in ("captures_public.jsonl", "episode_trace.jsonl", "summary.json",
                     "policy_text.jsonl", "opening_input.json"):
            files[name] = sha(below(ep/name, ep))
            if name in ctl["files"]:
                assert files[name] == ctl["files"][name]
            else:
                assert name == "opening_input.json"
        summary, opening = read(ep/"summary.json"), read(ep/"opening_input.json")
        assert (summary["seed"], summary["task"], summary["arm"]) == (seed, TASK, "base")
        assert summary["base_revision"] == REV and not summary.get("prompt_updates")
        assert opening["verified"] and not opening["privileged"] and not opening["prefill"]
        actions = {x["chunk_idx"]-1:x for x in history.rows(ep/"episode_trace.jsonl")
                   if x["turn_type"] == "action" and x["chunk_idx"]-1 <= max(take)}
        text = defaultdict(list)
        for t in history.rows(ep/"policy_text.jsonl"):
            if t["chunk"] <= max(take) and t["kind"] != "done":
                assert t["generated"] and not t["chat"] and not t["privileged"] and t["session_index"] == 0
                text[t["chunk"]].append(t)
        prefix = []
        seq = 0
        for row in history.rows(ep/"captures_public.jsonl"):
            k = row["chunk"]
            if k > max(take):
                break
            assert k == len(prefix)
            images = []
            for side, digest in zip(history.SIDES, row["rgb_sha256"], strict=True):
                fn = history.frame_id(k)+"-"+side+".jpg"
                image = ep/"frames"/fn
                if not image.is_file():
                    image = SEVEN/"render/tray"/str(seed)/fn
                images.append(str(checked(image, digest)))
            for t in text[k]:
                assert t["observation_seq"] == seq
                seq += 1
            assert actions[k]["observation_seq"] == seq
            seq += 1
            if k in take:
                target = labels[take[k]["row"]]
                assert target["episode"] == str(ep) and (target["seed"], target["chunk"]) == (seed, k)
                assert target["rgb_sha256"] == row["rgb_sha256"] and target["state"] == row["state20"]
            prefix.append(dict(chunk=k, images=images, text=text[k], action=actions[k]["action_tokens"],
                               state=row["state20"], rgb_sha256=row["rgb_sha256"]))
        assert len(prefix) == max(take)+1
        result.append((seed, opening, prefix, take))
        sources.append(dict(seed=seed, path=str(ep), files=files, control_sha256=sha(path),
                            frames=len(prefix), text_tokens=sum(len(t["token_ids"]) for r in prefix for t in r["text"])))
    assert sum(s["frames"] for s in sources) == 1732 and sum(s["text_tokens"] for s in sources) == 3331
    return result, sources


def replay_episode(worker, arm, plan):
    import torch
    import history
    import ora_features as of
    from hf_session import HFSession
    seed, opening, prefix, take = plan
    model, p, cfg = worker.model, worker.p, worker.cfg
    s = HFSession(model, cfg, p.protocol, None, (p.terminal_id, p.terminal_b_id),
                  f"reprobe-{arm}-{seed}", opening["effective_seed"])
    asyncio.run(s.open())
    features = {}
    try:
        for row in prefix:
            guard()
            k = row["chunk"]
            for t in row["text"]:
                assert (s.turn, s.resident_tokens, s.next_position) == (
                    t["rng_turn"], t["resident_before"], t["position_before"])
                obs, rgb = of.observation(row, s.turn)
                turn = p.prepare_gpu(obs, opening["effective_prompt"] if s.turn == 0 else None)
                if s.turn == 0:
                    assert opening["decoded_rgb_sha256"] == rgb
                    assert opening["input_ids"] == turn.input_ids.reshape(-1).tolist()
                    assert opening["patches_sha256"] == of.sha256(
                        turn.pixel_values.contiguous().view(torch.uint8).cpu().numpy().tobytes())
                of.prefill(model, p, turn, s.cache, s.next_position, last_only=True)
                ids = t["token_ids"]
                assert ids[0] == p.protocol.think_token_id
                if t["kind"] == "text":
                    assert ids[-1] == p.protocol.stop_token_id
                    ids = ids+[cfg.newline_token_id]
                else:
                    assert t["kind"] == "truncated"
                    ids = ids[:-1]
                history.consume(s, turn, ids, evict=False)
                assert (s.resident_tokens, s.next_position) == (t["resident_after_attempt"], t["position_after_attempt"])
            assert s.turn > 0
            obs, rgb = of.observation(row, s.turn)
            turn = p.prepare_gpu(obs, None)
            rec, layout = of.prefill(model, p, turn, s.cache, s.next_position, last_only=True)
            assert layout == [(14, 19)]*3
            if k in take:
                ref = take[k]
                assert (ref["seq"], ref["resident"], ref["offset"], ref["n"], ref["decoded_sha256"]) == (
                    s.turn, s.resident_tokens, s.next_position, turn.input_ids.numel(), rgb)
                features[ref["row"]] = rec["l28_last"].half().cpu().numpy()
            if k == len(prefix)-1:
                break
            action = row["action"]
            assert all(x in slot for x,slot in zip(action, p.protocol.action_schedule, strict=True))
            history.consume(s, turn, action+[p.protocol.stop_token_id, cfg.newline_token_id], evict=True)
            if k % 50 == 0:
                print("REPROBE", arm, seed, k, len(prefix), len(features), flush=True)
    finally:
        asyncio.run(s.close())
    assert len(features) == 10
    return features


def extract(args, old, index):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    gpu_lock()
    provenance = training(args.gate, {"A":args.A, "B":args.B})
    work = args.out / "features/tray"
    work.mkdir(parents=True)
    setup_cache(args.out)
    import numpy as np
    import torch
    import ora_features as of
    from policy import Policy
    # Point observation() at the existing supplemental JPEGs. It opens
    # read-only files under 03 or 07 and validates the JPEG digests again.
    of.P = SEVEN
    episodes, sources = plans(index["samples"])
    marker = dict(sha=args.sha, revision=REV, reference=PIN, script=sha(Path(__file__).resolve()),
                  anchors=len(index["samples"]), history_sources=sources, teacher_forced=True,
                  layer=28, readout="last", decay=False, resets=0, **provenance)
    put(args.out/"started.json", marker)
    ref = F7/"A1_l28_last.npy"
    shutil.copyfile(ref, work/"Base_l28_last.npy")
    shutil.copyfile(F7/"index.json", work/"index.json")
    shape = np.load(ref, allow_pickle=False).shape
    checked(work/"Base_l28_last.npy", old["features"][ref.name])
    worker = Policy()
    try:
        with torch.inference_mode():
            for arm, spec in provenance["adapters"].items():
                start = time.monotonic()
                worker.switch(spec["path"], spec["sha256"])
                rows = {}
                for plan in episodes:
                    rows.update(replay_episode(worker, arm, plan))
                    print("SEED_DONE", arm, plan[0], len(rows), time.monotonic()-start, flush=True)
                data = np.stack([rows[s["row"]] for s in index["samples"]])
                assert data.shape == shape and np.isfinite(data).all()
                with (work/f"{arm}_l28_last.npy").open("xb") as f:
                    np.save(f, data, allow_pickle=False)
                marker["adapters"][arm].update(elapsed=time.monotonic()-start)
        marker.update(files={f.name:sha(f) for f in work.iterdir()},
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
        put(args.out/"features.json", marker)
        print("FEATURES_OK", args.out, marker["peak_allocated_gib"], flush=True)
    finally:
        worker.close()


def fit(args, old):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    provenance = read(args.out/"features.json")
    assert provenance["reference"] == PIN and provenance["sha"] == args.sha
    assert provenance["files"]["index.json"] == old["index_sha256"]
    assert provenance["files"]["Base_l28_last.npy"] == old["features"]["A1_l28_last.npy"]
    for name, digest in provenance["files"].items():
        checked(below(args.out/"features/tray"/name), digest)
    setup_cache(args.out)
    sys.path.insert(0, str(HERE.parent/"memory_ablation"))
    import stats as paired
    import torch
    import numpy as np
    assert Path(paired.__file__).resolve() == HERE.parent/"memory_ablation/stats.py"
    q = paired.q
    assert Path(q.__file__).resolve() == HERE.parent/"probe3d/probes.py"
    assert (torch.__version__, np.__version__) == (old["torch"], old["numpy"])
    paired.P = q.ROOT = args.out
    q.args = SimpleNamespace(task="tray", layers=[28], readouts=["last"], arms=ARMS,
                             threads=old["threads"], deadline=float(os.environ["PROBE_DEADLINE"]))
    q.out = args.out/"stats"
    q.out.mkdir()
    torch.set_num_threads(q.args.threads)
    torch.set_num_interop_threads(1)
    rows, order, manifest = paired.inputs("tray")
    targets = q.labels(rows)
    splits, fold = paired.partition(len(rows))
    for name in ("folds.csv", "samples.csv", "labels.csv"):
        checked(q.out/name, old["files"][name])
    pred = paired.cross_fit(q.args, targets, order, splits, manifest)
    scores, summary = paired.summarize(q.args, targets, pred, fold)
    paired.CONTRASTS = {f"{l}-{r}": ("", {l:1, r:-1}) for l,r in (("A","Base"),("B","Base"),("B","A"))}
    paired.paired(q.args, scores, fold)
    prior = [r for r in paired.read_csv(S7/"seeds.csv")
             if r["arm"] == "A1" and r["readout"] == "last" and int(r["layer"]) == 28]
    assert len(prior) == 60 and len(summary) == 18
    errors = [abs(scores[r["label"], r["probe"], 28, "last", "Base"][int(r["seed"])]-float(r["score"]))
              for r in prior]
    selected = lambda records,arm:{(r["label"], r["probe"], int(r["outer"])):float(r["option"])
                                    for r in records if r["arm"] == arm and r["readout"] == "last"
                                    and int(r["layer"]) == 28}
    before = selected(paired.read_csv(S7/"tuning.csv"), "A1")
    after = selected(paired.read_csv(q.out/"tuning.csv"), "Base")
    assert len(before) == 30 and before == after and max(errors) < 1.e-8, max(errors)
    manifest.update(sha=args.sha, reference=PIN, extraction=sha(args.out/"features.json"),
                    task="tray", n=len(rows), threads=q.args.threads, torch=torch.__version__,
                    numpy=np.__version__, elapsed_s=time.monotonic()-q.START,
                    replay_metadata=provenance["adapters"], original_base_scores=len(errors),
                    base_max_abs_error=max(errors), base_choices_reproduced=len(before),
                    scripts={str(p.relative_to(HERE.parents[2])):sha(p) for p in
                             (Path(__file__).resolve(), Path(paired.__file__).resolve(), Path(q.__file__).resolve())},
                    files={p.name:sha(p) for p in sorted(q.out.iterdir())})
    put(q.out/"manifest.json", manifest)
    print("REPROBE_OK", q.out, "Base_max_abs_error", max(errors), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("sha")
    parser.add_argument("mode", choices=("extract", "stats"))
    parser.add_argument("--out", type=Path, default=P/"reprobe")
    parser.add_argument("--gate", type=Path)
    parser.add_argument("--A", nargs=2, metavar=("ADAPTER", "SHA256"))
    parser.add_argument("--B", nargs=2, metavar=("ADAPTER", "SHA256"))
    args = parser.parse_args()
    check(args.sha)
    assert Path(sys.prefix).resolve() == RT/"followup-05-rl-native/venv-native"
    assert below(args.out).parent == P
    deadline = min(DEADLINE, float(os.environ.get("PROBE_DEADLINE", DEADLINE)))
    os.environ["PROBE_DEADLINE"] = str(deadline)
    assert time.time() < deadline
    old, index = reference()
    if args.mode == "extract":
        if not (args.gate and args.A and args.B):
            parser.error("Provide the eligible gate metrics and two completed training adapters with SHA256")
        extract(args, old, index)
    else:
        fit(args, old)
