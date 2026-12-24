"""Read archived artifacts only. No model, simulation, journal writer or policy is instantiated."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from ..memory.bank import mechanism_gap
from ..memory.steering import rotation

ARMS = ("B0", "B2", "B3", "B4", "B5", "B6")
STAGES = ("Acquisition", "C2", "C3", "Distractor", "C1", "C4")


def read(path):
    return json.loads(path.read_bytes())


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def physical(report):
    """Count attempted pickups once per episode-object, ignoring overlapping handoffs."""
    groups = defaultdict(list)
    for e in report["events"]:
        groups[e["name"], e["arm"], e["grasp_tick"]].append(e)
    holds = [next(e for e in g if e["kind"] == "grasp") for g in groups.values()]
    results = []
    for b in report["bottles"]:
        name = b["name"]
        ends, lost, lost_lift = [], 0, 0
        for g in sorted((h for h in holds if h["name"] == name), key=lambda h: h["grasp_tick"]):
            start, end = g["grasp_tick"], g["last_tick"]
            if ends and start <= ends[-1]+1:
                ends[-1] = max(ends[-1], end)
            else:
                ends.append(end)
            kinds = {e["kind"] for e in groups[name, g["arm"], start]}
            handoff = any(h["name"] == name and h["arm"] != g["arm"]
                          and h["grasp_tick"] <= end+1 <= h["last_tick"] for h in holds)
            if not handoff and not kinds.intersection({"release", "censored"}):
                lost += 1
                lost_lift += int("stable_lift" in kinds)
        results.append(dict(held=bool(ends), regrasp=len(ends)>1, extra_pickups=max(0, len(ends)-1),
                            load_loss=lost>0, losses=lost, lost_after_lift=lost_lift>0,
                            unresolved_loss=lost>0 and not b["final_placement"],
                            unresolved_drop=b["drop"] and not b["final_placement"],
                            **{k: b[k] for k in ("stable_lift", "drop", "slip", "censored", "final_placement")}))
    return dict(objects=len(results), grasps=len(holds), **{k: sum(x[k] for x in results) for k in results[0]})


def prediction(old, records, identity, logged):
    """Retrospective analogue of bank.revise. The reference pose was measured AFTER contact."""
    compared, conflicts = [], set()
    for n, g in enumerate(records, 1):
        gap, j = min(((mechanism_gap(p, dict(g, lift_mm=p["lift_mm"])), i)
                      for i, p in enumerate(old) if p["arm"] == g["arm"] and p["weight"] > .2),
                     default=(np.inf, None))
        row = dict(**identity, segment=n, label=int(g["positive"]), matched=int(gap < 1.35))
        if gap < 1.35:
            p = old[j]
            confidence = (p["support"]+1)/(p["support"]+p["contradictions"]+2)
            err = int(p["positive"] != g["positive"])
            row.update(prototype=j, distance=gap, predicted_label=int(p["positive"]), reliability=confidence,
                       support=p["support"], error=err, high=int(confidence >= .75 and p["support"] >= 2))
            if err:
                conflicts.add(j)
        compared.append(row)
    assert conflicts == {e["prototype"] for e in logged}
    return compared


def inspect_tape(path, s, commands, entries):
    oracle = path / "oracle"
    prov = read(oracle / "action_provenance.json")
    with np.load(oracle / "execution.npz") as f:
        ticks, measured = f["chunk"], f["measured"]
    assert len(measured) == len(ticks) == s["ticks"]
    assert prov["episode_id"] == f"{s['arm']}/{s['stream']}/{s['index']}"
    for row, ref in zip(commands, prov["chunks"], strict=True):
        lo, hi = ref["execution_slice"]
        assert row["token_ids"] == ref["token_ids"] and (ticks[lo:hi] == row["chunk"]).all()
        assert row["observation_tick"] == ref["observation_tick"] <= lo
    for i, (seg, x) in enumerate(zip(prov["segments"], entries, strict=True), 1):
        lo, hi = seg["execution_slice"]
        assert lo < seg["reference_tick"] <= hi and seg["experience_line"] == i and x["arm"] == seg["arm"]
        assert seg["chunks"] == np.unique(ticks[lo:hi]).tolist()
    return len(prov["brief_contacts"])


def motor_pair(ref, actual, identity):
    ids0, actions0, steps0 = ref
    ids, actions, steps = actual
    n = min(len(ids), len(ids0))
    diff = ids[:n] != ids0[:n]
    hit = np.flatnonzero(diff.any(1))
    baseline, method = actions0[:n], actions[:n]
    delta = np.abs(method-baseline)
    row = dict(**identity, aligned=n, extra_chunks=len(ids)-len(ids0), changed_chunks=len(hit),
               changed_tokens=diff.sum(), command_mae20=delta.mean(),
               xyz_mean_mm=np.linalg.norm(delta[..., :3], axis=-1).mean()*1000,
               jaw_mae=delta[..., 9].mean())
    if len(hit):
        i = int(hit[0])
        j = int(np.flatnonzero(diff[i])[0])
        p, q = steps0[i], steps[i]
        c = q["candidates"]
        # Two hands, five frames, translations relative to the policy's current anchor.
        xyz = np.linalg.norm(delta[i, ..., :3], axis=-1)*1000
        trace = (rotation(baseline[i, ..., 3:9]) * rotation(method[i, ..., 3:9])).sum((2, 3))
        row.update(first_chunk=i+1, first_slot=j+1, base_id=ids0[i,j], actual_id=ids[i,j],
                   base_turn=p["turn_id"], actual_turn=q["turn_id"], same_obs_tick=p["observation_tick"]==q["observation_tick"],
                   first_xyz_mm=xyz.mean(), first_xyz_max_mm=xyz.max(),
                   first_degrees=np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))).mean(),
                   first_jaw_mae=delta[i,...,9].mean(), first_mae20=delta[i].mean(),
                   guided=bool(c), candidate0_is_base=c and c["token_ids"][0]==p["token_ids"],
                   differs_max_id=c and c["token_ids"][int(np.argmax(c["logp"]))]!=q["token_ids"])
    return row


def token_table(by_arm):
    results, counts = [], []
    for j in range(5):
        hist = {arm: Counter(np.concatenate(by_arm[arm])[:,j]) for arm in ARMS}
        vocab = sorted(set().union(*hist.values()))
        for arm in ARMS:
            for tok, n in sorted(hist[arm].items()):
                counts.append(dict(arm=arm, slot=j+1, token=tok, count=n))
            p, q = [np.array([hist[k][t] for t in vocab])/sum(hist[k].values()) for k in (arm,"B0")]
            def entropy(x):
                a = x[x>0]
                return -a@np.log2(a)
            results.append(dict(arm=arm, slot=j+1, unique=len(hist[arm]), entropy_bits=entropy(p),
                                js_bits=entropy((p+q)/2)-(entropy(p)+entropy(q))/2, tv=abs(p-q).sum()/2))
    return results, counts


def files(root, phase):
    for file in sorted((root / phase).glob("B*/*/*/commit.json")):
        c = read(file)
        yield c, file.parent / c["attempt"]


def collect(root, out):
    ledger, pairs, scores = [], [], []
    all_ids, base, previous = defaultdict(list), {}, {}
    for phase in ("sweep", "refine", "recovery", "formal"):
        for c, d in files(root, phase):
            s = c["summary"]
            arm, stream, i = s["arm"], s["stream"], s["index"]
            ident = dict(arm=arm, stream=stream, index=i, seed=s["seed"], stage=s.get("stage"), within=s.get("within"))
            mf = root/phase/"manifests"/(stream+".jsonl")
            manifest = json.loads(mf.read_text().splitlines()[i])
            assert all(s[k] == v for k,v in manifest.items())
            row = dict(phase=phase, **ident, **{k:s[k] for k in ("task","condition","appearance","sample","policy_seed",
                       "budget","chunks","ticks","elapsed_s","git_sha","lane","termination")},
                       success=int(s["success"]), placed=s["in_bin"], manifest=str(mf.relative_to(root)), line=i+1,
                       snapshot=str((d.parent/"commit.json").relative_to(root)), attempt=str(d.relative_to(root)),
                       log=f"logs/{phase}/worker-{s['lane']}.log", **physical(read(d/"oracle/physical.json")))
            ledger.append(row)
            if phase != "formal":
                continue
            entries = [json.loads(line) for line in (d/"experience.jsonl").read_bytes().splitlines()]
            memory = read(d/"memory.json")
            state = c["external"]
            before = previous.get((arm,stream),{})
            steps = [json.loads(line) for line in (d/"commands.jsonl").read_bytes().splitlines()]
            brief = inspect_tape(d, s, steps, entries)
            ids = np.array([x["token_ids"] for x in steps])
            acts = np.array([x["actions"] for x in steps]).reshape(len(ids),5,2,10)
            all_ids[arm].append(ids)
            raw_size = 0
            if arm == "B2":
                for idx, r in enumerate(state["archive"]):
                    raw = d.parents[1]/r["raw"]
                    origin = d.parents[1]/f"{idx:06d}"
                    assert raw.parent == origin / read(origin/"commit.json")["attempt"]
                    raw_size += raw.stat().st_size
            if arm == "B6":
                scores.extend(prediction(before.get("bank", []), entries, ident, memory["revisions"]))
            previous[arm,stream] = state
            pref = read(d/"session.json")
            row.update(brief_contacts=brief, positive=sum(x["positive"] for x in entries),
                       censored_segments=sum(x["censored"] for x in entries),
                       short_window=sum(x["lift_duration_s"] < .0999 for x in entries),
                       labeled_drop=sum(x["positive"] and x["drop"] for x in entries),
                       coverage_sum=sum(x["confidence"] for x in entries),
                       retrieval_hits=memory["retrieved"], stored=memory["stored"],
                       guided=memory["guided"], conflicts=len(memory["revisions"]),
                       splits=sum(e["split"] for e in memory["revisions"]),
                       active=sum(p["weight"]>.2 for p in state.get("bank",[])) if arm=="B6" else memory["stored"],
                       external_bytes=len(json.dumps(state,sort_keys=True,ensure_ascii=False).encode())+raw_size,
                       history_tokens=pref["start"].get("history_tokens",0), prompt_chars=len(pref["prompt"]),
                       prompt=pref["prompt"] if arm!="B3" else None)
            if arm == "B0":
                base[stream,i] = (ids,acts,steps)
            else:
                pairs.append(motor_pair(base[stream,i], (ids,acts,steps), ident))
        print("Read",phase,"cumulative episodes",len(ledger))
    save(out/"episode_index.csv",ledger)
    save(out/"first_motor.csv",pairs)
    save(out/"revision_proxy.csv",scores)
    stats, counts = token_table(all_ids)
    save(out/"token_distribution.csv",stats)
    save(out/"token_counts.csv",counts)
    return ledger

def statistics(rows, out):
    formal = [x for x in rows if x["phase"]=="formal"]
    by_seed = {(x["arm"],x["seed"]):x for x in formal}
    values, transitions = {}, []
    for arm, s in product(ARMS, range(1,7)):
        stream = f"s{s}"
        series = [r for r in formal if r["arm"]==arm and r["stream"]==stream]
        for stage in ("overall", "target", *STAGES, "C3_first", "C3_tail", "C3_recovery", "C1_minus_acq"):
            sel = [x for x in series if x["stage"]==stage.split("_")[0] or stage=="overall"
                   or stage=="target" and x["stage"]!="Distractor"]
            if stage=="C3_first":
                sel = sel[:1]
            if stage in ("C3_tail","C3_recovery"):
                sel = sel[1:]
            if stage in ("C3_recovery","C1_minus_acq"):
                v = values[arm,stream,"C3_tail"]-values[arm,stream,"C3_first"] if stage=="C3_recovery" else (
                    values[arm,stream,"C1"]-values[arm,stream,"Acquisition"])
            else:
                v = np.mean([[x["success"], *[x[k]/x["objects"] for k in METRICS[1:]]] for x in sel],axis=0)
            values[arm,stream,stage]=v
            base=[by_seed["B0",x["seed"]] for x in sel]
            transitions.append(dict(arm=arm,stream=stream,scope=stage,**dict(zip(METRICS,v)),
                                    b0_win_arm_loss=sum(y["success"]>x["success"] for x,y in zip(sel,base)) if "recovery" not in stage and "minus" not in stage else None,
                                    b0_loss_arm_win=sum(x["success"]>y["success"] for x,y in zip(sel,base)) if "recovery" not in stage and "minus" not in stage else None))
    save(out/"stream_metrics.csv",transitions)

    bootstrap=np.indices((6,)*6,dtype=np.int8).reshape(6,-1)
    signs=np.array(list(product((-1,1),repeat=6)))
    tests=[]
    for ref,arm in combinations(ARMS,2):
        for stage in dict.fromkeys(r["scope"] for r in transitions):
            d=np.array([values[arm,f"s{i}",stage]-values[ref,f"s{i}",stage] for i in range(1,7)])
            lo,hi=np.quantile(d[bootstrap].mean(0),[.025,.975],axis=0)
            prob=(np.abs(signs@d)>=np.abs(d.sum(0))-1e-10).mean(0)
            for j,metric in enumerate(METRICS):
                tests.append(dict(arm=arm,reference=ref,scope=stage,metric=metric,diff=d[:,j].mean(),
                                  low=lo[j],high=hi[j],p_signflip=prob[j],
                                  **{f"s{i+1}":x for i,x in enumerate(d[:,j])}))
    primary=sorted((r for r in tests if r["scope"]=="overall" and r["metric"]=="success"),
                   key=lambda r:r["p_signflip"])
    adj=0.
    for i,r in enumerate(primary):
        adj=max(adj,min(1.,r["p_signflip"]*(len(primary)-i)))
        r["p_holm15"]=adj
    save(out/"paired_tests.csv",tests)


METRICS = ("success","final_placement","stable_lift","regrasp","load_loss","lost_after_lift",
           "unresolved_loss","unresolved_drop","slip","drop")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    if args.out.resolve().is_relative_to(args.archive.resolve()):
        parser.error("Use a separate location outside the historical archive")
    args.out.mkdir(parents=True,exist_ok=False)
    statistics(collect(args.archive,args.out),args.out)
