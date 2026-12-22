"""Stage 0 CPU audit of the saved rollout supports, without new policy calls."""
import csv
import math
import os
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import P, RT, check, guard, put, read, sha
from gate import checked, lines


def support(ep, think):
    folder = P/"episodes"/ep["id"]
    checked(folder/"shas.json", ep["manifest_sha256"])
    hashes = read(folder/"shas.json")
    turns = lines(folder/"turns.jsonl")
    assert len(turns) == ep["turns"]
    vals, hits, widths, schedules = [], [], set(), []
    actions = []
    for t in turns:
        guard()
        f = folder/f"turn-{t['turn']:04d}.pt"
        checked(f, hashes[f.name])
        packet = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
        assert packet["turn"] == t["turn"] and packet["force"] is None
        s = packet["steps"][0]
        assert s["mask"] and s["kind"] == "route" and s["channel"] == "done"
        assert s["temperature"] == .5 and s["top_k"] == 0
        support = s["support"]
        assert support == sorted(set(support)) and think in support and 252173 in support
        widths.add(len(support))
        lp = dict(zip(support, s["logps"], strict=True))
        assert all(math.isfinite(x) for x in lp.values()) and lp[s["token"]] == s["lp"]
        assert abs(math.fsum(math.exp(x) for x in lp.values())-1) < 1e-5
        probs = [math.exp(lp[key]) for key in (think,252173)]
        vals.append(probs)
        hits.append(s["token"])
        if t["scan"]:
            schedules.append(probs[0])
        if t["kind"] == "action":
            actions.append(t["returned_ids"])
    assert len(widths)==1 and len(actions)==ep["chunks"] and len(schedules)==len(ep["trials"])
    common = actions[:40]
    return dict(id=ep["id"], seed=ep["seed"], policy_seed=ep["policy_seed"], alpha=ep["alpha"],
                turns=len(turns), route_width=widths.pop(), think_hits=hits.count(think),
                done_hits=hits.count(252173), text_tokens=ep["channels"]["think"],
                pthink_sum=math.fsum(p[0] for p in vals), pthink_max=max(p[0] for p in vals),
                pdone_sum=math.fsum(p[1] for p in vals), pdone_max=max(p[1] for p in vals),
                scheduled_sum=math.fsum(schedules), scheduled_max=max(schedules),
                repeat40=sum(a==b for a,b in zip(common,common[1:]))/(len(common)-1)
                    if len(common)>1 else None,
                table_return_with_ball=read(folder/"summary.json")["table_return_with_ball"],
                first_fsq=" ".join(map(str,common[0])) if common else None)


def summarize(rows):
    out = {k:sum(r[k] for r in rows) for k in
           ("turns","think_hits","done_hits","text_tokens","table_return_with_ball")}
    out.update({k:math.fsum(r[k] for r in rows) for k in ("pthink_sum","pdone_sum","scheduled_sum")})
    out.update({k:max(r[k] for r in rows) for k in ("pthink_max","pdone_max","scheduled_max")})
    reps = [r["repeat40"] for r in rows if r["repeat40"] is not None]
    return dict(**out, repeat40_mean=st.mean(reps) if reps else None, repeat40_n=len(reps),
                first_changed_vs_no_decay=sum(r["first_changed_vs_no_decay"] for r in rows))


if __name__ == "__main__":
    check(sys.argv[1])
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="" and sys.argv[2].isalnum()
    import torch
    tok = RT/"models/bf16-88b95839/tokenizer.json"
    think, = [t["id"] for t in read(tok)["added_tokens"] if t["content"]=="<think>"]
    assert think==248068
    gate = read(P/"gate"/sys.argv[2]/"gate.json")
    assert gate["launch_check"] and len(gate["episodes"])==40
    rows = [support(ep, think) for ep in gate["episodes"]]
    base = {r["policy_seed"]:r["first_fsq"] for r in rows if r["alpha"]==1}
    assert len(base)==8
    for r in rows:
        r["first_changed_vs_no_decay"] = r["first_fsq"]!=base[r["policy_seed"]]
    out = P/"deliver/evidence/gdn-branch-rl"
    with (out/"support.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_alpha = {str(a):summarize([r for r in rows if r["alpha"]==a]) for a in (1.,.7,.5,.3,0.)}
    info = dict(sha=sys.argv[1], source=gate["sha"], tokenizer_sha256=sha(tok), think=think,
                width=sorted({r["route_width"] for r in rows}), all=summarize(rows), by_alpha=by_alpha,
                interpretation="Probability sums on logged histories, not independent trials. "
                "All actual turns including >40 for four long-cap branches. Repeat is the mean "
                "within-branch adjacent identical 5-ID fraction over at most 40 actions.")
    put(out/"support.json",info)
    print("ROUTE_SUPPORT",info["all"])
