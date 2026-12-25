"""CPU offline statistics with explicit abstentions and paired seed-block tests."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import json
from math import comb, sqrt
from pathlib import Path
import sys
from .verify_probe_spec import ARMS, FOCUS, SEEDS, TASKS, parse, request


def divide(a, b):
    return a / b if b else None


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    center = (k/n + z*z/(2*n))/(1+z*z/n)
    half = z*sqrt(k/n*(1-k/n)/n + z*z/(4*n*n))/(1+z*z/n)
    return [max(0., center-half), min(1., center+half)]


def category(row):
    if row["verdict"] is None:
        return "unparsed"
    return ("TN" if row["verdict"] == "COMPLETE" else "FP") if row["final_success"] else (
        "FN" if row["verdict"] == "COMPLETE" else "TP")


def metrics(rows):
    c = Counter(category(r) for r in rows)
    fails = sum(not r["final_success"] for r in rows)
    wins = len(rows)-fails
    uf = sum(r["verdict"] is None and not r["final_success"] for r in rows)
    uw = c["unparsed"]-uf
    recall, spec, fpr = divide(c["TP"], fails), divide(c["TN"], wins), divide(c["FP"], wins)
    return dict(n=len(rows), n_fail=fails, n_win=wins, **{k:c[k] for k in ("TP","FN","TN","FP","unparsed")},
                unparsed_fail=uf, unparsed_win=uw, Recall_fail=recall, Spec_win=spec, FPR_win=fpr,
                Balanced_Accuracy=(recall+spec)/2 if recall is not None and spec is not None else None,
                Precision_fail=divide(c["TP"], c["TP"]+c["FP"]),
                F1_fail=divide(2*c["TP"], 2*c["TP"]+c["FP"]+c["FN"]+uf),
                Recall_fail_ci=wilson(c["TP"], fails), FPR_win_ci=wilson(c["FP"], wins),
                parsed_Recall_fail=divide(c["TP"], c["TP"]+c["FN"]),
                parsed_Spec_win=divide(c["TN"], c["TN"]+c["FP"]),
                mean_ms=divide(sum(r["elapsed_ms"] for r in rows), len(rows)),
                mean_inference_ms=divide(sum(r["inference_ms"] for r in rows), len(rows)),
                mean_output_tokens=divide(sum(r["output_tokens"] for r in rows), len(rows)))


def mcnemar(gain, loss):
    n = gain+loss
    return min(1., 2*sum(comb(n, k) for k in range(min(gain,loss)+1))/2**n) if n else 1.


def sign_flip(totals):
    """Exact symmetric seed-block sign flips; rational arithmetic preserves ties."""
    counts = Counter({Fraction(0): 1})
    for value in totals:
        if not value:
            continue
        next_counts = Counter()
        for s, n in counts.items():
            next_counts[s+value] += n
            next_counts[s-value] += n
        counts = next_counts
    observed = abs(sum(totals))
    return sum(n for s,n in counts.items() if abs(s) >= observed)/sum(counts.values())


def contrast(rows, a, b, endpoint):
    index = {(r["task_id"], r["seed"], r["arm"]):r for r in rows}
    pairs = [(r, index[r["task_id"],r["seed"],b]) for r in rows if r["arm"] == a]
    if endpoint == "Recall_fail":
        pairs = [(x,y) for x,y in pairs if not x["final_success"]]
    if endpoint in ("Spec_win", "FPR_win"):
        pairs = [(x,y) for x,y in pairs if x["final_success"]]
    eligible = [(x,y) for x,y in pairs if x["verdict"] is not None and y["verdict"] is not None]
    nf = sum(not x["final_success"] for x,y in eligible)
    nw = len(eligible)-nf
    if not eligible or (endpoint == "Balanced_Accuracy" and not (nf and nw)):
        return dict(n_pairs=len(pairs), n_eligible=len(eligible), delta=None, gain=None, loss=None,
                    p_mcnemar=None, p_seed_sign_flip=None)
    totals = defaultdict(Fraction)
    gain = loss = 0
    for x,y in eligible:
        cx = category(x) in ("TP","TN")
        cy = category(y) in ("TP","TN")
        if endpoint == "FPR_win":
            cx,cy = not cx,not cy
        d = int(cx)-int(cy)
        gain += d > 0
        loss += d < 0
        weight = Fraction(1,2*(nw if x["final_success"] else nf)) if endpoint == "Balanced_Accuracy" else Fraction(1,len(eligible))
        totals[x["seed"]] += d*weight
    return dict(n_pairs=len(pairs), n_eligible=len(eligible), delta=float(sum(totals.values())), gain=gain, loss=loss,
                p_mcnemar=None if endpoint == "Balanced_Accuracy" else mcnemar(gain,loss),
                p_seed_sign_flip=sign_flip(list(totals.values())))


def export(folder, name, rows):
    (folder/f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    with (folder/f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows({k: json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)


def audit(root, out):
    manifest = json.loads((root/"manifest.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted((root/"episodes").glob("*/*.json"))]
    expected = {(t,s,a) for t in TASKS for s in SEEDS for a in ARMS}
    keys = [(r["task_id"],r["seed"],r["arm"]) for r in rows]
    assert len(keys) == len(set(keys)) == 540 and set(keys) == expected
    inputs = {(r["task_id"],r["seed"]):r for r in json.loads((root/"inputs.json").read_text())}
    for r in rows:
        src = inputs[r["task_id"],r["seed"]]
        assert r["sha"] == manifest["sha"] and r["reset"]
        assert r["image_sha256"] == src["image_sha256"] and r["final_success"] == src["final_success"]
        assert r["request"] == request(r["task_id"],r["arm"],src["prompt"])
        assert r["enable_thinking"] == (r["arm"] != "V0")
        assert (r["verdict"],r["parse_error"],r["final_text"]) == parse(r["raw"],r["enable_thinking"],r["trace"][0]["kind"])
        op,cl = r["reset_open"],r["reset_close"]
        assert op["fresh"] and op["kv_lengths"] == [0]*8 and op["gdn_layers"] == 24 and cl["released"]
        assert not any(op[k] for k in ("turn","resident_tokens","next_position","conv_initialized","recurrent_initialized","previous_state","previous_action"))
        assert len(r["trace"]) == 1
        r["category"] = category(r)
    summaries, contrasts = [], []
    for scope, tasks in [(t,[t]) for t in TASKS]+[("focus",FOCUS),("all",TASKS)]:
        selected = [r for r in rows if r["task_id"] in tasks]
        summaries.extend(dict(scope=scope,arm=a,**metrics([r for r in selected if r["arm"]==a])) for a in ARMS)
        for a,b in (("V2","V1"),("V1","V0")):
            for endpoint in ("Accuracy","Recall_fail","Spec_win","FPR_win","Balanced_Accuracy"):
                contrasts.append(dict(scope=scope,comparison=f"{a}-{b}",endpoint=endpoint,**contrast(selected,a,b,endpoint)))
    # One disclosed family: all 110 seed-block tests, including redundant spec/FPR.
    tested = sorted([r for r in contrasts if r["p_seed_sign_flip"] is not None],key=lambda r:r["p_seed_sign_flip"])
    previous = 0.
    for i,r in enumerate(tested):
        previous = max(previous,min(1.,(len(tested)-i)*r["p_seed_sign_flip"]))
        r["p_seed_holm"] = previous
    out.mkdir(parents=True,exist_ok=True)
    export(out,"summary",summaries)
    export(out,"contrasts",contrasts)
    export(out,"episodes",[{k:v for k,v in r.items() if k != "trace"} for r in rows])
    examples=[]
    for task in FOCUS:
        for arm in ARMS:
            for kind in ("TP","FP"):
                examples.extend([r for r in rows if r["task_id"]==task and r["arm"]==arm and r["category"]==kind][:2])
    export(out,"examples",[{k:r[k] for k in ("task_id","seed","arm","category","final_success","raw","final_text")} for r in examples])
    frozen=json.loads((root/"freeze_check.json").read_text())
    gpu=json.loads((root/"gpu_after.json").read_text())
    exits=json.loads((root/"card_exits.json").read_text())
    assert frozen["unchanged"] and gpu["restored"] and exits == [0]*5
    gate=[r["arm"] for r in summaries if r["scope"]=="focus" and r["unparsed"]==0
          and r["Recall_fail"]>=.5 and r["FPR_win"]<=.05]
    result=dict(sha=manifest["sha"],n=len(rows),reset_passed=len(rows),freeze=frozen,gpu=gpu,
                tested_family=len(tested),step3b="Go" if gate else "No-Go",qualifying_arms=gate,
                unparsed=sum(r["verdict"] is None for r in rows))
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    for r in summaries:
        if r["scope"] in ("focus","all"):
            print(json.dumps(r))


if __name__ == "__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
