"""Check an immutable episode before making it eligible for comparisons."""
import gzip
import json
import math
import os

from design import (ROOT, META, HERE, PRIV, CONTROL, ABC, ROT, BAG, V1, ARMS,
                    REVISION, suite, key, sha, read, mark, path, prior, audit, RULE, CHOICE)


def trace(p):
    return audit.read_trace(p,read(p/"summary.json"))


def validate_reuse(p,t,k,route):
    b = path(("base",t,k))
    x,y = trace(p),trace(b)
    a,r = read(p/"summary.json"),read(b/"summary.json")
    assert all(a.get(z) == r.get(z) for z in (*audit.CONFIG,"prompt","base_revision"))
    assert all(x[z][0] == y[z][0] for z in ("rgbs","states"))
    assert x["geometry"]["initial"] == y["geometry"]["initial"]
    opening, = [e for e in map(json.loads,(p/"interventions.jsonl").read_bytes().splitlines())
                if e["event"] == "intervention" and e["trigger"] == "opening"]
    if route == "user":
        assert opening["text"] == y["geometry"]["initial"]["prompt"]
    else:
        assert opening["channel"] == "assistant_prefill" and read(p/"opening_input.json")["verified"]
    return dict(summary_sha256=sha(p/"summary.json"), trace_sha256=x["trace_sha256"])


def exact_zero(p,b):
    def signature(directory):
        with (directory/"plans.jsonl").open() as rows:
            return [audit.signed([z[k] for k in ("before","sent","anchor","seed","knots","stationary")])
                    for z in map(json.loads,rows)]
    def stops(directory):
        f = directory/"interventions.jsonl"
        if not f.exists():
            return []
        return [(e["chunk"],e["token_ids"],e["rejected"]) for e in map(json.loads,f.read_bytes().splitlines())
                if e["event"] == "stop_attempt"]
    return dict(execution=signature(p)==signature(b),text=read(p/"text_turns.json")==read(b/"text_turns.json"),
                stop_tokens=stops(p)==stops(b))


def arm_stats(p):
    rec = trace(p)
    geo = rec["geometry"]
    mention = audit.coordinate_use(rec,[])["targets"]
    count = sum(1 for r in mention if r["field"] == "target_2d" and r["turn_ids"])
    objs = geo["terminal"]["objects"]
    return dict(mean_xy_mm=geo["terminal"]["errors"]["mean_distance_mm"],
                landed=sum(max(abs(a-b) for a,b in zip(o["xyz"][:2],o["target_xyz"][:2])) <= .025+1e-12
                           for o in objs), mentions=count, trace_sha256=rec["trace_sha256"])


def select():
    import statistics
    samples = {}
    for j in CHOICE:
        x = path(j)
        y = prior(("spatial",j[1],j[2]))
        a, b = trace(x), trace(y)
        assert all(a[k][0] == b[k][0] for k in ("states","rgbs"))
        assert a["geometry"]["initial"] == b["geometry"]["initial"]
        samples[str(j[2])] = {"user":arm_stats(y), "prefill":arm_stats(x)}
    def rank(label):
        v = [q[label] for q in samples.values()]
        return [sum(x["landed"] for x in v),-statistics.median(x["mean_xy_mm"] for x in v),
                sum(x["mentions"] for x in v)]
    scores = {x:rank(x) for x in ("user","prefill")}
    return dict(route=max(scores,key=scores.get), scores=scores, samples=samples, rule=RULE,
                commit=os.environ["PROBE_SHA"], privileged=True)


def inspect(j,p):
    a,t,k = j
    r = read(p/"summary.json")
    assert (r["arm"],r["task"],r["seed"]) == j and r["suite"] == suite(t)
    assert r["hello_verified"] and r["trace_matches_worker"] and r["stride"] == 16
    assert r["base_revision"] == REVISION and r["commit"] == r["revisions"]["ora"]
    assert r["privileged"] == (a in PRIV)
    assert r["status"] == "complete" or (r["termination_reason"] == "token_limit" and not r["success"])
    assert r["chunk_budget"] == (768 if t in ABC else 1152)
    assert r.get("policy_seed") == (None if t in ABC else 10000+k)
    assert r["backend"] == "Transformers BF16 SDPA" and r["sim_clock"] == "lockstep"
    assert r["preset"] == "abc-sim" and r["image_quality"] == 85 and r["camera_shapes"] == [[450,600,3]]*3
    assert r["decode_options"] == dict(text_temperature=0,text_top_k=10,action_temperature=.05,action_top_k=25)
    rec = audit.read_trace(p,r)
    h = read(p/"opening_input.json")
    assert h["verified"] and h["jpeg_sha256"] == rec["rgbs"][0] and h["privileged"] == r["privileged"]
    if t in V1:
        assert "initial" in rec["geometry"] and "terminal" in rec["geometry"]
    m = p/"interventions.jsonl"
    logs = [json.loads(x) for x in m.read_bytes().splitlines()] if m.exists() else []
    fresh = [e for e in logs if e.get("channel") == "fresh_session"]
    attempts = [e for e in logs if e["event"] == "stop_attempt"]
    assert all(e["token_id"] == e["token_ids"][-1] == 252173 for e in attempts)
    assert len(fresh) <= 2 and (not fresh or a in ("reset","reset_diag"))
    for e in fresh:
        assert all(e["before"]["conv_elements"]) and all(e["before"]["recurrent_elements"])
        assert all(e["before"]["kv_lengths"]) and not any(e["after"]["gdn_initialized"])
        assert e["old_session_released"] and not any(e["after"]["kv_lengths"])
        assert e["after"]["gdn_tensor_elements"] == 0 and e["after"]["turns"] == 0
        assert read(p/e["input_log"])["verified"]
        assert e["jpeg_sha256"] == rec["rgbs"][e["chunk"]]
    if a == "reset":
        assert not any(e.get("metrics") is not None for e in logs)
    count, clipped, changed = 0, [], []
    with (p/"plans.jsonl").open() as f:
        for count,line in enumerate(f,1):
            z = json.loads(line)
            assert z["chunk"] == count and z["changed"] == (z["before"] != z["sent"])
            if a in ("micro","combined","pregrasp"):
                assert set(z["diagnostics"]["encoder_frames"]) == {"left","right"}
            if z["changed"]:
                changed.append(count)
                if z["diagnostics"]["joint_limit_clipped"]:
                    clipped.append(count)
    assert count == r["chunks"] and (not changed or a in CONTROL - {"zero"})
    # Full CRC read, chunk-boundary identities and one row per planner call.
    nend, nplan = 0, 0
    with gzip.open(p/"physics_trace.jsonl.gz") as f:
        assert json.loads(next(f))["phase"] == "initial"
        for line in f:
            if b'"phase":"chunk_end"' in line:
                nend += 1
                assert json.loads(line)["meta"]["chunk"] == nend
            if b'"phase":"plan"' in line:
                nplan += 1
        assert json.loads(line)["phase"] == "terminal"
    assert nend == nplan == count
    match, differences, history, zero = None, {}, None, None
    if a == "base":
        history = audit.history(suite(t),t,k,r)
    else:
        b = path(("base",t,k))
        base = read(b/"summary.json")
        control = audit.read_trace(b,base)
        assert all(base.get(x) == r.get(x) for x in (*audit.CONFIG,"prompt","base_revision"))
        assert all(rec[x][0] == control[x][0] for x in ("states","rgbs"))
        if t in V1:
            assert rec["geometry"]["initial"] == control["geometry"]["initial"]
        if a in ("combined","pregrasp"):
            control = trace(path(("macro",t,k)))
        if a in CONTROL or a in ("reset","reset_diag"):
            for name in ("states","rgbs","actions","scores"):
                u,v = control[name],rec[name]
                differences[name] = next((i for i in sorted(u.keys()|v.keys()) if u.get(i) != v.get(i)),None)
            # The FOH boundary of k-1 may depend on the first knot of k.
            end = changed[0] if changed else fresh[0]["chunk"]+1 if fresh else None
            match = (all(i is None or i > end-d for i,d in zip(differences.values(),(1,1,int(bool(fresh)),2)))
                     if end is not None else not any(i is not None for i in differences.values()))
            if a == "zero":
                zero = exact_zero(p,b)
                match = match and all(zero.values()) and all(base[x] == r[x] for x in audit.OUTCOME)
    budget_ok = bool(count >= 461 and rec["captures"].get(461,{}).get("success") is False)
    stopped = any(not e["rejected"] for e in attempts)
    eligible = bool(stopped or budget_ok)
    files = {str(f.relative_to(p)):sha(f) for f in sorted(p.rglob("*")) if f.is_file()}
    return dict(job=j, path=str(p), gpu=os.environ["CUDA_VISIBLE_DEVICES"], commit=r["commit"],
                privileged=a in PRIV, trace_sha256=rec["trace_sha256"], summary_sha256=files["summary.json"],
                chunks=count, success=r["success"], history=history, elapsed=r["elapsed_seconds"],
                eligible=eligible, stop=stopped, budget_unmet=budget_ok, fresh=len(fresh),
                match=match, first_difference=differences, zero=zero, changed=changed, clipped=clipped,
                files=files, active_sha256=sha(p.parents[3]/"active.json"))


def bag_reference(k):
    p = prior(("base",BAG,k))
    c = trace(p)
    d = read(p/"summary.json")
    log = p/"interventions.jsonl"
    stop = log.exists() and any(json.loads(z)["event"] == "stop_attempt" for z in log.read_bytes().splitlines())
    unmet = c["captures"].get(461,{}).get("success") is False
    return dict(eligible=bool(stop or unmet),success=d["success"],stop=stop,budget_unmet=unmet)
