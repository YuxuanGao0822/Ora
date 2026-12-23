"""Audit formal resets, paired initial observations, FSQ reranking, and memory updates.

FSQ comparisons use the same guided decisions. JS is in bits on empirical marginal
token frequencies, pooled across the five slots. Candidate extra_ms includes proposal
zero and is already inside model_ms. A logp-only winner is a within-set comparison.
"""

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

from .overnight_summary import ARMS, STREAMS
from ..memory.steering import BETA, GAMMA


def _read(path):
    return json.loads(path.read_bytes())


def _initial(path, actions, first):
    with np.load(path / "oracle/initial.npz") as z:
        fields = {k: z[k] for k in ("qpos", "qvel")}
    with np.load(path / "first.npz") as z:
        fields.update({k: z[k] for k in ("state", "jpeg0", "jpeg1", "jpeg2")})
    if first:
        fields["first_tokens"] = [r["token_ids"] for r in actions[:1]]
        fields["first_targets"] = [r["actions"] for r in actions[:1]]
        fields["episode_tokens"] = [r["token_ids"] for r in actions]
        fields["episode_targets"] = [r["actions"] for r in actions]
    return fields


def _fresh(start):
    return (start["fresh"] and start["kv_lengths"] == [0] * 8 and start["gdn_layers"] == 24
            and not any(start[k] for k in ("turn", "resident_tokens", "next_position", "conv_initialized",
                                           "recurrent_initialized", "previous_state", "previous_action"))
            and start["repeat_slot"] == 4 and start["next_temperature"] is start["last_base_temperature"] is None)


def _samples(r, session, memory, actions):
    """Keep per-decision observations so pooled means and percentiles use their true denominators."""
    data = defaultdict(list)
    data["elapsed_s"].append(r["elapsed_s"])
    data["start_ms"].append(session["start"]["start_ms"])
    for k in ("retrieval_ms", "update_ms", "stored", "segments", "retrieved", "projected_turns"):
        data[k].append(memory[k])
    data["hit_gate"].extend(memory["hit_gates"])
    data["revisions"].extend(memory["revisions"])
    data["revised"].append(bool(memory["revisions"]))
    if "terminal" in session:
        data["terminal_ms"].append(session["terminal"]["model_ms"])
    for action in actions:
        data["model_ms"].append(action["model_ms"])
        data["projection_ms"].append(action["projection_ms"])
        c = action["candidates"]
        if not c:
            continue
        for k in ("extra_ms", "sample_ms", "decode_ms", "rank_ms", "distinct"):
            data[k].append(c[k])
        choice, best = c["selected"], int(np.argmax(c["logp"]))
        tokens = c["token_ids"]
        data["selected"].append(tokens[choice])
        data["native0"].append(tokens[0])
        data["logp_max"].append(tokens[best])
        data["logp_cost"].append(c["logp"][best] - c["logp"][choice])
        data["valid"].append(len(tokens) == 8 and len(tokens[choice]) == 5
                             and tokens[choice] == action["token_ids"] and choice == int(np.argmax(c["scores"])))
        meta = c["metadata"]
        data["pos_gate"].append(meta["beta"] / BETA)
        data["neg_gate"].append(meta["gamma"] / GAMMA)
    return data


def _entropy(tokens):
    counts = np.unique(tokens, return_counts=True)[1]
    p = counts / counts.sum()
    return -(p @ np.log2(p))


def _summary(data):
    n, k = len(data["model_ms"]), len(data["selected"])
    gates, revisions = data["hit_gate"], data["revisions"]
    row = dict(
        episodes=len(data["elapsed_s"]), actions=n, guided=k, guided_rate=k / n if n else None,
        invalid_choices=data["valid"].count(False), candidate_ms_per_action=sum(data["extra_ms"]) / n if n else None,
        projected_turns=sum(data["projected_turns"]), hit_gates=len(gates),
        hit_gate_below_point1=sum(x < .10 for x in gates), revised_episodes=sum(data["revised"]),
        contradictions=len(revisions), split_flags=sum(e["split"] for e in revisions),
        positive_to_negative=sum(e["expected"] and not e["observed"] for e in revisions),
        negative_to_positive=sum(not e["expected"] and e["observed"] for e in revisions),
    )
    for key in ("elapsed_s", "start_ms", "retrieval_ms", "update_ms", "terminal_ms", "projection_ms",
                "model_ms", "extra_ms", "sample_ms", "decode_ms", "rank_ms", "stored", "segments",
                "retrieved", "distinct", "hit_gate", "pos_gate", "neg_gate", "logp_cost"):
        x = data[key]
        row[key + "_mean"] = np.mean(x) if x else None
        if key in ("model_ms", "extra_ms", "projection_ms", "retrieval_ms", "update_ms"):
            row[key + "_p50"], row[key + "_p95"] = np.percentile(x, [50, 95]) if x else (None, None)
    for baseline in ("native0", "logp_max"):
        x, y = np.asarray(data[baseline]), np.asarray(data["selected"])
        changed = (x != y).any(axis=1).sum() if k else 0
        row[baseline + "_changed_blocks"] = changed
        row[baseline + "_changed_per_guided"] = changed / k if k else None
        row[baseline + "_changed_per_action"] = changed / n if n else None
        row[baseline + "_changed_slot_rate"] = np.mean(x != y) if k else None
        row[baseline + "_js_bits"] = max(0., _entropy([x, y]) - (_entropy(x) + _entropy(y)) / 2) if k else None
    return row


def summarize(root: Path) -> dict:
    files = defaultdict(dict)
    for path in sorted(root.glob("B*/s*/*/commit.json")):
        arm, stream, folder, _ = path.relative_to(root).parts
        if arm in ARMS and stream in STREAMS:
            files[stream, int(folder)][arm] = path

    groups = defaultdict(lambda: defaultdict(list))
    audits, episodes, revisions = [], [], []
    for (stream, i), paths in sorted(files.items()):
        reference = min(paths)  # B0 when available
        for arm, path in sorted(paths.items()):
            commit = _read(path)
            r = commit["summary"]
            directory = path.parent / commit["attempt"]
            memory, session = _read(directory / "memory.json"), _read(directory / "session.json")
            with (directory / "commands.jsonl").open() as f:
                actions = [json.loads(line) for line in f]
            data = _samples(r, session, memory, actions)
            fields = _initial(directory, actions, i == 0)
            if arm == reference:
                original = fields
            checks = {k + "_equal": bool(np.array_equal(original[k], v)) if arm != reference else None
                      for k, v in fields.items()}
            identity = dict(arm=arm, stream=stream, index=i, seed=r["seed"], stage=r["stage"], within=r["within"])
            audits.append(dict(
                **identity, reference=reference, missing_arms=len(ARMS) - len(paths),
                fresh=_fresh(session["start"]), released=session["close"]["released"],
                first_episode_no_hits=memory["retrieved"] == 0 if i == 0 else None,
                first_episode_has_actions=bool(actions) if i == 0 else None,
                chunks_match=len(actions) == r["chunks"], guided_match=len(data["selected"]) == memory["guided"],
                choices_match=all(data["valid"]), **checks,
            ))
            episodes.append(dict(**identity, **_summary(data)))
            revisions.extend(dict(**identity, **event) for event in memory["revisions"])
            for group in ((arm, r["stage"]), (arm, "overall"), ("all", "overall")):
                for k, values in data.items():
                    groups[group][k].extend(values)

    totals = [dict(arm=arm, stage=stage, **_summary(data)) for (arm, stage), data in sorted(groups.items())]
    tables = dict(steering_audit=audits, steering_episodes=episodes, steering_groups=totals,
                  steering_revisions=revisions)
    out = root / "evaluation"
    out.mkdir(exist_ok=True)
    for name, rows in tables.items():
        with (out / f"{name}.csv").open("w", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
                writer.writeheader()
                writer.writerows(rows)
    failures = sum(any(v is False for v in row.values()) for row in audits)
    print(f"{len(episodes)}/1080 committed, {failures} audit mismatches, {len(revisions)} revision events")
    return tables


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
