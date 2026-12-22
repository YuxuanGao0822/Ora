"""Read-only scoring of completed trials, plus a private decoded text archive.

Only the prompt and explicit pre-action choices enter the plan parser. It does
not inspect physical outcomes, search for the optimal subset in a rationale,
use later descriptions to repair the opening, or feed anything to the policy.
"""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import shutil

ROOT = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-05-rl-native")
TASK = "reasoning_pnp_d_knapsack"
DONE = 252173
VERSION = "explicit-opening-set-v1"


def problem(prompt):
    pairs = re.findall(r"(?:item table:\s*|;\s*)([a-z -]+?) cube = weight (\d+), score (\d+)", prompt.lower())
    table = {label.strip(): (int(w), int(s)) for label, w, s in pairs}
    cap = re.search(r"\bknapsack capacity is (\d+)\b", prompt, re.I)
    if len(table) != 6 or len(pairs) != 6 or not cap:
        raise ValueError("Unable to identify all six knapsack items and the disclosed capacity")
    return table, int(cap[1])


# Require an assertion of choice or a collective placement commitment. A
# one-cube motor instruction by itself does not identify a one-item plan.
_CHOICE = re.compile(
    r"\b(?P<direct>(?:i|we)(?:'ll| will| should| need to| must| want to| am going to| plan to|"
    r" have decided to| have to| decided to)? (?:choose|select|take|use|include|go with)|"
    r"(?:i|we)(?:'ve| have) (?:chosen|selected)|"
    r"(?:(?:the|my|our) )?(?:(?:unique|final|best|optimal|chosen|selected|preferred|winning) )+"
    r"(?:combination|selection|subset|set|choice|items?|cubes?|pair|triple|plan|answer)"
    r"(?: of (?:cubes|items))?(?: is| are| will be)?|"
    r"(?:my|our) (?:choice|selection|plan) is|(?:therefore|thus|so|finally),? (?:select|choose))\b"
    r"|\b(?P<move>(?:i|we)(?:'ll| will| should| need to| must| plan to| have to) (?:move|put|place|pack))\b"
)
_DOUBT = re.compile(r"\b(?:if|suppose|whether|could|might|perhaps|maybe|instead of|do not|don't|"
                    r"what about|try|trying|consider|first|next|then|lastly|either|alternatively)\b")
_STOP = re.compile(r"\s*(?:[;:]|,\s*(?=(?:which|that|giving|worth|so|for|leaving|since|because|"
                   r"with|whose|total|weighing)\b)|\s+(?:(?:to|in|into|inside|onto|on|for|from|with|"
                   r"because|since|as|so|which|whose|that|giving|weighing|worth|leaving|where|"
                   r"and leave|and keep|and put|and place)\b|[=(]))")


def choices(text, labels):
    """Conservative, weight-blind extraction. Emit only complete named lists."""
    text = text.lower().replace("’", "'").replace("*", "").replace("\u00a0", " ")
    text = re.sub(r"\x60?\{[^{}]*?[\"'](?:bbox_2d|point_2d)[\"'][^{}]*?\}\x60?", " ", text)
    text = re.sub(r"\([^()]*\b(?:weight|score|value)\b[^()]*\)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    for clause in re.split(r"[.!?\n]|</?think>", text):
        if re.search(r"\b(?:or|versus|except|rather than)\b", clause):
            continue
        for match in _CHOICE.finditer(clause):
            if _DOUBT.search(clause[:match.start()]):
                continue
            tail = clause[match.end():].strip(" :=")
            tail = re.sub(r"^(?:to pick up |to pick |to take |to place |to put |to move |"
                          r"to select |to choose |to use |to |of )+", "", tail)
            only = bool(re.match(r"(?:the )?(?:only|just)\b", tail))
            tail = _STOP.split(tail, maxsplit=1)[0].strip(" ,[]{}()\"'\x60")
            tail = re.sub(r"^(?:(?:only|just|both|all|the|these|those|two|three|four|five|six) )+", "", tail)
            tail = re.sub(r"\s*,\s*and\s+", ",", tail)
            parts = re.split(r"\s*(?:,|\+|&|\band\b|\bplus\b)\s*", tail)
            names = [re.sub(r" (?:cubes?|blocks?|items?)$", "", re.sub(r"^the ", "", p.strip(" \"'\x60")))
                     for p in parts]
            if not names or len(set(names)) != len(names) or not all(n in labels for n in names):
                continue
            if match["move"] and len(names) < 2 and not only:
                continue
            yield tuple(sorted(names)), match.lastgroup


def opening_plan(task, prompt, turns, optimum):
    base = dict(plan_rule=VERSION, plan_parseable=None, plan_feasible=None, plan_optimal=None,
                plan_weight=None, plan_score=None, plan_colors=None, plan_turn=None, capacity=None,
                plan_status="not_applicable")
    if task != TASK:
        return base
    table, cap = problem(prompt)
    seen = {}
    for turn in turns:
        if not turn["before_first_action"] or turn["kind"] == "done":
            continue
        for names, rule in choices(turn["text"], set(table)):
            seen.setdefault(names, (turn["turn"], rule))
    # Check the reported optimum independently only after extracting the
    # candidates. Ties are scored by value, never by one canonical subset.
    best = max(sum(s for _, s in group) for n in range(7)
               for group in combinations(table.values(), n) if sum(w for w, _ in group) <= cap)
    if optimum is not None and optimum != best:
        raise ValueError("Simulator optimum disagrees with the disclosed question")
    base.update(plan_parseable=False, capacity=cap)
    if len(seen) != 1:
        return dict(base, plan_status="conflicting_choices" if seen else "no_explicit_choice")
    names, (turn, rule) = next(iter(seen.items()))
    w = sum(table[color][0] for color in names)
    score = sum(table[color][1] for color in names)
    return dict(base, plan_parseable=True, plan_feasible=w <= cap, plan_optimal=w <= cap and score == best,
                plan_weight=w, plan_score=score, plan_colors=list(names), plan_turn=turn, plan_status=rule)


def _think(path, rows):
    """Preserve decoded text for per-episode review without exporting it to summaries."""
    think = []
    actions = []
    for i, turn in enumerate(rows, 1):
        kind, ids = turn["kind"], turn["returned_ids"]
        assert turn["turn"] == i and ids and kind in ("action", "text", "truncated", "done")
        if kind == "action":
            assert len(ids) == 5
            actions.append(ids)
            continue
        if kind == "done":
            assert i == len(rows) and ids[-1] == DONE
            if len(ids) == 1:
                continue
        text = turn.get("text")
        if text is None:
            # Raw token ids remain authoritative, even if a terminal decision
            # was never displayed to the client.
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(ROOT.parent / "models/bf16-88b95839/tokenizer.json"))
            text = tokenizer.decode(ids, skip_special_tokens=False)
        assert isinstance(text, str)
        think.append(dict(turn=i, kind=kind, before_first_action=not actions, text=text))
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in think).encode("utf-8")
    target = path / "think.jsonl"
    assert target.resolve() == target
    if target.exists():
        assert target.read_bytes() == payload
    elif path.parent.name == "episodes":
        # Historical replay directories must remain untouched.
        with target.open("xb") as stream:
            stream.write(payload)
    return think, actions, hashlib.sha256(payload).hexdigest()


def episode_metrics(path, stage, task, seed):
    """Summarize one complete episode. Infra failures never become zero rewards."""
    path = Path(path).absolute()
    assert __debug__ and path.resolve(strict=True) == path and path.is_relative_to(ROOT)
    assert shutil.disk_usage(path).free >= 200 << 30
    raw = {}
    hashes = path / "shas.json"
    manifest = json.loads(hashes.read_bytes()) if hashes.exists() else {}
    for name in ("result.json", "turns.jsonl", "physical.jsonl"):
        file = path / name
        assert file.resolve(strict=True) == file
        raw[name] = file.read_bytes()
        if name in manifest:
            assert hashlib.sha256(raw[name]).hexdigest() == manifest[name]
    r = json.loads(raw["result.json"])
    assert r["task"] == task and r["seed"] == seed and r["status"] == "complete"
    assert type(r["success"]) is bool and r["success_trace_complete"]
    rows = [json.loads(line) for line in raw["turns.jsonl"].splitlines()]
    physics = [json.loads(line) for line in raw["physical.jsonl"].splitlines()]
    assert len(physics) == r["chunks"]
    for i, p in enumerate(physics, 1):
        assert p["chunk"] == i and p["metrics"] is not None and not p["metrics"].get("skipped")
        assert str(p["metrics"]["success"]) in ("True", "False", "1", "0")
    hits = [p["chunk"] for p in physics if str(p["metrics"]["success"]) in ("True", "1")]
    assert bool(hits) == r["ever_success"]
    think, actions, digest = _think(path, rows)
    assert len(actions) == r["chunks"]
    assert sum(t["kind"] in ("text", "truncated") for t in rows) == r["reasoning_turns"]
    done = rows[-1]["kind"] == "done" and rows[-1]["returned_ids"][-1] == DONE
    assert done == (r["termination_reason"] == "task_done")
    repeated = sum(x == y for x, y in zip(actions, actions[1:]))
    m = r["metrics"]
    source = next((key for key in ("training_reward", "progress", "shaping", "reward")
                   if isinstance(m.get(key), (int, float))), None)
    objective = {k: m.get(k) for k in ("selected_weight", "selected_score", "placed_score", "optimum")}
    plan = opening_plan(task, r["prompt"], think, objective["optimum"])
    result = dict(
        stage=stage, task=task, seed=seed, policy_seed=r["policy_seed"],
        terminal_success=r["success"], ever_success=bool(hits),
        first_success_chunk=hits[0] if hits else None, success_chunks=len(hits),
        shaping_final=m[source] if source else None, shaping_source=source,
        chunks=len(actions), reasoning_turns=r["reasoning_turns"], emitted_done_252173=done,
        termination_reason=r["termination_reason"], elapsed_seconds=r["elapsed_seconds"],
        repeated_chunk_count=repeated, repeated_chunk_rate=(repeated/(len(actions)-1) if len(actions)>1 else None),
        think_sha256=digest, opening_truncated=any(t["kind"] == "truncated" and t["before_first_action"]
                                                   for t in think),
        **objective, **plan)
    json.dumps(result, allow_nan=False)
    return result
