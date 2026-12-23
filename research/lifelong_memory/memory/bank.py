"""Cross-episode state. Input is the same public context for all arms and retrospective local records."""
from copy import deepcopy
from math import exp, sqrt

import numpy as np

from ..data.context import distance

MOTOR = {"B4", "B5", "B6"}
FIELDS = ("grasp_mm", "grasp_rot", "approach_mm", "lift_mm")


def note(rows, success):
    def summarize(x):
        return (f"{x['arm']} axial grasp {x['axis_offset_mm']:+.0f} mm, "
                f"early displacement {np.rint(x['lift_mm']).astype(int).tolist()} mm, "
                f"lift {int(x['stable_lift'])}, drift {x['drift_mm']:.0f} mm, "
                f"slip {int(x['slip'])}, drop {int(x['drop'])}, placed {int(x['positive'])}")
    segments = "; ".join(summarize(x) for x in rows[:6]) or "no sustained two-finger grasp"
    return f"Episode {'succeeded' if success else 'failed'}. {segments}."


def retrieve(arm, state, context):
    """Query only by opening RGB and robot state. Local motor geometry is projected later."""
    if arm == "B0":
        return []
    if arm in ("B2", "B3"):
        return sorted(state.get("archive", []), key=lambda r: distance(context, r["context"]))[:1 if arm == "B2" else 3]
    selected = []
    for hand in ("left", "right"):
        for sign in (True, False):
            pool = []
            for row in state.get("bank", []):
                if row["arm"] != hand or row["positive"] != sign:
                    continue
                gap = distance(context, row["context"])
                gate = 1.
                if arm == "B6":
                    # Chroma spread ignores hue. No layout, variant, stage or physics flag.
                    style = np.mean(np.abs(np.subtract(row["context"]["chroma"], context["chroma"])))
                    applicable = exp(-.5 * (gap / .11)**2 - .5 * (style / 30.)**2)
                    spread = sqrt(sum(row["variance"]["grasp_mm"]))
                    reliability = (row["support"] + 1) / (row["support"] + row["contradictions"] + 2)
                    gate = float(applicable * reliability * row["weight"] / (1 + spread / 40.))
                pool.append((gap / max(.01, gate), dict(arm=hand, positive=sign, gate=gate,
                                                        **{f: row[f] for f in FIELDS})))
            selected.extend(r for _, r in sorted(pool, key=lambda p: p[0])[:3])
    return selected


def mechanism_gap(a, b):
    delta = np.subtract(a["grasp_mm"], b["grasp_mm"])
    rot = np.linalg.norm(np.subtract(a["grasp_rot"], b["grasp_rot"]))
    lift = np.linalg.norm(np.subtract(a["lift_mm"], b["lift_mm"]))
    return float(np.linalg.norm(delta / [35., 35., 22.]) + .22 * rot + .15 * lift / 25.)


def prototype(x, context):
    return dict(arm=x["arm"], positive=x["positive"], context=context, support=1, contradictions=0,
                weight=1., confidence=x["confidence"], **{k: x[k] for k in FIELDS},
                variance={k: np.zeros_like(x[k]).tolist() for k in FIELDS})


def merge(p, x, context):
    n = p["support"]
    for field in FIELDS:
        mu, val = np.asarray(p[field]), np.asarray(x[field])
        new = mu + (val - mu) / (n + 1)
        p["variance"][field] = ((np.asarray(p["variance"][field])*n + (val-mu)*(val-new))/(n+1)).tolist()
        p[field] = new.tolist()
    p["context"] = {k: ((np.asarray(p["context"][k])*n + value)/(n+1)).tolist() for k, value in context.items()}
    p["confidence"] = (n*p["confidence"] + x["confidence"]) / (n+1)
    p["weight"] = min(1., p["weight"] + .2)
    p["support"] += 1


def revise(prior, rows, context):
    """Assess the pre-episode bank before updating it. At most one contradiction per prototype per episode."""
    bank = deepcopy(prior)
    conflicts, events = set(), []
    for x in rows:
        # Predict from the action pose alone; its actual lift is only known afterwards.
        candidates = [(mechanism_gap(p, dict(x, lift_mm=p["lift_mm"])), i) for i, p in enumerate(prior)
                      if p["arm"] == x["arm"] and p["weight"] > .2]
        if not candidates:
            continue
        gap, i = min(candidates)
        p = prior[i]
        reliability = (p["support"] + 1) / (p["support"] + p["contradictions"] + 2)
        if gap >= 1.35 or p["positive"] == x["positive"] or i in conflicts:
            continue
        conflicts.add(i)
        bank[i]["contradictions"] += 1
        sudden = reliability >= .75 and p["support"] >= 2
        bank[i]["weight"] *= .15 if sudden else .75
        events.append(dict(prototype=i, expected=p["positive"], observed=x["positive"],
                           confidence=reliability, gap=gap, split=sudden))
    for x in rows:
        matches = [(mechanism_gap(p, x), i) for i, p in enumerate(bank)
                   if p["arm"] == x["arm"] and p["positive"] == x["positive"] and p["weight"] > .2]
        gap, idx = min(matches, default=(float("inf"), None))
        if gap < 1.35:
            merge(bank[idx], x, context)
        else:
            bank.append(prototype(x, context))
    return bank, events


def update(arm, state, context, rows, success, raw_ref=None):
    if arm == "B0":
        return {}, []
    if arm in ("B2", "B3"):
        item = dict(context=context)
        if arm == "B2":
            item["raw"] = raw_ref
        else:
            item["text"] = note(rows, success)
        return dict(archive=state.get("archive", []) + [item]), []
    bank = state.get("bank", [])
    if arm == "B6":
        revised, events = revise(bank, rows, context)
        return dict(bank=revised), events
    additions = [x for x in rows if arm == "B4" or x["positive"]]
    return dict(bank=bank + additions), []
