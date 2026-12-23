"""Sealed simulator schedules. Never forward an episode specification to the policy."""
import itertools
import json
import random

from ..environments.physics_randomization import TASK, REQUEST, ALTERNATIVES, MUG, PLATES

DEV = range(100, 110)
ARMS = ("B0", "B2", "B3", "B4", "B5", "B6")
GRID = {
    "P0": {},
    "C_med": dict(mass=.250, offset=.045, slide=.12, torsion=.006),
    "C_hard": dict(mass=.350, offset=.055, slide=.08, torsion=.004),
    "C_sym": dict(mass=.250, offset=0., slide=.06, torsion=.003),
}
# Intermediate mass and contact settings from the paired development replays.
REFINED = {
    name: dict(mass=m, offset=.040, slide=s, torsion=.015)
    for name, m, s in (("R1", .080, .22), ("R2", .080, .38), ("R3", .125, .38), ("R4", .125, .58))
}
REQUESTS = {
    TASK: REQUEST,
    MUG: dict(mug_count=2, mug_variant="mug_0", randomize_scales=False),
    PLATES: dict(plate_count=1, plate_variant="plate_0", randomize_scales=False),
}


def episode(seed, condition, profile, appearance="A0", task=TASK, sample=0, variant=None):
    request = REQUESTS[task].copy()
    if variant:
        request["bottle_variant"] = variant
    return dict(seed=seed, condition=condition, profile=profile, appearance=appearance if task == TASK else None,
                task=task, request=request, budget=256 if task == PLATES else 192,
                sample=sample, policy_seed=sample)


def sweep():
    for seed in DEV:
        for name, cfg in GRID.items():
            yield episode(seed, name, cfg)
        for task, cfg in ALTERNATIVES.items():
            for name, values in (("P0", {}), ("backup", cfg)):
                yield episode(seed, name, values, task=task)


def recovery(gold):
    cfg = gold["profile"]
    for seed in DEV:
        for a, p in (("A0", "P1-"), ("A1", "P1+"), ("A1", "P1-"), ("A1", "P0")):
            yield episode(seed, p, regime(cfg, p), a)
    for sample in range(1, 9):
        for seed in DEV:
            yield episode(seed, "P1+", cfg, sample=sample)


def regime(profile, sign):
    if sign == "P0":
        return {}
    return dict(profile, offset=abs(profile["offset"]) * (1 if sign == "P1+" else -1))


def formal(profile):
    # Balance each probe across early, middle and late positions. C1 always follows the distractor.
    rng = random.Random(47191)
    for i, order in enumerate(itertools.permutations(("C2", "C3", "C4"))):
        a, p = i % 2, int(i in (1, 2, 5))
        seeds = iter(rng.sample(range(1000 * (i + 1), 1000 * (i + 2)), 30))
        stream = f"s{i+1}"
        rows = []
        for stage in ("Acquisition", order[0], order[1], "Distractor", "C1", order[2]):
            appearance = "A" + str(a ^ (stage in ("C2", "C4")))
            condition = ("P1+", "P1-")[p ^ (stage in ("C3", "C4"))]
            distract = stage == "Distractor"
            if distract:
                condition, appearance = "P0", None
            for within in range(1, 6):
                spec = episode(next(seeds), condition, regime(profile, condition), appearance,
                               variant="bottle_1" if distract else None)
                rows.append(dict(spec, stream=stream, index=len(rows), stage=stage, within=within))
        yield stream, rows


def chains(root):
    phase = root.name
    if phase == "formal":
        for stream, rows in formal(json.loads((root.parent / "gold.json").read_text())["profile"]):
            for arm in ARMS:
                yield arm, stream, rows
        return
    if phase == "sweep":
        trials = sweep()
    elif phase == "refine":
        trials = (episode(seed, name, cfg) for seed in DEV for name, cfg in REFINED.items())
    elif phase == "recovery":
        trials = recovery(json.loads((root.parent / "gold.json").read_text()))
    else:
        trials = json.loads((root / "trials.json").read_text())
    for i, row in enumerate(trials):
        stream = f"dev-{i:04d}"
        yield "B0", stream, [dict(row, index=0, stream=stream)]
