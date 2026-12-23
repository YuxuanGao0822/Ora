"""Six-arm formal experiment. Bootstrap complete streams, preserving within-stream pairing.

Rates are fractions. C3_decline is acquisition episodes 2–5 minus the first C3 episode.
C3_recovery is C3 episodes 2–5 minus the first C3 episode. Slopes use episode units.
The reversal subset requires a change of sign of the preceding stage's physical offset.
"""

import csv
from functools import cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


ARMS = ("B0", "B2", "B3", "B4", "B5", "B6")
STREAMS = tuple(f"s{i}" for i in range(1, 7))
STAGES = ("Acquisition", "C2", "C3", "Distractor", "C1", "C4")
PAIRS = (("B4", "B2"), ("B6", "B2"), ("B6", "B4"), ("B4", "B3"), ("B6", "B3"),
         ("B4", "B5"), *((arm, "B0") for arm in ARMS[1:]))
METRICS = ("success", "in_bin_rate", "grasp", "stable_lift", "drop", "slip")


def _episodes(root):
    rows, schedules = {}, {}
    for path in sorted(root.glob("B*/s*/*/commit.json")):
        arm, stream, directory, _ = path.relative_to(root).parts
        if arm not in ARMS or stream not in STREAMS:
            continue
        record = json.loads(path.read_bytes())
        r = record["summary"]
        i = int(directory)
        key = arm, stream, i
        if (key != (r["arm"], r["stream"], r["index"]) or record["index"] != i
                or not 0 <= i < 30 or not 1000 <= r["seed"] < 7000):
            raise ValueError(f"Unexpected formal episode at {path}")
        spec = tuple(r[k] for k in ("seed", "stage", "within", "condition", "appearance", "profile",
                                    "task", "request", "budget", "policy_seed"))
        if spec != schedules.setdefault((stream, i), spec):
            raise ValueError(f"Unpaired schedule at {path}")

        oracle = path.parent / record["attempt"] / "oracle"
        physical = json.loads((oracle / "physical.json").read_bytes())
        bottles = physical["bottles"]
        if len(bottles) != 4:
            raise ValueError(f"Expected four bottles at {path}")
        prior = rows.get((arm, stream, i - r["within"]))
        offset = r["profile"].get("offset", 0.)
        rows[key] = dict(
            arm=arm, stream=stream, index=i, seed=r["seed"], stage=r["stage"], within=r["within"],
            condition=r["condition"], appearance=r["appearance"], offset_mm=1000 * offset,
            previous_stage=prior and prior["stage"], previous_condition=prior and prior["condition"],
            previous_appearance=prior and prior["appearance"], attempt=str(oracle.parent.relative_to(root)),
            reversal=prior and prior["offset_mm"] * offset < 0,
            success=int(r["success"]), in_bin=r["in_bin"], in_bin_rate=r["in_bin"] / 4,
            grasp=len({e["name"] for e in physical["events"] if e["kind"] == "grasp"}) / 4,
            **{k: sum(b[k] for b in bottles) / 4 for k in ("stable_lift", "drop", "slip")},
            chunks=r["chunks"], elapsed_s=r["elapsed_s"], termination=r["termination"], git_sha=r["git_sha"],
        )
    return rows


def _slope(values):
    x = np.arange(len(values)) - (len(values) - 1) / 2
    return (x @ values) / (x @ x)


def _scores(rows):
    stages = {stage: [r for r in rows if r["stage"] == stage] for stage in STAGES}
    for stage, block in stages.items():
        if [r["within"] for r in block] != [1, 2, 3, 4, 5]:
            raise ValueError(f"Invalid {stage} block in {rows[0]['stream']}")
    values = {stage: np.array([[r[k] for k in METRICS] for r in block]) for stage, block in stages.items()}
    acquisition = values["Acquisition"][1:].mean(0)
    c3 = values["C3"]
    tail = c3[1:].mean(0)
    pre_shift = values[stages["C3"][0]["previous_stage"]][1:].mean(0)
    scores = {stage: v.mean(0) for stage, v in values.items()}
    scores.update(overall=np.mean(list(scores.values()), axis=0), Acquisition_last4=acquisition,
                  C3_first=c3[0], C3_decline=acquisition - c3[0], C3_local_decline=pre_shift - c3[0], C3_last4=tail,
                  C3_recovery=tail - c3[0], C3_slope_last4=_slope(c3[1:]), C3_slope_all5=_slope(c3),
                  C1_vs_Acquisition_last4=scores["C1"] - acquisition,
                  C2_vs_Acquisition_last4=scores["C2"] - acquisition,
                  target_only=np.mean([v for k, v in scores.items() if k != "Distractor"], axis=0))
    for scope, score in scores.items():
        block = stages.get(scope.split("_")[0])
        yield scope, score, block[0] if block else {}


@cache
def _resamples(n):
    # At most 6**6 ordered bootstrap draws. Each column resamples n whole streams.
    return np.indices((n,) * n, dtype=np.int8).reshape(n, -1)


def _statistics(values, paired, decline):
    n = len(values)
    x = np.stack(list(values.values()))
    low = high = [None] * len(METRICS)
    if n > 1:
        low, high = np.quantile(x[_resamples(n)].mean(axis=0), [.025, .975], axis=0)
    for j, metric in enumerate(METRICS):
        result = dict(metric=metric, n_streams=n, streams=" ".join(values), mean=x[:, j].mean(),
                      ci95_low=low[j], ci95_high=high[j])
        if paired:
            lower = (metric in {"drop", "slip"}) != decline
            gains = np.round(x[:, j] * (-1 if lower else 1), 12)
            result.update(prefer="lower" if lower else "higher", wins=np.count_nonzero(gains > 0),
                          ties=np.count_nonzero(gains == 0), losses=np.count_nonzero(gains < 0))
        yield result


def summarize(root: Path) -> dict:
    episodes = _episodes(root)
    coverage, streams, means, paired = [], [], [], []
    by_scope = {}
    for arm, stream in product(ARMS, STREAMS):
        missing = [i for i in range(30) if (arm, stream, i) not in episodes]
        coverage.append(dict(arm=arm, stream=stream, completed=30 - len(missing),
                             missing_indices=" ".join(map(str, missing))))
        if missing:
            continue
        rows = [episodes[arm, stream, i] for i in range(30)]
        for scope, score, block in _scores(rows):
            streams.append(dict(arm=arm, stream=stream, scope=scope, previous_stage=block.get("previous_stage"),
                                previous_condition=block.get("previous_condition"), condition=block.get("condition"),
                                reversal=block.get("reversal"), **dict(zip(METRICS, score))))
            by_scope.setdefault((scope, "all"), {})[arm, stream] = score
            if scope.startswith("C3") and block["reversal"]:
                by_scope.setdefault((scope, "reversal"), {})[arm, stream] = score
                if block["appearance"] == block["previous_appearance"]:
                    by_scope.setdefault((scope, "physics_only"), {})[arm, stream] = score
            if scope.startswith("C2") and not block["reversal"] and block["appearance"] != block["previous_appearance"]:
                by_scope.setdefault((scope, "appearance_only"), {})[arm, stream] = score

    for (scope, subset), scores in by_scope.items():
        for arm, reference in [*((arm, None) for arm in ARMS), *PAIRS]:
            values = {}
            for stream in STREAMS:
                if (arm, stream) in scores and (not reference or (reference, stream) in scores):
                    a = scores[arm, stream]
                    values[stream] = a - scores[reference, stream] if reference else a
            if not values:
                continue
            out = paired if reference else means
            for stat in _statistics(values, bool(reference), scope.endswith("_decline")):
                out.append(dict(arm=arm, reference=reference, scope=scope, subset=subset, **stat))

    directory = root / "evaluation"
    directory.mkdir(exist_ok=True)
    tables = dict(coverage=coverage, episodes=list(episodes.values()), streams=streams, means=means, paired=paired)
    for name, rows in tables.items():
        with (directory / f"{name}.csv").open("w", newline="") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    print(f"{len(episodes)}/1080 episodes, {sum(r['completed'] == 30 for r in coverage)}/36 complete arm-streams")
    return tables


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
