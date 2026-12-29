"""Timing only. Do not interpret this fixed-target tape as a rollout."""
from collections import Counter
import json
from pathlib import Path
import os

from ora.robot.yamctl import LinearChunkPlayback, TickChunkPlayback
from .test_tick_player import BOUNDS, START, knots


def schedule(n, origin=None):
    """Use a fixed 47-tick ramp, then queue five identical-duration rows per chunk."""
    tick_mode = origin is None
    now = 0 if tick_mode else float(origin)
    player = (TickChunkPlayback if tick_mode else LinearChunkPlayback)(1 / 30, BOUNDS, START, now)
    targets = knots(0)
    starts = []
    submitted = 0
    for tick in range(47 + 84 * n + 4):
        if submitted < n and not player.nq:
            submitted += 1
            player.enqueue(submitted, targets, player.last_time)
        if player.gate(now) == 1:
            break
        player.sample(now)
        for identity, row, _, _ in player.events:
            if row == 0:
                if identity != len(starts) + 1:
                    raise RuntimeError("Invalid control stream")
                starts.append(0 if identity == 1 else tick)
        player.events.clear()
        now += 1 if tick_mode else .002
    if len(starts) != n or player.underflows != 1:
        raise RuntimeError("Incomplete timing tape")
    return starts


def compare():
    v2 = schedule(2304)
    if v2 != [0] + [47 + (250*i + 2)//3 for i in range(1, len(v2))]:
        raise RuntimeError("Clock differs from integer oracle")
    report = {"method": "Repeated fixed 5-row target tape, 47-tick bootstrap, no MuJoCo or policy",
              "clock_v2": {"first_eight_ticks": v2[:8], "n": len(v2)}}
    for version, offset in (("clock_v1_legacy", 2_000_000), ("clock_v1_high_epoch", 2_200_000)):
        ticks = schedule(len(v2), offset)
        delta = [a - b for a, b in zip(ticks, v2, strict=True)]
        report[version] = dict(origin_s=offset, first_eight_ticks=ticks[:8],
                               capture_tick_minus_v2_histogram={n: dict(Counter(delta[:n]))
                                                                for n in (160, 768, 2304)})
    return report


if __name__ == "__main__":
    build = Path(os.environ["YAMCTL_BUILD"]).resolve().parent
    data = dict(simulator_revision=(build / "revision").read_text().strip(), **compare())
    with (build / "schedule.json").open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(json.dumps(data))
