"""Milestone 1 wrapper around the pinned, pipe-based ABC Station.

Only this private module instance is configured. The parent and station
interpreter both use the 09 output root and the unmodified run_card check.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys


HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location(
    "_m1_physical", HERE.parents[1] / "gdn_branch_rl" / "physical.py")
_station = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_station)
_station.P = _station.RT / "followup-09-spatial-bypass-m1"
# The remote fork advanced its ABC pin while the M1 work was starting.
# Verify the staged simulator against the last reproducible pre-update
# checkout, isolated inside M1. No change to the simulator or suite files.
_station.ROOT = _station.P / "station-pin"
_station.SCRIPT = HERE
TRAY = _station.TRAY


class Station(_station.Station):
    """No snapshot or alternate task in this from-reset comparison."""

    def _rpc(self, op, *args):
        assert op in ("reset", "step", "drain")
        return super()._rpc(op, *args)


class _TrayWorld(_station._World):
    def reset(self, seed, task):
        assert task == TRAY and 0 <= seed < 60
        # The original lockstep playback uses a monotonic origin inherited
        # across trials. Start each trial on the same time grid instead.
        # This does not set the task clock, the simulator time, or the dt.
        self._reset(seed, task, clock=1024.0)
        return self._observe(None)

    def _observe(self, snap):
        obs = super()._observe(snap)
        _, _, timers, control = self.snapshot
        # Keep the original image-inclusive signature. The physical hash
        # excludes JPEG and host job identities, retaining the exact integration
        # vector digest, native task/perturbation state and controller state.
        fields = ("seed", "task", "chunk", "completed", "tick", "sim_time_s",
                  "integration_sha256", "live_metrics", "live_scene")
        obs["physical_sha"] = hashlib.sha256(_station._dump(
            [{k: obs[k] for k in fields}, timers, control])).hexdigest()
        # These are consumed strictly by the scoring path. During settlement
        # the evaluator's continuous hold clock already reports zero.
        ev = timers["evaluator"]
        obs["judge09"] = {k: ev[k] for k in
                          ("touch_in_window", "touch_air_s", "final_reward")}
        return obs


if __name__ == "__main__":
    _station._World = _TrayWorld
    _station._serve(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
