"""Tray-only post-action reward accounting and diagnostics, never model inputs.

One sample per submitted action chunk at the native live gate. The final
drain completes the last transition. It never creates another action, time
penalty, or residual cost. Keep the drain correction in that last PPO row.
"""
from __future__ import annotations

import math
from statistics import median

import numpy as np


FAILURES = ("ball_lost_after_hold", "late_placement", "early_placement", "rough_placement")
NORMS = ("pos_mm", "rot_deg", "grip")


def _state(obs, kind):
    """Use native final metrics after drain, live gate metrics everywhere else."""
    prefix = "" if kind == "drain" else "live_"
    m, sc, judge = obs[prefix + "metrics"], obs[prefix + "scene"], obs["judge09"]
    flags = ("success", "hold_complete", "inside_tray", "ball_dropped", "both_handles_gripped",
             "tray_table_contact", "lifted", "settling", *FAILURES)
    row = {k: bool(m[k]) for k in flags}
    # hold_duration_s is the *required* duration in abc-rigor. Only
    # continuous_hold_s measures progress. 15..18 s has a graded payout.
    row.update(kind=kind, chunk=int(obs["chunk"]), completed=int(obs["completed"]),
               physical_sha=obs["physical_sha"], sim_time_s=float(obs["sim_time_s"]),
               captured_time_s=float(obs["captured_time_s"]),
               tray_lift_m=float(m["tray_lift_m"]), air_s=float(m["continuous_hold_s"]),
               tray_tilt_deg=float(sc["tray_tilt_deg"]),
               handle_height_diff_m=float(sc["handle_height_diff_m"]),
               ball_radial_offset_m=math.hypot(*sc["ball_local_xyz"][:2]),
               touch_air_s=judge["touch_air_s"], touch_in_window=judge["touch_in_window"],
               final_reward=float(judge["final_reward"]) if row["success"] else 0.)
    if row["success"]:
        assert 0.799999 <= row["final_reward"] <= 1.000001
    assert all(math.isfinite(x) for x in row.values() if isinstance(x, float))
    row["safe"] = row["inside_tray"] and not row["ball_dropped"] and not row["ball_lost_after_hold"]
    row["return_with_ball"] = (row["hold_complete"] and row["safe"]
                               and row["tray_table_contact"] and not row["lifted"])
    return row


def _clip01(v):
    return max(0., min(1., v))


def _potential(row, zref):
    if not row["hold_complete"]:
        return 2. * _clip01(row["air_s"] / 10.)
    if row["ball_lost_after_hold"]:
        return 2.
    if row["inside_tray"]:
        return 2. + 4. * _clip01(1. - row["tray_lift_m"] / zref)
    return 2.


def _costs(row, touched):
    costs = dict(tilt=0., dz=0., radial=0., urgency=0.)
    if row["tray_lift_m"] >= .03 and row["inside_tray"]:
        costs.update(tilt=max(-.05, -.01 * (row["tray_tilt_deg"] / 5.)**2),
                     dz=max(-.05, -.01 * (row["handle_height_diff_m"] / .015)**2),
                     radial=max(-.05, -.005 * (row["ball_radial_offset_m"] / .08)**2))
    if row["hold_complete"] and not touched:
        costs["urgency"] = -.02 if row["air_s"] <= 14. else -.06
    return costs


def _residuals(u):
    a = np.asarray(u, dtype=np.float64)
    assert a.shape == (14,) and np.isfinite(a).all() and np.abs(a).max() <= 1.
    a = a.reshape(2, 7)
    # Chunk-end ramp residuals (at substep k=4) before gripper clipping, one row per arm.
    norms = np.column_stack((30. * np.linalg.norm(a[:, :3], axis=1),
                             math.degrees(.15) * np.linalg.norm(a[:, 3:6], axis=1),
                             .05 * np.abs(a[:, 6])))
    return norms, -.01 * float(np.mean(a**2))


class Score:
    def __init__(self, initial_obs):
        initial = _state(initial_obs, "reset")
        assert initial["chunk"] == 0 and not initial["hold_complete"]
        initial.update(phi=_potential(initial, None), reward=0., parts={})
        self.rows = [initial]
        self.norms = {"pre": [], "post": []}
        self.zref = None
        self.touch_bonus = 0.
        self.awarded = set()
        self.touched = False
        self.finished = False

    def _events(self, row):
        parts = {}
        # Settlement takes one second. Require the native late latch or the
        # native touchdown clock outside the window in an ongoing settlement.
        # If a delayed latch follows an earlier +6, reconcile the difference
        # once. The terminal late penalty is a separate item.
        if row["hold_complete"]:
            self.touched |= row["tray_table_contact"]
            if self.zref is None:
                self.zref = max(.05, row["tray_lift_m"])
        row["late_at_touch"] = bool(row["late_placement"] or (
            row["settling"] and row["touch_air_s"] is not None and
            row["touch_air_s"] >= 10. and not row["touch_in_window"]))
        if (row["both_handles_gripped"] and row["inside_tray"] and
                row["tray_lift_m"] >= .05 and "lift" not in self.awarded):
            parts["lift"] = 1.
        if row["hold_complete"] and not row["ball_lost_after_hold"]:
            if "hold" not in self.awarded:
                parts["hold"] = 4.
            if row["tray_table_contact"] and row["inside_tray"] and not self.touch_bonus:
                parts["touch"] = self.touch_bonus = 1. if row["late_at_touch"] else 6.
        if self.touch_bonus == 6. and row["late_at_touch"]:
            parts["late_adjustment"] = -5.
            self.touch_bonus = 1.
        if row["success"] and "terminal" not in self.awarded:
            parts["terminal"] = 20. * row["final_reward"]
        if (any(row[f] for f in FAILURES) or (not row["hold_complete"] and row["ball_dropped"])) and "failure" not in self.awarded:
            parts["failure"] = -1.
        self.awarded.update(parts)
        row["phi"] = _potential(row, self.zref)
        parts["potential"] = row["phi"] - self.rows[-1]["phi"]
        return parts

    def _append(self, row, parts):
        reward = math.fsum(parts.values())
        assert math.isfinite(reward)
        row.update(parts=parts, reward=reward)
        self.rows.append(row)
        return reward

    def step(self, obs_after, u):
        row = _state(obs_after, "step")
        assert not self.finished and row["chunk"] == len(self.rows)
        phase = "post" if self.rows[-1]["hold_complete"] else "pre"
        norms, penalty = _residuals(u)
        self.norms[phase].append(norms)
        row.update(phase_before=phase, **dict(zip(NORMS, np.median(norms, axis=0).tolist())))
        parts = self._events(row)
        parts.update(residual=penalty, **_costs(row, self.touched))
        return self._append(row, parts)

    def stop(self):
        """Training only. Evaluation runs to native done or 768 actions."""
        r = self.rows[-1]
        for name in ("success", *FAILURES):
            if r[name]:
                return name
        if r["chunk"] >= 300:
            return "budget"
        if r["chunk"] >= 180 and not r["hold_complete"] and r["ball_dropped"]:
            return "dropped_180"
        return None

    def finish(self, drained_obs):
        tail = _state(drained_obs, "drain")
        assert not self.finished and tail["chunk"] == tail["completed"] == len(self.rows) - 1
        self.finished = True
        if tail["chunk"]:
            parts = self._events(tail)
            # Policy may have stopped with one interval still in flight.
            # Replace the last endpoint costs instead of charging twice.
            old = self.rows[-1]["parts"]
            for k, v in _costs(tail, self.touched).items():
                parts[k] = v - old[k]
        else:
            parts = {}
            tail["phi"] = self.rows[-1]["phi"]
        adjustment = self._append(tail, parts)
        return adjustment, self._summary()

    def _summary(self):
        final = self.rows[-1]
        def first(test):
            return next((r["chunk"] for r in self.rows if test(r)), None)

        summary = dict(terminal_success=final["success"], final_reward=final["final_reward"],
                       episode_return=math.fsum(r["reward"] for r in self.rows),
                       first_hold_chunk=first(lambda r: r["hold_complete"]),
                       first_return_chunk=first(lambda r: r["return_with_ball"]),
                       first_failure_chunk=first(lambda r: any(r[f] for f in FAILURES)),
                       touch_bonus=self.touch_bonus, z_ref_m=self.zref)
        summary.update(hold_complete=summary["first_hold_chunk"] is not None,
                       table_return_with_ball=summary["first_return_chunk"] is not None,
                       **{k: final[k] for k in FAILURES})

        # As in 08, include only consecutive safe, phase-matched live samples
        # with at least 1 mm of descent, up to touchdown or first loss. No
        # terminal drain, no zero imputation for absent descent intervals.
        prior, descending = None, []
        for r in self.rows[1:-1]:
            if not r["hold_complete"]:
                continue
            if not r["safe"]:
                break
            if (prior is not None and prior["chunk"] + 1 == r["chunk"]
                    and prior["tray_lift_m"] - r["tray_lift_m"] >= .001):
                descending.append(r)
            if r["return_with_ball"]:
                break
            prior = r
        summary["descending_chunks"] = len(descending)
        for name, key, scale in (("abs_dz_mm", "handle_height_diff_m", 1000.),
                                 ("tilt_deg", "tray_tilt_deg", 1.),
                                 ("ball_radial_offset_mm", "ball_radial_offset_m", 1000.)):
            summary["descending_" + name] = (median(abs(r[key]) * scale for r in descending)
                                              if descending else None)
        for phase, spans in self.norms.items():
            summary[phase + "_chunks"] = len(spans)
            meds = np.median(np.concatenate(spans), axis=0).tolist() if spans else [None] * 3
            summary.update({phase + "_" + k: v for k, v in zip(NORMS, meds)})
        return summary
