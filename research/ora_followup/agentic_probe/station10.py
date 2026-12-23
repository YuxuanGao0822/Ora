"""Isolated lockstep v1 ABC Station + exact symbolic oracle tool for Arm 4 (fold_tool)."""
from __future__ import annotations

import collections
import importlib.util
import itertools
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve()
_spec = importlib.util.spec_from_file_location(
    "_p10_physical", HERE.parents[1] / "gdn_branch_rl" / "physical.py"
)
_station = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_station)

RT = _station.RT
P = RT / "followup-10-agentic-probe"
TASKS = (
    "reasoning_pnp_d_knapsack",
    "reasoning_pnp_c_balance_two_totals",
    "reasoning_pnp_e_fix_sequence_error",
    "reasoning_pnp_f_two_towers",
)

_station.P = P
_station.ROOT = P / "station-pin"
_station.TASKS = TASKS
_station.SCRIPT = HERE


def _joint_positions(model, data, joints: tuple[str, ...]) -> np.ndarray:
    pts = []
    for name in joints:
        adr = int(model.jnt_qposadr[model.joint(name).id])
        pts.append(data.qpos[adr : adr + 3].copy())
    return np.asarray(pts, dtype=np.float64)


def _in_rot_rect(xy: np.ndarray, center: np.ndarray, half: np.ndarray, yaw: float, margin: float = 0.025) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    d = xy - center
    lx = d[:, 0] * c + d[:, 1] * s
    ly = -d[:, 0] * s + d[:, 1] * c
    return (np.abs(lx) <= half[0] + margin) & (np.abs(ly) <= half[1] + margin)


def _in_rect(xy: np.ndarray, rect: list[float], margin: float = 0.015) -> np.ndarray:
    x0, x1, y0, y1 = rect
    return (
        (xy[:, 0] >= x0 - margin)
        & (xy[:, 0] <= x1 + margin)
        & (xy[:, 1] >= y0 - margin)
        & (xy[:, 1] <= y1 + margin)
    )


def _tool_knapsack(env) -> dict:
    ev = env._task_evaluator
    colors = ("red", "blue", "amber", "purple", "slate", "cyan")
    weights = [int(x) for x in ev._weights]
    scores = [int(x) for x in ev._scores]
    cap = int(ev._capacity)
    opt = int(ev._optimum)
    pos = _joint_positions(env.model, env.data, ev.object_joints())
    inside_mask = _in_rot_rect(pos[:, :2], ev._center, ev._half, ev._region_yaw, margin=0.025)
    inside = {i for i, flag in enumerate(inside_mask) if flag}

    optimal_sets = []
    for r in range(1, 7):
        for comb in itertools.combinations(range(6), r):
            w = sum(weights[i] for i in comb)
            s = sum(scores[i] for i in comb)
            if w <= cap and s == opt:
                optimal_sets.append(comb)
    assert optimal_sets, "No optimal knapsack subset found"
    # Pick optimal subset maximizing overlap with already-placed cubes (fewest moves).
    best = max(optimal_sets, key=lambda c: (len(inside & set(c)), -len(c), -sum(weights[i] for i in c)))
    best_set = set(best)
    missing = [colors[i] for i in best if i not in inside]
    wrong = [colors[i] for i in sorted(inside - best_set)]
    in_names = [colors[i] for i in sorted(inside)]
    best_names = [colors[i] for i in best]
    best_w = sum(weights[i] for i in best)

    steps = []
    if wrong:
        steps.append(f"Remove wrongly placed cube(s) from the green area: {', '.join(wrong)}.")
    if missing:
        steps.append(f"Place missing optimal cube(s) fully inside the green area: {', '.join(missing)}.")
    if not steps:
        steps.append("All optimal cubes are near the green area; adjust any cube straddling the boundary and release.")
    text = (
        f"TOOL[knapsack_solver]: Exact optimal choice is {', '.join(best_names)} "
        f"(total weight {best_w} <= {cap}, score {opt}). "
        f"Currently in green area: {', '.join(in_names) if in_names else 'none'}. "
        + " ".join(steps)
    )
    return dict(complete=False, tool="knapsack_solver", text=text, optimal=best_names, inside=in_names, missing=missing, wrong=wrong)


def _tool_balance(env) -> dict:
    ev = env._task_evaluator
    goal = ev._goal
    joints = tuple(ev._object_joints)
    area_a = list(goal["area_a"])
    area_b = list(goal["area_b"])
    val_map = goal["values"]
    val_colors = {int(k): v for k, v in goal["value_colors"].items()}
    half_target = int(goal["target_half"])

    # In YAM top view, +Y is left and -Y is right.
    cy_a = 0.5 * (area_a[2] + area_a[3])
    cy_b = 0.5 * (area_b[2] + area_b[3])
    name_a, name_b = ("left green area", "right green area") if cy_a >= cy_b else ("right green area", "left green area")

    pos = _joint_positions(env.model, env.data, joints)
    in_a = _in_rect(pos[:, :2], area_a, margin=0.015)
    in_b = _in_rect(pos[:, :2], area_b, margin=0.015)

    vals = [int(val_map[j]) for j in joints]
    cols = [val_colors[v] for v in vals]
    n = len(joints)
    cur_side = ["A" if in_a[i] and not in_b[i] else ("B" if in_b[i] and not in_a[i] else "U") for i in range(n)]
    sum_a = sum(vals[i] for i in range(n) if cur_side[i] == "A")
    sum_b = sum(vals[i] for i in range(n) if cur_side[i] == "B")

    # Find equal-sum partition of all n cubes minimizing moves from current placement.
    best_mask, best_keep = None, -1
    for mask in range(1 << n):
        sa = sum(vals[i] for i in range(n) if (mask >> i) & 1)
        if sa != half_target:
            continue
        keep = sum(
            1
            for i in range(n)
            if ((mask >> i) & 1 and cur_side[i] == "A") or (not ((mask >> i) & 1) and cur_side[i] == "B")
        )
        if keep > best_keep:
            best_keep = keep
            best_mask = mask
    assert best_mask is not None, "No equal-sum partition found"

    goal_a = collections.Counter(f"{cols[i]}({vals[i]})" for i in range(n) if (best_mask >> i) & 1)
    goal_b = collections.Counter(f"{cols[i]}({vals[i]})" for i in range(n) if not ((best_mask >> i) & 1))
    cur_a_cnt = collections.Counter(f"{cols[i]}({vals[i]})" for i in range(n) if cur_side[i] == "A")
    cur_b_cnt = collections.Counter(f"{cols[i]}({vals[i]})" for i in range(n) if cur_side[i] == "B")
    unplaced_cnt = collections.Counter(f"{cols[i]}({vals[i]})" for i in range(n) if cur_side[i] == "U")

    fmt = lambda c: ", ".join(f"{k}x{v}" for k, v in sorted(c.items())) if c else "none"
    to_a = goal_a - cur_a_cnt
    to_b = goal_b - cur_b_cnt
    steps = []
    if to_a:
        steps.append(f"Move into {name_a}: {fmt(to_a)}.")
    if to_b:
        steps.append(f"Move into {name_b}: {fmt(to_b)}.")
    if not steps:
        steps.append("Cubes match a balanced split; ensure every cube lies flat fully inside its green outline and release.")

    text = (
        f"TOOL[balance_solver]: Target sum per area is {half_target}. "
        f"Current {name_a}: sum={sum_a} ({fmt(cur_a_cnt)}); "
        f"current {name_b}: sum={sum_b} ({fmt(cur_b_cnt)}); unplaced: {fmt(unplaced_cnt)}. "
        f"Valid target split: {name_a} = [{fmt(goal_a)}], {name_b} = [{fmt(goal_b)}]. "
        + " ".join(steps)
    )
    return dict(complete=False, tool="balance_solver", text=text, target_half=half_target, sum_a=sum_a, sum_b=sum_b)


def _tool_fix_sequence(env) -> dict:
    ev = env._task_evaluator
    sites = ev._sites
    required = list(ev._required)
    colors = list(ev._colors)
    wrong = int(ev._wrong)
    pos = _joint_positions(env.model, env.data, ev.object_joints())
    xy = pos[:, :2]
    n_row = int(ev._n_row)

    # Order sites left-to-right in top-view (+Y is left, -Y is right).
    ltr = sorted(range(n_row), key=lambda idx: -sites[idx, 1])
    pos_ltr = ltr.index(wrong) + 1  # 1..6 from left to right
    wrong_color = colors[wrong]
    req_color = required[wrong]

    # Check whether original wrong cube is in discard patch.
    dc, dh = ev._discard_center, ev._discard_half
    wrong_in_discard = bool(
        abs(xy[wrong, 0] - dc[0]) <= dh[0] and abs(xy[wrong, 1] - dc[1]) <= dh[1]
    )

    # Check current occupant of the target slot.
    dists = np.linalg.norm(xy - sites[wrong], axis=1)
    occ = [k for k in range(len(xy)) if dists[k] <= max(float(ev._tol), 0.025)]
    occ_desc = ", ".join(colors[k] for k in occ) if occ else "empty"
    has_correct_repl = any(colors[k] == req_color and k >= n_row for k in occ)

    steps = []
    if not wrong_in_discard:
        steps.append(f"Lift the wrong {wrong_color} cube from slot {pos_ltr} (counting 1..6 left-to-right) and place it fully inside the discard patch.")
    if not has_correct_repl:
        steps.append(f"Pick a {req_color} replacement cube from the supply zone and place it cleanly into slot {pos_ltr}.")
    if not steps:
        steps.append(f"Slot {pos_ltr} has {req_color} and wrong cube is in discard; check alignment and release without touching the other five cubes.")

    text = (
        f"TOOL[sequence_checker]: Required 6-cube left-to-right colors: {', '.join(required[i] for i in ltr)}. "
        f"Slot {pos_ltr} from left must be {req_color} (currently: {occ_desc}). "
        f"Original wrong {wrong_color} cube in discard patch: {'yes' if wrong_in_discard else 'NO'}. "
        + " ".join(steps)
        + " Do not move the other five row cubes."
    )
    return dict(
        complete=False,
        tool="sequence_checker",
        text=text,
        slot_ltr=pos_ltr,
        wrong_color=wrong_color,
        req_color=req_color,
        wrong_in_discard=wrong_in_discard,
        has_correct_repl=has_correct_repl,
    )


def _tool_two_towers(env) -> dict:
    ev = env._task_evaluator
    pads = ev._pads  # [left_pad, right_pad]
    targets = [list(t) for t in ev._targets]  # [target_left, target_right]
    colors = list(ev._colors)
    pos = _joint_positions(env.model, env.data, ev.object_joints())

    pad_cubes = [[], []]
    for k in range(len(colors)):
        d0 = float(np.linalg.norm(pos[k, :2] - pads[0]))
        d1 = float(np.linalg.norm(pos[k, :2] - pads[1]))
        if min(d0, d1) <= 0.055:
            p = 0 if d0 <= d1 else 1
            pad_cubes[p].append((float(pos[k, 2]), colors[k]))
    cur = [[c for _, c in sorted(pad_cubes[p])] for p in range(2)]

    steps = []
    for p, side in ((0, "left"), (1, "right")):
        tgt = targets[p]
        got = cur[p]
        # Longest matching bottom-to-top prefix
        match = 0
        while match < len(got) and match < len(tgt) and got[match] == tgt[match]:
            match += 1
        wrong_above = got[match:]
        rem = tgt[match:]
        if wrong_above:
            steps.append(f"On {side} pad, remove misplaced cube(s) {', '.join(reversed(wrong_above))} first.")
        if rem:
            steps.append(f"On {side} pad, stack remaining bottom-to-top: {', '.join(rem)}.")
    if not steps:
        steps.append("Both towers match target order; ensure cubes are centered on the white pads and release.")

    text = (
        f"TOOL[tower_checker]: Left pad target bottom-to-top: {', '.join(targets[0])} "
        f"(currently: {', '.join(cur[0]) if cur[0] else 'empty'}). "
        f"Right pad target bottom-to-top: {', '.join(targets[1])} "
        f"(currently: {', '.join(cur[1]) if cur[1] else 'empty'}). "
        + " ".join(steps)
    )
    return dict(complete=False, tool="tower_checker", text=text, current_left=cur[0], current_right=cur[1])


_TOOLS = {
    "reasoning_pnp_d_knapsack": _tool_knapsack,
    "reasoning_pnp_c_balance_two_totals": _tool_balance,
    "reasoning_pnp_e_fix_sequence_error": _tool_fix_sequence,
    "reasoning_pnp_f_two_towers": _tool_two_towers,
}


class Station(_station.Station):
    """Pipe-based lockstep ABC station for v1 tasks with optional Arm-4 oracle tool RPC."""

    def _rpc(self, op, *args):
        assert op in ("reset", "step", "drain", "oracle_tool")
        return super()._rpc(op, *args)

    def oracle_tool(self):
        return self._rpc("oracle_tool")


class _V1World(_station._World):
    def reset(self, seed, task):
        assert task in TASKS and 0 <= int(seed) < 10
        self._reset(int(seed), task, clock=1024.0)
        return self._observe(None)

    def _observe(self, snap):
        obs = super()._observe(snap)
        m = obs["live_metrics"] if not self.ended else obs["metrics"]
        obs["v1_success"] = bool(m.get("success", False))
        prog = m.get("progress", m.get("shaping", m.get("reward", 0.0)))
        obs["v1_progress"] = float(prog) if prog is not None else 0.0
        return obs

    def oracle_tool(self):
        assert not self.ended and self.a.task in _TOOLS
        self.mj.mj_fwdPosition(self.e.model, self.e.data)
        cur_m = (
            _station._metrics(self.e._step_task_eval.to_info(squeeze=True))
            if self.e._step_task_eval is not None
            else _station._metrics(self.a.metrics)
        )
        if bool(cur_m.get("success", False)):
            return dict(
                complete=True,
                tool="verifier",
                text="TOOL_VERIFY: COMPLETE. Every task condition is currently satisfied. Stop now.",
            )
        return _TOOLS[self.a.task](self.e)


def _serve10(out: Path, fd: int, pipe: int) -> None:
    from multiprocessing.connection import Connection
    import traceback

    with Connection(pipe) as conn:
        world = None
        try:
            rev = _station._prepare(_station._owned(out), fd)
            world = _V1World()
            conn.send((True, rev))
            while True:
                try:
                    op, args = conn.recv()
                except EOFError:
                    break
                assert op in ("reset", "step", "drain", "oracle_tool"), op
                conn.send((True, getattr(world, op)(*args)))
        except Exception:
            conn.send((False, traceback.format_exc()))
            raise
        finally:
            if world is not None:
                world.a.close()


if __name__ == "__main__":
    _serve10(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
