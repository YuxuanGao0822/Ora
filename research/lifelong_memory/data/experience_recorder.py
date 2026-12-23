"""Offline four-bottle recorder. Only the returned rows enter persistent memory.

The station keeps raw commands, measured motion and event links under the attempt.
The transferable values use a geometric frame fixed at each confirmed grasp. Task
outcomes are retrospective labels, never features of a new query.
"""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ARMS = ("left", "right")
SCHEMA = 1
WINDOW_S = 0.100


def _index_commands(attempt, times):
    """State i is the result of execution row i-1. Lookahead observations can predate it."""
    commands = [json.loads(line) for line in (attempt / "commands.jsonl").read_bytes().splitlines()]
    if not commands and len(times) == 1:
        return [], np.empty(0, dtype=int)
    with np.load(attempt / "oracle/execution.npz") as f:
        chunk = f["chunk"]
        if (len(chunk) != len(times) - 1 or len(f["measured"]) != len(chunk)
                or not np.array_equal(f["time_s"], times[1:])):
            raise ValueError("Execution and physical ticks disagree")

    edges = np.r_[0, np.flatnonzero(np.diff(chunk)) + 1, len(chunk)].tolist()
    index = []
    for row, lo, hi in zip(commands, edges[:-1], edges[1:], strict=True):
        k = len(index) + 1
        if row["chunk"] != k or chunk[lo] != k or not 0 <= row["observation_tick"] <= lo:
            raise ValueError(f"Misaligned command or observation at chunk {k}")
        if len(row["token_ids"]) != 5 or np.shape(row["actions"]) != (5, 20):
            raise ValueError(f"Invalid Ora action at chunk {k}")
        index.append(dict(chunk=k, command_line=k, token_ids=row["token_ids"],
                          observation_tick=row["observation_tick"], pre_tick=lo, post_tick=hi,
                          execution_slice=[lo, hi]))
    return index, chunk


def _frame(pose, center, axis):
    """World origin and world-to-canonical rotation. Local +z follows the signed geometry axis."""
    rot = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    z = axis / np.linalg.norm(axis)
    x = np.eye(3)[np.argmin(abs(z))]
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    return pose[:3] + rot @ center, np.stack([x, np.cross(z, x), z]) @ rot.T


def _context(context):
    return {key: np.asarray(context[key], dtype=float).reshape(n).tolist()
            for key, n in (("visual", 144), ("proprio", 20))}


def record(attempt: Path, episode_id: str, episode_success: bool, centers, axes, context: dict) -> list[dict]:
    """Index an ended episode. Geometry inputs are local vectors in physical.npz bottle order."""
    oracle = attempt / "oracle"
    report = json.loads((oracle / "physical.json").read_bytes())
    with np.load(oracle / "physical.npz") as f:
        names = f["bottle_names"].tolist()
        times, poses = f["time_s"], f["bottle_pose"]
        xyz, rotations = f["gripper_xyz"].astype(float), f["gripper_rot"]
        loaded = (f["normal_force_n"] >= report["thresholds"]["finger_normal_n"]).all(axis=-1)
    centers, axes = np.asarray(centers, float), np.asarray(axes, float)
    if len(names) != 4 or centers.shape != (4, 3) or axes.shape != (4, 3):
        raise ValueError("Expected four bottles and their local geometry")
    commands, chunks = _index_commands(attempt, times)
    context = _context(context)
    window = round(WINDOW_S / report["dt_s"])
    placement = {b["name"]: b["final_placement"] for b in report["bottles"]}
    by_grasp = {}
    for i, event in enumerate(report["events"]):
        key = event["name"], event["arm"], event["grasp_tick"]
        by_grasp.setdefault(key, []).append(i)

    # Attribute final placement only to the last confirmed lift of a placed object.
    last_lift = {e["name"]: e["grasp_tick"] for e in report["events"] if e["kind"] == "stable_lift"}
    rows, segments = [], []
    for (name, arm, start), indices in by_grasp.items():
        events = {report["events"][i]["kind"]: report["events"][i] for i in indices}
        grasp = events["grasp"]
        b, a = names.index(name), ARMS.index(arm)
        ref, end = grasp["reference_tick"], grasp["last_tick"]
        pre = start - 1
        if not 0 <= pre < ref <= end < len(times):
            raise ValueError("Grasp outside recorded execution")
        before, after = max(0, pre - window), min(end, ref + window)
        origin, local = _frame(poses[ref, b], centers[b], axes[b])
        tip = xyz[:, a]
        point = 1000 * (local @ (tip[ref] - origin))
        # Confidence measures the fraction of the bridged span with observed bilateral load.
        # Censoring is an independent flag. Failed pickups retain their measured evidence.
        coverage = float(loaded[start:end + 1, b, a].mean())
        rows.append(dict(
            schema_version=SCHEMA, context=context, arm=arm, grasp_mm=point.tolist(),
            grasp_rot=(local @ rotations[ref, a]).tolist(), axis_offset_mm=float(point[2]),
            approach_mm=(1000 * (local @ (tip[pre] - tip[before]))).tolist(),
            lift_mm=(1000 * (local @ (tip[after] - tip[ref]))).tolist(),
            lift_duration_s=float(times[after] - times[ref]), confidence=coverage,
            **{k: k in events for k in ("stable_lift", "slip", "drop", "release", "fall", "censored")},
            drift_mm=1000 * grasp["drift_m"], in_bin=placement[name], episode_success=bool(episode_success),
            positive=bool(placement[name] and last_lift.get(name) == start),
        ))
        segments.append(dict(
            experience_line=len(rows), name=name, arm=arm, grasp_tick=start, reference_tick=ref,
            pre_tick=pre, post_tick=end, approach_start_tick=before, lift_end_tick=after,
            execution_slice=[pre, end], chunks=np.unique(chunks[pre:end]).tolist(),
            event_indices=indices,
        ))
        loaded[start:end + 1, b, a] = False

    # Retain unqualified bilateral touches for audits without inventing failed grasps.
    touches = []
    for b, name in enumerate(names):
        for a, arm in enumerate(ARMS):
            edges = np.flatnonzero(np.diff(loaded[:, b, a], prepend=False, append=False))
            for start, stop in edges.reshape(-1, 2).tolist():
                touches.append(dict(name=name, arm=arm, pre_tick=start - 1, post_tick=stop - 1))
    provenance = dict(
        schema_version=SCHEMA, episode_id=episode_id, commands="../commands.jsonl", action_field="actions",
        execution="execution.npz", executed_field="measured", states="physical.npz", outcomes="physical.json",
        indexing="Lines start at 1. State ticks and event indices start at 0. Execution slices are half-open.",
        chunks=commands, segments=segments, brief_contacts=touches,
    )
    (oracle / "action_provenance.json").write_text(json.dumps(provenance, allow_nan=False) + "\n")
    with (attempt / "experience.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=out)
    return rows
