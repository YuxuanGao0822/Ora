"""Frozen Ora-BF16, abc_crank multi_drawer_search. Pilot seeds 3000..3009 only.

Prepare the independent mismatch bank with 'prepare-pool' on a CPU. Launch 'run'
under run_card.py 6. Each of two station lanes has a separate resident policy.
The station owns ground truth. The only cross-attempt message to the policy is
a bounded user note derived from witnessed openings. Object names are verified
simulator annotations, not predictions from a visual recognition model.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
from contextlib import contextmanager
import fcntl
import hashlib
from itertools import combinations
import json
import math
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np

from ..icl import lifelong_runner as native
from ..icl.opening_probe import receive

MODULE = "research.lifelong_memory.wave4_mem.multi_drawer_pilot"
TASK = "multi_drawer_search"
ROOT = native.R / "lifelong-wave4-mem" / "multi_drawer_pilot"
POOL = ROOT / "donors.json"
SEEDS = tuple(range(3000, 3010))
DONORS = (11, 14, 1, 6, 0, 2)  # two historical seeds per cabinet count
BUDGET, TIMEOUT = 2304, 14400
OPEN, REARM = .060, .040  # metres, debounce partially closed handles
CAMS = ("top", "left", "right")
FIRST, EMPTY = "attempt1", "attempt2_empty"
FACT, MISMATCH = "attempt2_discovered_fact", "attempt2_mismatched_fact"
SIM = (0., 1, 0., 1)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def signature(frame, env):
    """Offline only. Include assignments, target order, poses and measured reset state."""
    r = env._last_randomization
    keys = ("active_drawers", "drawer_joints", "stack_poses", "drawer_objects",
            "target_sequence", "goal_bin_pose", "object_set")
    config = {k: r.metadata[k] for k in keys}
    config["object_states"] = r.object_states
    config["qpos_sha256"] = hashlib.sha256(env.data.qpos.tobytes()).hexdigest()
    return dict(initial_image_sha256=[hashlib.sha256(im).hexdigest() for im in frame["images"]],
                initial_state=frame["state"], hidden=json.loads(json.dumps(config, allow_nan=False)))


def verify_reset(first, current):
    for key in ("initial_image_sha256", "initial_state", "hidden"):
        require(current[key] == first[key], f"Non-identical reset: {key}")


def locations(meta):
    # The top camera's horizontal axis is -Y. Stack IDs are randomized.
    order = sorted(meta["active_stack_ids"], key=lambda i: -meta["stack_poses"][i]["pos"][1])
    sides = {1: ["single"], 2: ["left", "right"], 3: ["left", "center", "right"]}[len(order)]
    cabinets = dict(zip(order, sides, strict=True))
    result = {}
    for drawer in meta["active_drawers"]:
        _, number, level = drawer.split("_")
        result[drawer] = f"{cabinets[int(number)]} cabinet {level} drawer"
    return result


def rails(meta, data):
    return {d: float(data.joint(j).qpos[0])
            for d, j in zip(meta["active_drawers"], meta["drawer_joints"], strict=True)}


def crossings(q, latched):
    """Count a new opening only after a return below the closing threshold."""
    opened = []
    for d, value in q.items():
        require(math.isfinite(value), "Nonfinite drawer position")
        if value <= REARM:
            latched.discard(d)
        if value >= OPEN and d not in latched:
            opened.append(d)
            latched.add(d)
    return sorted(opened)


def visible_pixel(model, data, body_id):
    """Conservative line-of-sight witness at a native 600 x 450 pixel center.

    A miss cannot establish emptiness. Only report a nearest hit on the object.
    """
    import mujoco

    groups = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    hit = np.empty(1, dtype=np.int32)
    for name in CAMS:
        camera = data.camera(name)
        rot = camera.xmat.reshape(3, 3)
        x, y, z = (data.xipos[body_id] - camera.xpos) @ rot
        if z >= 0:
            continue
        f = 225 / math.tan(math.radians(float(model.cam_fovy[camera.id])) / 2)
        u, v = int(300 - f*x/z), int(225 + f*y/z)
        for dx in (0, -6, 6, -15, 15):
            for dy in (0, -6, 6, -15, 15):
                i, j = u + dx, v + dy
                if not (0 <= i < 600 and 0 <= j < 450):
                    continue
                direction = rot @ [(i+.5-300)/f, (225-j-.5)/f, -1.]
                distance = mujoco.mj_ray(model, data, camera.xpos, direction, groups, True, -1, hit)
                if distance >= 0 and int(model.geom_bodyid[hit[0]]) == body_id:
                    return dict(camera=name, pixel=[i, j])
    return None


def inspect_drawer(model, data, meta, drawer):
    """Only consider original occupants still inside this moving open drawer.

    Bounds use the interior walls of yam_multi_drawer_search_scene.xml in the
    moving link frame. Never transfer the initial inventory or target flags.
    """
    joints = dict(zip(meta["active_drawers"], meta["drawer_joints"], strict=True))
    joint = joints[drawer]
    q = float(data.joint(joint).qpos[0])
    require(q >= OPEN, "Cannot inspect a closed drawer")
    link = data.body(int(model.jnt_bodyid[model.joint(joint).id]))
    height = {"top": .290, "middle": .198, "bottom": .103}[drawer.split("_")[-1]]
    inside, witnesses = [], {}
    for item in meta["drawer_objects"][drawer]:
        obj = data.body(item["body"])
        x, y, z = link.xmat.reshape(3, 3).T @ (obj.xpos - link.xpos)
        if abs(x) <= .107 and -.097 <= y <= .100 and abs(z - height) <= .041:
            inside.append(item["label"])
            hit = visible_pixel(model, data, obj.id)
            if hit:
                witnesses[item["label"]] = hit
    return dict(drawer=drawer, location=locations(meta)[drawer], q=q,
                inside=sorted(inside), witnesses=witnesses)


def facts(observations):
    """Reduce to one line per opened location. No inference from missing labels."""
    found = {}
    for row in observations:
        if row["q"] < OPEN or not math.isfinite(row["q"]):
            raise ValueError("Closed drawer in discovery evidence")
        labels = found.setdefault(row["location"], set())
        for label, proof in row["witnesses"].items():
            require(label in row["inside"] and proof["camera"] in CAMS, "Unwitnessed object")
            labels.add(label)
    return {where: sorted(labels) for where, labels in sorted(found.items())}


def note(discovered):
    if not discovered:
        return ""
    lines = ["Previous search observations:"]
    for where, labels in sorted(discovered.items()):
        text = " Saw " + ", ".join(labels) + "." if labels else ""
        lines.append(f"Opened the {where}.{text}")
    return "\n".join(lines) + "\nCurrent instruction: "


def mismatched(pool, seed, discovered, cabinets):
    """Match visible cabinet count, opening count and approximate text size.

    Only independent physical probes are candidates. Do not inspect the current
    scene's latent inventory, targets or success to pick a negative.
    """
    original = note(discovered)
    candidates = []
    for source in pool:
        other = source["seed"]
        if other not in DONORS or other == seed or source["cabinets"] != cabinets:
            continue
        available = facts(source["observations"])
        for keys in combinations(available, len(discovered)):
            alternative = note({k: available[k] for k in keys})
            if alternative != original:
                cost = (abs(len(alternative.split()) - len(original.split())),
                        abs(len(alternative) - len(original)), other, keys)
                candidates.append((cost, alternative))
    if not candidates:
        raise ValueError("No independent, distinct, count-matched control")
    cost, text = min(candidates)
    return dict(text=text, source_seed=cost[2], locations=list(cost[3]), source="donors.json")


def forced_open(env, seed, drawer):
    """CPU donor only. Each handle is pulled from a separate exact reset."""
    import mujoco

    env.forget_arm_state()
    env.reset(seed=seed, randomize=True)
    meta = env._last_randomization.metadata
    joint = dict(zip(meta["active_drawers"], meta["drawer_joints"], strict=True))[drawer]
    rail = env.data.joint(joint)
    hold = env.get_state().copy()
    require(rail.qpos[0] < REARM, "Donor not closed at reset")
    for i in range(750):
        if i >= 50:
            rail.qfrc_applied[0] = np.clip(65 * (.20 - rail.qpos[0]) - 10 * rail.qvel[0], -3, 3)
        env.step(hold, render_obs=False)
    rail.qfrc_applied[0] = 0
    mujoco.mj_forward(env.model, env.data)
    return inspect_drawer(env.model, env.data, meta, drawer)


def prepare_pool():
    import abc_sim

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Prepare donors on CPU only")
    env = abc_sim.make_env(task=TASK, render_cameras=False, chunk_dim=1, control_decimation=1)
    pool = []
    try:
        for seed in DONORS:
            env.forget_arm_state()
            env.reset(seed=seed, randomize=True)
            meta = env._last_randomization.metadata
            rows = [forced_open(env, seed, d) for d in meta["active_drawers"]]
            pool.append(dict(seed=seed, cabinets=len(meta["active_stack_ids"]), observations=rows))
            native.log("CPU donor", seed, facts(rows))
    finally:
        env.close()
    native.write(POOL, dict(task=TASK, method="isolated physical rail pulls, 50 hold + 700 PD steps",
                            threshold_m=OPEN, sources=pool))


def target_metrics(targets, trace):
    """Count opening events while each target is active, strictly before success
    in locating its assigned drawer. Never reached and right-censored differ.
    """
    results = []
    for index, target in enumerate(targets):
        drawer = target["drawer"]
        active_at = 0 if not index else next(
            (t["chunk"] for t in trace if t["targets_delivered"] >= index), None)
        delivered = next((t["chunk"] for t in trace if t["targets_delivered"] > index), None)
        preopen = bool(active_at and trace[active_at-1]["q"][drawer] >= OPEN)
        correct = active_at if preopen else None
        wrong = None if active_at is None else 0
        if active_at is not None:
            for t in trace[active_at:delivered]:
                if correct is not None:
                    break
                # The drawer can be latched across a target change, dip into
                # the hysteresis band and return to OPEN without a new event.
                if t["q"][drawer] >= OPEN:
                    correct = t["chunk"]
                    break
                wrong += len(t["opened"])
        results.append(dict(target_index=index, label=target["label"], drawer=drawer,
                            activated_after_chunk=active_at, delivery_chunk=delivered,
                            already_open=preopen, first_correct_open_chunk=correct,
                            wrong_drawer_opens_before_correct=wrong,
                            censored=active_at is not None and correct is None))
    return results


async def policy_episode(ora, wire, request):
    """Native user slot before first Think. Only projected observations cross IPC."""
    tok = ora.backend.policy.tokenizer
    prefix = request["prefix"]
    ids = tok.encode(prefix, add_special_tokens=False) if prefix else []
    require(len(ids) <= 260 and not set(ids).intersection(tok.all_special_ids), "Invalid fact text")
    ora.native.SIM = SIM
    opened = await ora.open_motor(request["prompt"], prefix, "user")
    ora.backend.adaptive_action_temperature = False
    hf = ora.stream.session
    try:
        while request is not None:
            begin = len(hf.trace)
            frame = request["frame"]
            try:
                if request["update"]:
                    await ora.relay(request["update"], frame)
                answer = await ora.step(**frame)
                actions, tokens, limit = answer["actions"], answer["token_ids"], False
            except RuntimeError as exc:
                if "context budget exhausted" not in str(exc):
                    raise
                actions, tokens, limit = None, [], True
            wire.send(dict(actions=actions, fsq=tokens, limit=limit, turns=hf.trace[begin:]))
            request = receive(wire, TIMEOUT)
    finally:
        ended = await ora.close_episode()
    require(opened["fresh"] and ended["released"], "Policy reset failed")
    return dict(reset=True, prefix_tokens=len(ids), peak_gib=ended["peak_allocated_gib"],
                token_counts=ended["tokens"])


async def policy(fd):
    from ..icl.cot_injector import FrozenOra

    ora = FrozenOra(native.MODEL)
    try:
        with Connection(fd) as wire:
            wire.send("ready")
            while request := wire.recv():
                wire.send(await policy_episode(ora, wire, request))
                ora.native.torch.cuda.empty_cache()
    finally:
        ora.shutdown()


@contextmanager
def policy_worker():
    parent, child = Pipe()
    proc = subprocess.Popen([native.NATIVE, "-Bu", "-m", MODULE, "_policy", str(child.fileno())],
                            pass_fds=(child.fileno(),))
    child.close()
    try:
        require(receive(parent, 1800) == "ready", "Policy load failed")
        yield parent
        parent.send(None)
    finally:
        parent.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=30)
    require(proc.returncode == 0, "Policy exited unexpectedly")


def remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Official 14400 s attempt deadline")
    return seconds


def save_frame(archive, key, frame):
    for camera, jpeg in zip(CAMS, frame["images"], strict=True):
        archive.writestr(f"{key}/{camera}.jpg", jpeg)
    return dict(key=key, state=frame["state"])


def end_snapshot(station, job, start):
    """Capture under the station physics lock, before the next integration step.

    Never render or wait under the lock. The station rotates eight snapshots.
    Consume this one as soon as its successor starts (at most two jobs in flight).
    """
    from concurrent.futures import Future

    result = Future()

    def completed(done):
        try:
            metric = done.result()
            result.set_result((station._copy(), metric, monotonic() - start))
        except Exception as exc:
            result.set_exception(exc)

    job.done.add_done_callback(completed)
    return result


class Telemetry:
    def __init__(self, station, jpeg, archive, meta):
        self.station, self.jpeg, self.archive = station, jpeg, archive
        self.meta = meta
        self.t0 = float(station.env.data.time)
        self.live = station.env.prompt
        self.latched = set()
        self.trace, self.inspections, self.updates, self.events = [], [], [], []
        self.seen = set()

    def record(self, snapshot, metric, wall_s):
        data, model, prompt = snapshot[0], snapshot[4], snapshot[5]
        i = len(self.trace) + 1
        q = rails(self.meta, data)
        opened = crossings(q, self.latched)
        count = int(metric["completed_target_count"])
        before = self.trace[-1]["targets_delivered"] if self.trace else 0
        require(before <= count <= len(self.meta["target_sequence"]), "Invalid delivery count")
        deliveries = list(range(before, count))
        changes = prompt != self.live
        if changes:
            self.updates.append(dict(chunk=i, previous=self.live, prompt=prompt))
            self.live = prompt
        # Recheck while a drawer is open. A label can become visible later
        # than the first crossing. No label is inferred from initial assignment.
        candidates = [d for d, value in q.items() if value >= OPEN and
                      (d in opened or any((d, x["label"]) not in self.seen
                                          for x in self.meta["drawer_objects"][d]))]
        if candidates:
            import mujoco
            mujoco.mj_forward(model, data)
        discoveries = []
        for drawer in candidates:
            observation = inspect_drawer(model, data, self.meta, drawer)
            labels = {(drawer, label) for label in observation["witnesses"]}
            if drawer in opened or labels - self.seen:
                discoveries.append(dict(chunk=i, **observation))
                self.seen.update(labels)
        self.inspections.extend(discoveries)
        if opened or discoveries or deliveries or changes:
            # _observe/capture would overwrite the policy's next IK anchor.
            _, state, images = self.station.cam.submit(
                self.station._render, snapshot, self.jpeg).result(timeout=120)
            frame = native.policy_input(dict(jpegs=images, state=state))
            self.events.append(dict(chunk=i, opened=opened, discoveries=discoveries,
                                    delivered=deliveries, prompt=prompt,
                                    **save_frame(self.archive, f"event-{i:04}", frame)))
        row = dict(chunk=i, q=q, opened=opened, targets_delivered=count,
                   success=bool(metric["success"]), wall_s=wall_s,
                   physical_s=float(data.time) - self.t0, prompt=prompt)
        self.trace.append(row)
        return row


def decide(frame, update, *, prompt=None, prefix=""):
    """Allowlist for the station-to-policy boundary. No task metadata, seed or scoring."""
    request = dict(frame=native.policy_input(frame), update=update)
    if prompt is not None:
        request.update(prompt=prompt, prefix=prefix)
    return request


def attempt(world, wire, seed, tag, memory, first, folder, sha):
    """Keep native lockstep lookahead. Scores and event frames use chunk END,
    policy inputs use the preceding chunk START, exactly as in the suite.
    """
    from zipfile import ZipFile

    a, suite = world.station, world.suite
    start = monotonic()
    deadline = start + TIMEOUT
    native.log("start", TASK, seed, tag)
    info = a.reset(seed, TASK)
    cap = a.capture(jpeg=world.jpeg)
    initial = native.policy_input(cap)
    identity = signature(initial, a.env)
    if first is not None:
        verify_reset(first["initial"], identity)
    meta = a.env._last_randomization.metadata
    require(max(rails(meta, a.env.data).values()) < REARM, "Expected closed drawers")
    prompt = suite.resolve_prompt(TASK, info["prompt"], suite.cfg.get("prompt_overrides", {}).get(TASK))
    live, update, frame = cap.get("prompt") or info["prompt"], None, initial
    pending = None
    reason = "chunk_budget"
    relays = []
    digest = hashlib.sha256()
    folder.mkdir(parents=True, exist_ok=True)
    native.write(folder / "initial.json", identity)
    with ZipFile(folder / "frames.zip", "w") as archive, (folder / "trajectory.jsonl").open("w") as stream:
        telemetry = Telemetry(a, world.jpeg, archive, meta)

        def finish_chunk(previous):
            obs, future = previous
            row = telemetry.record(*future.result(timeout=remaining(deadline)))
            require(obs["index"] == row["chunk"], "Misaligned observation and chunk")
            stream.write(json.dumps(dict(**obs, end=row), allow_nan=False) + "\n")
            stream.flush()
            if row["chunk"] % 100 == 0:
                native.log(seed, tag, row["chunk"], "delivered", row["targets_delivered"],
                           "opened", len(telemetry.inspections))

        wire.send(decide(initial, None, prompt=prompt, prefix=memory["text"]))
        for i in range(1, BUDGET + 1):
            reply = receive(wire, remaining(deadline))
            observation = dict(index=i, update=update, **reply,
                               **save_frame(archive, f"input-{i:04}", frame))
            digest.update(json.dumps([update, reply], sort_keys=True, allow_nan=False).encode())
            if reply["actions"] is None:
                reason = "token_limit" if reply["limit"] else "task_done"
                a.drain()
                native.write(folder / "terminal_turn.json", observation)
                break
            job = a.submit(reply["actions"], speed=1., lookahead=i < BUDGET)
            current = observation, end_snapshot(a, job, start)
            if i < BUDGET:
                cap = a.capture_started(job, world.jpeg).result(timeout=remaining(deadline))
                new = cap.get("prompt") or live
                update = new if new != live else None
                if update:
                    relays.append(dict(before_policy_chunk=i+1, prompt=update))
                live, frame = new, native.policy_input(cap)
                wire.send(decide(frame, update))
            # In lockstep the previous chunk may require this successor's
            # first knot to finish. Do not wait for the current job here.
            if pending:
                finish_chunk(pending)
            pending = current
        if pending:
            finish_chunk(pending)
        wire.send(None)
        policy_stats = receive(wire, remaining(deadline))
        final = save_frame(archive, "final", native.policy_input(a.capture(jpeg=world.jpeg)))
    trace = telemetry.trace
    require(len(trace) == (BUDGET if reason == "chunk_budget" else i-1), "Missing physical chunks")
    scores = native.completion(trace, reason == "token_limit")
    if not trace and reason == "task_done":
        scores["final_success"] = bool(cap["metrics"]["success"])
    result = dict(sha=sha, seed=seed, attempt=tag, initial=identity, prompt=prompt, memory=memory,
                  total_chunks=len(trace), stop_reason=reason, wall_s=monotonic()-start,
                  targets_delivered=trace[-1]["targets_delivered"] if trace else 0,
                  total_targets=len(meta["target_sequence"]), cabinets=len(meta["active_stack_ids"]),
                  targets=target_metrics(meta["target_sequence"], trace),
                  instruction_updates=telemetry.updates, policy_relays=relays,
                  milestones=telemetry.events, final_frame=final,
                  opened_drawers=sorted({d for row in trace for d in row["opened"]}),
                  discovered=facts(telemetry.inspections), replay_sha256=digest.hexdigest(),
                  **scores, **policy_stats)
    native.log("done", seed, tag, reason, len(trace), "opened", len(result["opened_drawers"]),
               "delivered", result["targets_delivered"], "success", result["final_success"])
    native.write(folder / "result.json", result)
    return result


def paired_effect(left, right):
    """Report informative missingness alongside matched-target search costs."""
    targets = []
    for a, b in zip(left["targets"], right["targets"], strict=True):
        require(a["label"] == b["label"] and a["drawer"] == b["drawer"], "Target mismatch")
        both = all(t["first_correct_open_chunk"] is not None for t in (a, b))
        targets.append(dict(target_index=a["target_index"], both_found=both,
                            wrong_opens_saved=(b["wrong_drawer_opens_before_correct"]
                                               - a["wrong_drawer_opens_before_correct"]) if both else None))
    return dict(targets=targets, delivery_delta=left["targets_delivered"] - right["targets_delivered"],
                success_delta=int(left["final_success"]) - int(right["final_success"]))


def trial(world, wire, seed, sha, donors):
    require(seed in SEEDS, "Outside drawer pilot")
    folder = ROOT / f"seed-{seed}"
    result = dict(seed=seed, sha=sha, task_id=TASK, checkpoint=native.MODEL.name,
                  decoding="deterministic", sim=SIM, budget=BUDGET, timeout_s=TIMEOUT,
                  abc=world.suite.cfg["abc_rigor"], open_m=OPEN, close_m=REARM)

    def run(tag, memory, first=None):
        path = folder / tag / "result.json"
        if path.exists():
            row = native.read(path)
            require(row["seed"] == seed and row["attempt"] == tag and row["reset"]
                    and row["memory"] == memory and row["sha"] == sha, "Invalid partial attempt")
            if first is not None:
                verify_reset(first["initial"], row["initial"])
        else:
            row = attempt(world, wire, seed, tag, memory, first, folder / tag, sha)
        result[tag] = row
        return row

    first = run(FIRST, dict(text=""))
    result["eligible"] = not first["final_success"] and bool(first["opened_drawers"])
    if result["eligible"]:
        discovered = first["discovered"]
        require(len(discovered) == len(first["opened_drawers"]), "Missing discovery records")
        wrong = mismatched(donors, seed, discovered, first["cabinets"])
        empty = run(EMPTY, dict(text=""), first)
        result["empty_reproduction"] = dict(
            same_turns_and_actions=first["replay_sha256"] == empty["replay_sha256"],
            same_outcome=all(first[k] == empty[k] for k in
                             ("targets", "total_chunks", "stop_reason", "final_success")))
        true = run(FACT, dict(text=note(discovered), source_seed=seed, source=FIRST), first)
        other = run(MISMATCH, wrong, first)
        result["discovered_vs_empty"] = paired_effect(true, empty)
        result["discovered_vs_mismatched"] = paired_effect(true, other)
    result["reset"] = True
    native.write(folder.with_suffix(".json"), result)
    native.log("committed", seed, "eligible", result["eligible"], result.get("empty_reproduction"))


def lane(fd, sha):
    donors = native.read(POOL)["sources"]
    with Connection(fd) as ctl, policy_worker() as wire:
        # Private process. Initialize only this task and serialize cold background writes.
        native.CHECK = (TASK,)
        with (ROOT / "station-init.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            world = native.Station()
        try:
            require(world.suite.budget(TASK) == BUDGET and world.suite.cfg["trial_timeout_seconds"] == TIMEOUT,
                    "Unexpected abc_crank trial limits")
            while (seed := ctl.recv()) is not None:
                trial(world, wire, seed, sha, donors)
                ctl.send(seed)
        finally:
            world.station.close()


def remaining_seeds(root):
    queue = []
    for seed in SEEDS:
        path = root / f"seed-{seed}.json"
        if path.exists():
            row = native.read(path)
            if row.get("reset") is True:
                require(row["task_id"] == TASK and row["seed"] == seed, "Incorrect seed result")
                continue
        queue.append(seed)
    return queue


def run():
    from multiprocessing.connection import wait

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "6"
            and os.environ.get("MUJOCO_EGL_DEVICE_ID") == "6", "Use run_card.py 6")
    bank = native.read(POOL)
    require(bank["task"] == TASK and bank["threshold_m"] == OPEN
            and tuple(x["seed"] for x in bank["sources"]) == DONORS, "Prepare CPU donor pool first")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=native.REPO, text=True).strip()
    queue = deque(remaining_seeds(ROOT))
    native.log("multi_drawer_search", sha, "remaining", list(queue), "lanes", min(2, len(queue)))
    env = dict(os.environ, ORA_RUNTIME=str(native.R), ORA_REPO=str(native.REPO),
               PYTHONPATH=f"{native.SIM}/layout:{native.SIM}/abc-rigor:{native.REPO}",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               ABC_PREFETCH="0", ABC_MJB_CACHE="0", ABC_SIM_CACHE_DIR=str(ROOT / "cache"),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    workers, active = [], {}
    try:
        for _ in range(min(2, len(queue))):
            parent, child = Pipe()
            workers.append(subprocess.Popen([native.STATION, "-Bu", "-m", MODULE, "_lane",
                                             str(child.fileno()), sha], pass_fds=(child.fileno(),), env=env))
            child.close()
            active[parent] = queue.popleft()
            parent.send(active[parent])
        while active:
            for ctl in wait(active):
                require(ctl.recv() == active[ctl], "Unexpected lane reply")
                if queue:
                    active[ctl] = queue.popleft()
                    ctl.send(active[ctl])
                else:
                    ctl.send(None)
                    ctl.close()
                    del active[ctl]
    finally:
        for ctl in active:
            ctl.close()
        codes = [p.wait() for p in workers]
    require(not any(codes), f"Lane failures {codes}")
    completed = [native.read(ROOT / f"seed-{s}.json") for s in SEEDS]
    paired = [r for r in completed if r["eligible"]]
    summary = dict(n=len(completed), eligible=len(paired),
                   attempt1_wins=sum(r[FIRST]["final_success"] for r in completed),
                   empty_mismatches=[r["seed"] for r in paired if not all(r["empty_reproduction"].values())])
    for arm in (EMPTY, FACT, MISMATCH):
        summary[arm] = dict(recovered=sum(r[arm]["final_success"] for r in paired),
                            targets_delivered=sum(r[arm]["targets_delivered"] for r in paired))
    for ref in ("discovered_vs_empty", "discovered_vs_mismatched"):
        pairs = [t for r in paired for t in r[ref]["targets"] if t["both_found"]]
        summary[ref] = dict(both_found=len(pairs), wrong_opens_saved=sum(t["wrong_opens_saved"] for t in pairs),
                            delivery_delta=sum(r[ref]["delivery_delta"] for r in paired),
                            success_delta=sum(r[ref]["success_delta"] for r in paired))
    native.write(ROOT / "summary.json", summary)
    native.log("complete", summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prepare-pool")
    modes.add_parser("run")
    for mode in ("_lane", "_policy"):
        p = modes.add_parser(mode)
        p.add_argument("fd", type=int)
        if mode == "_lane":
            p.add_argument("sha")
    args = parser.parse_args(argv)
    if args.mode == "prepare-pool":
        prepare_pool()
    elif args.mode == "run":
        run()
    elif args.mode == "_lane":
        lane(args.fd, args.sha)
    else:
        asyncio.run(policy(args.fd))


if __name__ == "__main__":
    main()
