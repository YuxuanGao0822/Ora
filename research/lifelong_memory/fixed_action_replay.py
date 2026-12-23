"""Replay a frozen 500 Hz command tape, independently of policy inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from foxglove_schemas_protobuf.JointStates_pb2 import JointStates
from mcap.reader import make_reader

from ora.playground.stations.abc_da import DaAbcStation, canonical
from .environments.diagnostics import Diagnostics
from .environments.physics_randomization import TASK, REQUEST, FingerBottle


def read_commands(path):
    """Join arm and jaw commands on the original station tick timestamp."""
    arms, jaws = {}, {}
    with path.open("rb") as f:
        for _, ch, msg in make_reader(f).iter_messages(topics=["/action_intp", "/motor"]):
            if ch.topic == "/action_intp":
                js = JointStates.FromString(msg.data)
                arms[msg.log_time] = [j.position for j in js.joints]
            else:
                row = json.loads(msg.data)
                jaws[msg.log_time] = row["sim_time_s"], row["gripper"]["action_intp"]
    if arms.keys() != jaws.keys():
        raise ValueError("Unpaired arm and gripper ticks")
    keys = sorted(arms)
    q = np.empty((len(keys), 14))
    q[:, [6, 13]] = [jaws[k][1] for k in keys]
    q[:, [*range(6), *range(7, 13)]] = [arms[k] for k in keys]
    return np.array([jaws[k][0] for k in keys]), q


def make_env(seed):
    env = DaAbcStation._make_env(TASK, "abc_crank", seed)
    env.forget_arm_state()
    env.reset(seed=seed, randomize=True, options={"randomization": REQUEST})
    return env


def replay(seed, commands, friction, out, rebuild_only=False):
    env = make_env(seed)
    try:
        intervention = FingerBottle(env, friction, rebuild_only=rebuild_only)
        diag = Diagnostics(env.model, env.data)
        qvel = [env.data.qvel.copy()]
        for q in commands:
            env._step_single(env._as_single_action(canonical(q)))
            diag.sample(env.model, env.data)
            qvel.append(env.data.qvel.copy())
        final = env.evaluate_task().to_info(squeeze=True)
        report = diag.save(out, final)
        contacts = intervention.save(out)
        np.savez_compressed(out / "trajectory.npz", qpos=diag.qpos, qvel=qvel, command=commands)
        return dict(seed=seed, friction=friction, ticks=report["ticks"], success=bool(final["success"]),
                    in_bin=int(final["num_bottles_in_bin"]), bottles=report["bottles"],
                    target_contacts=contacts["target_contacts"], changed_contacts=contacts["changed_contacts"],
                    termination="end_of_tape")
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Original successful four-bottle MCAP")
    p.add_argument("out", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--friction", type=float)
    mode.add_argument("--rebuild-only", action="store_true")
    p.add_argument("--ticks", type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    task = json.loads(a.source.with_suffix(".json").read_text())
    if task["task"] != TASK or task["metrics"]["num_active_bottles"] != 4 or not task["success"]:
        raise ValueError("Expected a successful four-bottle episode")
    times, q = read_commands(a.source)
    np.testing.assert_allclose(times, (np.arange(len(times)) + 1) * .002, atol=1e-9, rtol=0)
    report = replay(task["seed"], q[:a.ticks], a.friction, a.out, a.rebuild_only)
    report["source"] = str(a.source)
    # The native recorder saves a subset of qpos. Validate the unmodified tape
    # at those exact simulation ticks before attributing any treatment effects.
    with np.load(a.source.with_suffix(".simstate.npz")) as original, np.load(a.out / "trajectory.npz") as actual:
        idx = np.rint(original["time"] / .002).astype(int)
        keep = idx <= report["ticks"]
        err = abs(actual["qpos"][idx[keep]] - original["qpos"][keep])
        report.update(original_samples=int(sum(keep)), max_abs_qpos_vs_original=float(err.max()),
                      first_sample_error=float(err[0].max()))
    (a.out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(a.out.name, report["in_bin"], report["max_abs_qpos_vs_original"],
          [(b["name"], b["stable_lift"], b["slip"], b["drop"], round(b["drift_m"],4))
           for b in report["bottles"]])


if __name__ == "__main__":
    main()
