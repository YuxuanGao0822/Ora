"""Check the installed task and disjoint train/test resets. CPU, no renderer."""
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import sys
import time

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT/"followup-08-gdn-branch-rl"
SIM = RT/"sim-v1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"research/ora_sim"))


def check():
    assert os.geteuid() and __debug__ and sys.flags.isolated
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and Path.cwd() == RT
    assert Path(sys.prefix).resolve() == SIM/"station" and ROOT == P/"src"
    assert shutil.disk_usage(P).free >= 200 << 30
    assert time.time() < float(os.environ["PROBE_DEADLINE"])
    from layout import verify
    root, rev = verify()
    assert root == SIM/"layout" and rev["ora"] == sys.argv[1]
    config = root/"ora/playground/suites/abc_crank.json"
    suite = json.loads(config.read_bytes())
    assert suite["seeds"] == list(range(20)) and suite["num_chunks"] == 768
    task = "ball_tray_balancing"
    assert task in suite["tasks"] and "load_plates_into_dish_rack" in suite["tasks"]
    import numpy as np
    import mujoco as mj
    from abc_sim.randomization.tasks import ball_tray as rand
    from abc_sim.task_eval import ball_tray as ev
    from abc_sim.task_specs import get_task_spec
    base = SIM/"abc-rigor/abc_sim"
    assert Path(ev.__file__).resolve() == base/"task_eval/ball_tray.py"
    scene = base/"models/yam_ball_tray_balancing_scene.xml"
    m = mj.MjModel.from_xml_path(str(scene))
    d = mj.MjData(m)
    randomizer = rand.BallTrayBalancingRandomizer()
    judge = ev.BallTrayBalancingEvaluator(model=m, spec=get_task_spec(task))
    assert judge.hold_window_s == (10.,15.) and judge.max_hold_s == 18 and judge.max_lowering_s == 5
    assert judge.settle_s == 1 and judge.require_handles_at_touchdown and ev._HANDLE_GRACE_S == .1
    assert judge._dropped_local_z_threshold_m == .008 and judge._min_lift_m == .05
    assert judge.forbid_gripper_ball_contact and judge.require_ball_on_tray_when_lowered
    records, positions = [], []
    for seed in range(60):
        mj.mj_resetData(m,d)
        state = randomizer.randomize(m,d,seed)
        judge.configure_from_randomization(m,state)
        judge.reset()
        assert judge._hold_duration_s[0] == 10
        values = []
        rec = dict(seed=seed, split="test" if seed<10 else "reserved" if seed<20 else
                   "collect" if seed<44 else "train_unused")
        for name in ("ball_tray_joint","ball_tray_ball_joint"):
            pos = d.joint(name).qpos.copy()
            assert np.array_equal(pos[:3],state.object_states[name]["pos"])
            assert np.isfinite(pos).all()
            rec[name] = json.dumps(pos.tolist())
            rec[name+"_scale"] = state.scale_states[name]
            values.append(pos[:3])
        positions.append(values)
        records.append(rec)
    xyz = np.array(positions)
    sep = np.linalg.norm(xyz[:20,None] - xyz[None,20:],axis=-1)*1000
    assert sep.shape == (20,40,2) and (sep > 1.e-6).all()
    with (P/"resets.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    info = dict(revision=rev, suite_budget=suite["num_chunks"], seeds=suite["seeds"],
                training=[20,59], acquisition=[20,43], n_pairwise=len(sep.ravel())//2,
                min_cross_tray_ball_mm=sep.min((0,1)).tolist(), window=judge.hold_window_s,
                max_hold_s=judge.max_hold_s, max_lowering_s=judge.max_lowering_s,
                grace_s=ev._HANDLE_GRACE_S, settle_s=judge.settle_s, mujoco=mj.__version__,
                lift_m=judge._min_lift_m,drop_m=judge._dropped_local_z_threshold_m,
                checksums={str(p.relative_to(RT)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (scene,config,Path(ev.__file__),Path(rand.__file__),
                                     base/"task_runtime/ball_tray.py",P/"resets.csv")})
    with (P/"audit.json").open("x") as f:
        json.dump(info,f,indent=2)
    print("AUDIT",info)


if __name__ == "__main__":
    check()
