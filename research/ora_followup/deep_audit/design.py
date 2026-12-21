"""Fixed design. The selector never accesses seeds 5..9 or the factorial effects."""
from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent / "probes"), str(HERE.parent / "probes_c")])
import audit
from audit import ROT, MIR, ROD, OFFSET, BAG, DISH, RT, REVISION, read, sha

ROOT = RT / "followup-03-deep-audit"
META = ROOT / "control"
MUG, TRAY = "hang_mug_on_mug_rack", "ball_tray_balancing"
V1 = (ROT, MIR, OFFSET, ROD)
ABC = (DISH, MUG, TRAY)
RESET = (ROT, MIR, ROD, BAG)
PRIV = {"prefill","macro","semantic","shifted","discrete","micro","combined","pregrasp","reset_diag"}
ARMS = PRIV | {"base","reset","zero"}
CONTROL = {"zero","micro","combined","pregrasp"}
REFERENCE = "0b57d290791c2a282b1e75138edd15054839478a"
REVIEW = "0ca494dc9962bf4ea02a71d79951deaef71a8e0be93d7014d59cc2faf5adc27b"
BASE = [("base", t, i) for i in range(10) for t in (*V1, *ABC)]
SUPPLEMENT = [("base", BAG, i) for i in range(5,10)]
ZERO = [("zero", t, 0) for t in V1]
CHOICE = [("prefill", ROT, i) for i in range(5)]
ABLATE = [*CHOICE, *((a,t,i) for i in range(5) for t in (MIR,OFFSET) for a in ("semantic","shifted"))]
FACTOR = [(a,t,i) for i in range(10) for t in V1 for a in ("macro","micro","combined")]
PREGRASP = [("pregrasp", ROD, i) for i in range(5)]
DISCRETE = [("discrete",t,i) for i in range(10) for t in (ROD,BAG)]
FRESH = [(a,t,i) for i in range(10) for t in RESET for a in ("reset","reset_diag")]
ALL = BASE + SUPPLEMENT + ZERO + ABLATE + FACTOR + PREGRASP + FRESH + DISCRETE
assert len(set(ALL)) == len(ALL) == 329
FIRST = [("base",t,0) for t in (ROD, DISH, MUG, TRAY, MIR)]
LOCK = ROOT / "interface.json"
RULE = ("Rotate 0-4 only. Prefer the route with more target-cell hits (terminal centre in the correct "
        "cell), then lower median scene mean XY, then more exact target mentions in generated output. "
        "Tie: user. Never count externally authored points as generated.")
SPLITS = {"exploratory": list(range(5)), "held_out": list(range(5,10)), "all": list(range(10))}


def suite(t):
    return "abc_crank" if t in ABC else "v1"


def key(j):
    return "-".join(map(str,j))


def mark(j):
    return META / (key(j)+".json")


def old(arm,t,i):
    return audit.ROOT / arm / suite(t) / t / f"seed-{i:03d}"


def path(j):
    if j[0] == "base" and j[1] == BAG and j[2] < 5:
        return old(*j)
    return Path(read(mark(j))["path"])


def prior(j):
    p = old(*j)
    m = read(audit.ROOT / "control" / (key(j)+".json"))
    assert m["commit"] == REFERENCE and sha(p/"summary.json") == m["summary_sha256"]
    assert m["trace_sha256"] == sha(p/"episode_trace.jsonl")
    return p


def verify_host():
    import lane
    import subprocess
    assert ROOT.resolve(strict=True) == ROOT
    lane.ROOT, lane.META, lane.HERE = ROOT, META, HERE
    fd = lane.verify()
    assert sha(audit.ROOT / "audit-reviewed-1797801367/pairs.json") == REVIEW
    subprocess.run(["git","-C",lane.REPO,"diff","--quiet",REFERENCE,"--","ora","serving",
                    "research/ora_followup/probes","research/ora_sim","research/ora_baseline"],check=True)
    assert os.environ["PROBE_SHA"] == lane.COMMIT
    return fd
