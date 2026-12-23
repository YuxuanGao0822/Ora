"""ABC lockstep on a private pipe. Only the terminal RPC returns scores."""
from __future__ import annotations

from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys
import traceback


RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
SIM = RT / "sim-v1"
SCRIPT = Path(__file__).resolve()


class Station:
    """Both suites use the same abc_crank hardware and can share a worker."""

    def __init__(self, suite: str, work: Path):
        if suite not in ("v1", "abc_crank"):
            raise ValueError(suite)
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        lock = RT / f"followup-01/job-{gpu}.lock"
        fd = next(int(p.name) for p in Path("/proc/self/fd").iterdir() if p.resolve() == lock)
        self.conn, child = Pipe()
        argv = [SIM / "station/bin/python", "-IBu", SCRIPT, str(child.fileno())]
        with child, (work / "station.log").open("a") as log:
            self.proc = subprocess.Popen(argv, cwd=work, pass_fds=(fd, child.fileno()),
                                         stdout=log, stderr=subprocess.STDOUT)
        try:
            self._reply()
        except BaseException:
            self.close()
            raise

    def _reply(self):
        ok, result = self.conn.recv()
        if not ok:
            raise RuntimeError(result)
        return result

    def _rpc(self, op, *args):
        self.conn.send((op, args))
        return self._reply()

    def reset(self, seed, task):
        return self._rpc("reset", seed, task)

    def step(self, actions, last=False):
        return self._rpc("step", actions, last)

    def score(self):
        """Finish pending motion, including early policy termination."""
        return self._rpc("score")

    def close(self):
        self.conn.close()
        self.proc.wait()


def _world():
    os.environ.update(ABC_PREFETCH="0", ABC_MJB_CACHE="0", MUJOCO_GL="egl")
    os.environ.setdefault("ABC_SIM_CACHE_DIR", str(SIM / "cache"))
    sys.path[:0] = [str(SIM / "layout"), str(SCRIPT.parents[1] / "agentic_probe")]
    from station10 import _station

    # Use station10's private physical driver without the old study's disk
    # and wall-clock watchdog, oracle RPC, integration snapshots or live scores.
    _station._room = lambda: None

    class World(_station._World):
        def reset(self, seed, task):
            self.a.reset(seed, task)
            self.a.clock = 1024.0  # same playback origin as station10
            self.e = self.a.env
            self.actions, self.anchors, self.identities = [], [], []
            self.job, self.ended = None, False
            self.results = []
            return self.a.prompt, *self._observe(None)

        def _observe(self, snap):
            cap = self.a.capture(snap, jpeg=self.jpeg)
            return tuple(cap["jpegs"]), cap["state"]

        def step(self, actions, last):
            snap = self._submit(actions, last)
            self.results.append(self.job.done)
            return self._observe(snap)

        def score(self):
            if self.job is not None and not self.ended:
                self.a.drain()
                self._advance(True)
            self.ended = True
            hits = [i for i, future in enumerate(self.results, 1) if future.result().get("success")]
            return dict(success=bool(self.a.metrics.get("success")), success_chunks=hits)

    return World()


def _serve(conn):
    world = None
    try:
        world = _world()
        commands = {"reset": world.reset, "step": world.step, "score": world.score}
        conn.send((True, None))
        while True:
            try:
                op, args = conn.recv()
            except EOFError:
                return
            conn.send((True, commands[op](*args)))
    except Exception:
        conn.send((False, traceback.format_exc()))
    finally:
        if world is not None:
            world.a.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        _serve(pipe)
