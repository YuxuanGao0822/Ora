"""Episode-local bridge. Neither the bank nor policy is given simulator settings."""
import json
from time import perf_counter

import numpy as np

from .bank import MOTOR, retrieve, update
from .steering import Guide, project
from ..data.context import describe
from ..data.experience_recorder import record
from ..policy import policy_input


def raw_block(path, task, observation, command):
    text = json.dumps(dict(fsq=command["token_ids"], actions=np.round(command["actions"], 5).tolist()),
                      separators=(",", ":"))
    np.savez(path, task=task, text=text, state=observation["state"],
             **{f"jpeg{i}": np.frombuffer(b, np.uint8) for i, b in enumerate(observation["images"])})


def load_block(path):
    with np.load(path) as data:
        return dict(images=[data[f"jpeg{i}"].tobytes() for i in range(3)], state=data["state"].tolist(),
                    task=str(data["task"]), text=str(data["text"]))


class MemoryEpisode:
    def __init__(self, arm, external, directory, capture, task):
        self.arm, self.external, self.directory = arm, external, directory
        self.task = self.prompt = task
        start = perf_counter()
        self.context = describe(**policy_input(capture))
        hits = retrieve(arm, external, self.context)
        self.history = self.guide = None
        if hits and arm == "B2":
            self.history = load_block(directory.parents[1] / hits[0]["raw"])
        if hits and arm == "B3":
            prefix = ("Prior attempts in other scenes. Grasp locations are relative to the geometric "
                      "centre along the axis toward the cap. Use the current images to judge relevance.\n")
            self.prompt = prefix + "\n".join(h["text"] for h in hits) + "\nCurrent task: " + task
        if hits and arm in MOTOR:
            self.guide = Guide(hits)
        self.stats = dict(hit_gates=[x["gate"] for x in hits] if arm in MOTOR else [],
                          retrieved=len(hits), retrieval_ms=1000*(perf_counter()-start),
                          projection="object-to-world for retrieved goals only" if self.guide else "none",
                          context_features="RGB and measured proprioception", projected_turns=0, guided=0)

    def goal(self, env):
        if self.guide is None:
            return None
        # Snapshot aligned to the observation, never the live state during concurrent playback.
        tick = env.observation_tick
        q = env.diag.qpos[tick]
        poses = q[env.diag.addrs[:, None] + np.arange(7)]
        targets = project(self.guide.memories, poses, env.profile.centers, env.profile.axes)
        self.stats["projected_turns"] += 1
        return self.guide.goal(env.capture["state"], targets)

    def observe(self, index, observation, command):
        if self.arm == "B2" and index in (0, 11):
            # Fixed time index, unrelated to the contents or success of the episode.
            raw_block(self.directory / "raw.npz", self.task, observation, command)
        if command.get("candidates"):
            self.stats["guided"] += 1

    def finish(self, episode_id, success):
        start = perf_counter()
        with np.load(self.directory / "oracle/frames.npz") as f:
            rows = record(self.directory, episode_id, success, f["centers"], f["axes"], self.context)
        raw = self.directory / "raw.npz"
        if self.arm == "B2" and not raw.exists():
            state, revisions = self.external, []
        else:
            state, revisions = update(self.arm, self.external, self.context, rows, success,
                                      str(raw.relative_to(self.directory.parents[1])))
        self.stats.update(update_ms=1000*(perf_counter()-start), segments=len(rows), revisions=revisions,
                          stored=len(state.get("bank", state.get("archive", []))))
        (self.directory / "memory.json").write_text(json.dumps(self.stats, allow_nan=False, indent=2))
        return state
