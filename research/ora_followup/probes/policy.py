"""Amax-only, one private HF service per locked ABC worker.

Intervene *before* the streaming actor sees BackendTaskDoneEvent. No changes
to station packets, the playback clock, client, sampler, or weight loading.
The latest available three views are the initial capture or start of chunk
k, *not* its eventual end. The end may depend on the next planned FOH knot.
"""
from contextlib import aclosing
import copy
import json
import math
import os
from pathlib import Path
import re
import time

import torch
from transformers.cache_utils import LinearAttentionLayer
from hf_session import HFSession
from ora.inference.streaming.backend import BackendActionResult, BackendTaskDoneEvent, StreamingAssistantPrefill
from serving.sglang.serve import canonical_groundings


DONE = 252173
NEUTRAL = "Let me carefully look at the current scene and verify the remaining steps before deciding what to do next."
RECOVER = {"force", "neutral", "oracle"}


def diagnosis(task, prompt, m, colors=None):
    """Strictly qualitative, from capture-time submetrics and task wording.

    A bar can be disconnected because of angle, gaps, grasp, or support.
    Never infer a particular angle or a specific moved object from a count.
    """
    if m["success"]:
        return "The task conditions are currently met, so I should check stability and avoid disturbing the result."
    if task.endswith(("a_rotate_90", "a_mirror_image")):
        transform = "requested" if task.endswith("rotate_90") else "mirrored"
        attrs = m.get("sampled_attributes")
        if isinstance(attrs, list) and len(attrs) == 1:
            attrs = attrs[0]
        if isinstance(attrs, dict) and "colors" in attrs:
            colors = attrs["colors"]
        over = m.get("placement_overhang_m")
        if (isinstance(colors, list) and isinstance(over, list) and len(colors) == len(over) == 3
                and all(isinstance(c, str) and re.fullmatch(r"[a-zA-Z -]{1,24}", c) for c in colors)
                and all(type(d) in (int, float) and math.isfinite(d) for d in over)):
            outside = [c for c, d in zip(colors, over) if d > 1e-9]
            if outside:
                return ("The following cubes still extend outside their assigned cells in the "
                        f"{transform} layout: {', '.join(outside)}.")
        if m["num_placed"] == 0:
            return f"No loose cube is fully placed and released in its assigned cell of the {transform} pattern yet."
        if m["num_placed"] < 3:
            return f"Some loose cubes are still not fully placed and released in their assigned cells of the {transform} pattern."
        return f"The {transform} layout appears placed but is not yet stable enough to count as complete."
    if task.endswith("c_build_target_length"):
        if not m["bars_in_lane"]:
            return "The lane is still empty, so I should place a rod along the lane starting at the green mark."
        if not m["supported"]:
            return "At least one rod is not properly supported and released, so I should check the rods before verifying connections."
        if not m["connected_mm"]:
            return "No valid chain starts at the green mark yet, so I should check alignment, contact and release there."
        if not m["endpoints_aligned"]:
            return "The rod chain has not reached both the start and the requested end of the line."
        if m["selected_mm"] != m["target_mm"]:
            return "The selected rods do not match the requested total length, so I should reconsider which rods are in the lane."
        if not m["chain_ok"]:
            return "The selected rods still do not make a valid continuous chain, so I should check their alignment and gaps."
        return "The rod chain appears aligned but the task is incomplete, so I should check release and stability."
    if task.endswith("d_knapsack"):
        capacity = re.search(r"knapsack capacity is (\d+)\b", prompt, re.I)
        if not capacity:
            raise ValueError("Cannot verify capacity from the episode's task prompt")
        if m["selected_weight"] > int(capacity.group(1)):
            return "The answer area is overweight, so I should remove excess items before checking the remaining selection."
        if m["placed_score"] < m["selected_score"]:
            return "Some selected items lack placement credit, so I should check boundary clearance and physical support."
        if m["selected_score"] < m["optimum"]:
            return "The selected items are within capacity but their total score is still below the best feasible score."
        return "The selected set looks feasible but the task is incomplete, so I should check boundaries, support and release."
    raise ValueError(f"No diagnostic rule for {task}")


class ProbeHF(HFSession):
    """Reject at most two *uncommitted* stop attempts, retaining all prior turns.

    HFSession._generate has already consumed the assistant header and possibly
    part of a text segment when it returns 'done'. Blindly appending a new
    observation there would leave an unterminated assistant turn in memory.
    If the model generated text, retain it and seal it with the standard
    im_end/newline. Replaying that entire turn would reproduce its stop
    deterministically under greedy text decoding. On a bare route stop
    remove only the uncommitted observation, then replace the route.
    Keep a bounded snapshot of recurrent layers only. The stock dynamic full
    attention layers concatenate, so cropping just this attempt restores KV.
    Keep the RNG/physical work counter advanced for every actual attempt.
    """

    can_reject = False
    force_once = False
    stop = None

    @torch.inference_mode()
    def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
        ordinary = not chat and not prefill
        if ordinary and self.force_once:
            force = self.protocol.think_token_id
            self.force_once = False
        may_reject = ordinary and self.can_reject
        before = self.resident_tokens, self.next_position
        if may_reject:
            # Never copy the full-attention cache. Its size grows with context.
            linear = []
            for i, layer in enumerate(self.cache.layers):
                if type(layer) is LinearAttentionLayer:
                    # Clone live tensor views, not the larger allocations they may share.
                    memo = {id(t): t.clone() for t in vars(layer).values() if torch.is_tensor(t)}
                    linear.append((i, copy.deepcopy(layer, memo)))
            if not linear or len(linear) + len(self._kv) != len(self.cache.layers):
                raise RuntimeError("Unexpected mixed cache layout")
        result = super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
        kind, ids, _ = result
        if kind != "done":
            return result
        if not ordinary or not ids or ids[-1] != DONE or self.protocol.done_token_id != DONE:
            raise RuntimeError("Unexpected completion route")
        self.stop = dict(token_ids=list(ids), monotonic_ns=time.monotonic_ns(), forced=force is not None,
                         resident_before=before[0], resident_after_attempt=self.resident_tokens,
                         position_before=before[1], position_after_attempt=self.next_position,
                         rejected=may_reject, rng_turn=self.turn - 1, closure_ids=[])
        if may_reject:
            if evict or self.resident_tokens <= before[0]:
                raise RuntimeError("Stop attempt has no recoverable KV span")
            if len(ids) > 1 and self.resident_tokens + 2 <= self.cfg.max_context_tokens:
                # The sampled DONE itself was never consumed by HFSession.
                # Close only the assistant's existing tokens; no prose added.
                if ids[0] != self.protocol.think_token_id:
                    raise RuntimeError("Unexpected route for in-text stop")
                closure = [self.protocol.stop_token_id, self.cfg.newline_token_id]
                for i, tok in enumerate(closure):
                    pos = torch.full((3, 1), self.next_position + i, dtype=torch.long, device=self.device)
                    self._forward(torch.tensor([tok], device=self.device), pos)
                self._commit(2, self.next_position + 2, False)
                self.tokens["engine_prompt"] += 2
                self.stop.update(closure_ids=closure, prefix_disposition="keep_model_text")
            else:
                consumed = self.resident_tokens - before[0]
                for layer in self._kv:
                    layer.crop(-consumed)
                for i, layer in linear:
                    self.cache.layers[i] = layer
                self.resident_tokens, self.next_position = before
                self.stop["prefix_disposition"] = "rewind_header" if len(ids) == 1 else "rewind_no_tail_space"
            if any(layer.get_seq_length() != self.resident_tokens for layer in self._kv):
                raise RuntimeError("Uncommitted prefix rollback failed")
            if self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
        return result


def install(stock):
    """Install only in the new, isolated policy process."""

    class ProbeSession(stock.SimulationSession):
        def __init__(self, backend, context):
            super().__init__(backend, context)
            p = backend.policy
            if p.protocol.done_token_id != DONE:
                raise ValueError("Unexpected task-done ID")
            self.session = ProbeHF(
                backend.engine, backend.session_cfg, p.protocol, None,
                (p.terminal_id, p.terminal_b_id), self.session.session_id, context.seed or 0,
            )
            self.job = j = json.loads(Path(os.environ["ORA_PROBE_ACTIVE"]).read_text())
            self.arm, self.task = j["arm"], j["task"]
            self.out = Path(j["path"])
            if not (self.out.is_dir() and self.out.resolve() == self.out and
                    self.out.is_relative_to(stock.RUNTIME / "followup-02-probes")):
                raise ValueError("Unverified probe output directory")
            if self.arm not in RECOVER | {"base", "spatial"}:
                raise ValueError("Unknown arm")
            if self.task.startswith("reasoning_pnp_") and context.seed != 10000 + j["seed"]:
                raise ValueError("Active sidecar does not match policy seed")
            self.at = math.ceil(2 * int(j["budget"]) / 5)
            self.actions = self.rejects = 0
            self.checked = False
            self.spatial = None
            if self.arm == "spatial":
                self.spatial = canonical_groundings(j["grounding"])
                if '"point_2d"' not in self.spatial and '"path_2d"' not in self.spatial:
                    raise ValueError("Missing native spatial groundings")
                self.prompt = self.prompt + "\n" + self.spatial

        def capture(self):
            # The client flushes this row before forwarding an observation.
            with (self.out / "captures.jsonl").open() as f:
                c = json.loads(next(reversed(f.readlines())))
            if c["chunk"] != self.actions or not isinstance(c["metrics"], dict):
                raise RuntimeError("Stale capture at policy decision")
            return c["metrics"]

        def note(self, obs, event, **row):
            data = dict(event=event, arm=self.arm, task=self.task, seed=self.job["seed"],
                        observation_seq=obs.observation_seq, chunk=self.actions, hf_turn=self.session.turn,
                        capture_time_ns=obs.capture_time_ns, monotonic_ns=time.monotonic_ns(),
                        resident=self.session.resident_tokens)
            data.update(row)
            with (self.out / "interventions.jsonl").open("a") as out:
                out.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")

        async def intervene(self, obs, trigger, m):
            start_ns = time.monotonic_ns()
            text = tokens = None
            if self.arm == "force":
                self.session.force_once = True
            elif self.arm in {"oracle", "neutral"}:
                text = NEUTRAL if self.arm == "neutral" else diagnosis(
                    self.task, self.prompt, m, self.job.get("colors"))
                if re.search(r"[\d{}]", text):
                    raise ValueError("Qualitative prefill contains a number or structured field")
                tokens = await self.prefill_assistant(StreamingAssistantPrefill(
                    request_id=f"{trigger}-{self.actions}-{self.rejects}", reasoning=text,
                    author=f"probe-{self.arm}", observation=obs))
            else:
                raise ValueError("No recovery in this arm")
            self.note(obs, "intervention", trigger=trigger, metrics=m, text=text, token_ids=tokens,
                      privileged=self.arm == "oracle", token_id=DONE if trigger == "done" else None,
                      rejected_stops=self.rejects, start_ns=start_ns, duration_ms=(time.monotonic_ns()-start_ns)/1e6)

        async def infer(self, observation):
            obs = observation
            if self.spatial is not None:
                extra = self.spatial
                self.spatial = None
                self.note(obs, "intervention", trigger="opening", metrics=self.capture(), text=extra,
                          token_ids=self.backend.policy.tokenizer.encode(extra, add_special_tokens=False),
                          token_id=None, privileged=True, channel="initial_prompt")
            if self.arm == "oracle" and not self.checked and not self.rejects and self.actions == self.at:
                self.checked = True
                m = self.capture()
                if not m["success"]:
                    await self.intervene(obs, "budget40", m)
                else:
                    self.note(obs, "notice", trigger="budget40", metrics=m, reason="success")
            while True:
                self.session.can_reject = self.arm in RECOVER and self.rejects < 2
                async with aclosing(super().infer(obs)) as stream:
                    async for event in stream:
                        if isinstance(event, BackendActionResult):
                            self.actions += 1
                        if not isinstance(event, BackendTaskDoneEvent):
                            yield event
                            continue
                        s = self.session.stop
                        if event.token_id != DONE or not s or s["rng_turn"] != self.session.turn - 1:
                            raise RuntimeError("Task completion without matching HF stop")
                        m = self.capture()
                        text = self.backend.policy.tokenizer.decode(s["token_ids"][:-1], skip_special_tokens=False)
                        self.note(obs, "stop_attempt", token_id=DONE, text=text, metrics=m, **s)
                        if not s["rejected"]:
                            yield event
                            return
                        # The header-only route did not commit a logical turn.
                        if not s["closure_ids"]:
                            self.turns -= 1
                        self.rejects += 1
                        break
                    else:
                        return
                await self.intervene(obs, "done", m)

    stock.SimulationSession = ProbeSession
