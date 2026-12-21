"""Private Amax policy process. Reuse the original BF16 service and sampler.

An internal fresh HF session does not reset the WebSocket actor, station, or
physical action count. At start(k) the newest policy observation is the one
for planning action k+1. Action k is in flight, not retrospectively scored.
"""
from contextlib import aclosing
import gc
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import weakref


PROBES = Path(__file__).resolve().parents[1] / "probes"
RESET = {"reset", "reset_diag"}
ARMS = RESET | {"base", "zero", "prefill", "semantic", "shifted", "macro",
                "micro", "combined", "pregrasp", "discrete"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, row, *, append=False):
    with path.open("a" if append else "x", encoding="utf-8") as f:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=f)


def tail(path):
    # Station flushes each line before sending the associated observation.
    with path.open("rb") as stream:
        return json.loads(next(reversed(stream.readlines())))


def match_length(encode, original, extra, reference):
    """Match the complete user string. Use declarative prose with no new task facts.

    Counts are measured after tokenization, not extrapolated from characters.
    Do not feed the reference or any of its coordinate strings to the model.
    """
    require(extra and reference and not re.search(r"(?:point|path|bbox)_2d|\[|\{", extra),
            "Expected semantic description only")
    base = original + "\n"
    target = len(encode(base + reference))
    raw = len(encode(base + extra))
    # Prefer a continuous block of unique sentences. Search small terminal
    # variations to allow for tokenizer merges at sentence boundaries.
    neutral = (
        "The preceding text is a description of the task.",
        "It is included here as part of the instructions.",
        "The description is written in ordinary language.",
        "It refers to the same task as the original request.",
        "These comments accompany the description.",
        "They are provided as a note about the wording.",
        "The note is part of the same message.",
        "The subject of the message remains unchanged.",
        "The text is presented in a continuous passage.",
        "This passage accompanies the original description.",
        "It provides context for the form of the message.",
        "The instructions remain as stated above.",
        "The request is expressed using common terms.",
        "The wording of the note is descriptive.",
        "The note concerns the presentation of the text.",
        "These comments follow the description in the same message.",
        "This is an additional paragraph of the note.",
        "It is written in the same language as the preceding text.",
        "This part of the message accompanies the rest of the note.",
        "The text of the note is presented in the form of sentences.",
        "It contains no separate instructions.",
        "The subject of the note is the presentation of the request.",
        "This is the closing portion of the accompanying note.",
    )
    endings = ("", "End.", "End note.", "That concludes it.", "This concludes the note.",
               "This is the end of the note.", "The passage is complete.",
               "The description ends here.", "This concludes the accompanying passage.",
               "This is the end of the accompanying descriptive passage.",
               "These remarks conclude the note that accompanies the description.",
               "The preceding text is part of the same message.",
               "This marks the end of the explanatory paragraph that accompanies this message.",
               "This marks the end of the explanatory paragraph that accompanies the preceding message.")
    best = extra
    delta = raw - target
    for i in range(len(neutral) + 1):
        prefix = " ".join((extra, *neutral[:i]))
        for ending in endings:
            proposed = prefix + (" " + ending if ending else "")
            diff = len(encode(base + proposed)) - target
            if abs(diff) < abs(delta):
                best, delta = proposed, diff
            if not delta:
                break
        if not delta or len(encode(base + prefix)) > target:
            break
    require(not re.search(r"[\d{}\[\]]", best[len(extra):]), "Non-neutral length padding")
    return best, dict(reference_user_tokens=target, unpadded_user_tokens=raw,
                      user_token_delta=delta, padding=best[len(extra):])


def install(stock):
    import numpy as np
    import torch
    from transformers.cache_utils import LinearAttentionLayer
    from ora.inference.streaming.backend import (
        BackendActionResult, BackendTaskDoneEvent, StreamingAssistantPrefill)
    from ora.robot.protocol import decode_jpeg_rgb
    from hf_session import HFSession
    import policy as old

    require(Path(old.__file__).resolve() == PROBES / "policy.py", "Wrong diagnosis module")
    root = stock.RUNTIME / "followup-03-deep-audit"
    active = Path(os.environ["ORA_PROBE_ACTIVE"])
    require(active.is_relative_to(root) and active.resolve() == active, "Unexpected job pointer")
    native = stock.SimulationSession

    class AuditHF(HFSession):
        """Read completed generation only. Never alter the sampler or roll back a prefix."""

        def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
            before = self.resident_tokens, self.next_position
            result = super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
            kind, ids, _ = result
            self.last = dict(kind=kind, rng_turn=self.turn - 1, token_ids=list(ids),
                             monotonic_ns=time.monotonic_ns(), forced=force is not None,
                             resident_before=before[0], position_before=before[1],
                             resident_after_attempt=self.resident_tokens, position_after_attempt=self.next_position)
            if self.turn == 1:
                require(not chat and not evict and base is None and guard is None and before == (0, 0)
                        and prepared.image_grid_thw.shape == (3, 3), "Invalid opening history or cameras")
                pixels = prepared.pixel_values.detach().contiguous().view(torch.uint8).cpu().numpy()
                self.opening = dict(input_ids=prepared.input_ids.reshape(-1).tolist(),
                                    image_grid_thw=prepared.image_grid_thw.tolist(),
                                    patches_sha256=sha256(pixels.tobytes()).hexdigest(),
                                    force_id=force, prefill=prefill, sampling_rule=rule,
                                    resident_tokens=self.resident_tokens, rng_turn=0,
                                    engine_prompt_tokens=self.tokens["engine_prompt"])
            return result

    def cache_status(session):
        layers = session.cache.layers
        linear = [x for x in layers if type(x) is LinearAttentionLayer]
        require(len(session._kv) == 8 and len(linear) == 24 and len(layers) == 32,
                "Unexpected full-attention/GDN architecture")
        def sizes(layer, name):
            # Transformers 5.19.0 stores these buffers in dictionaries by
            # state index. Inspect the actual tensors, never just vars(layer).
            states = getattr(layer, name)
            require(isinstance(states, dict) and len(states) == layer.number_of_states, "GDN layout")
            return [0 if x is None else x.numel() for x in states.values()]
        conv = [sum(sizes(layer,"conv_states")) for layer in linear]
        recurrent = [sum(sizes(layer,"recurrent_states")) for layer in linear]
        initialized = [any(layer.is_conv_states_initialized.values()) or
                       any(layer.is_recurrent_states_initialized.values()) or
                       any(layer.has_previous_state.values()) for layer in linear]
        return dict(kv_layers=len(session._kv), gdn_layers=len(linear),
                    kv_lengths=[int(layer.get_seq_length()) for layer in session._kv],
                    gdn_tensor_elements=sum(conv)+sum(recurrent),
                    conv_elements=conv, recurrent_elements=recurrent, gdn_initialized=initialized,
                    resident=session.resident_tokens, position=session.next_position,
                    turns=session.turn, seed=session.seed, tokens=dict(session.tokens))

    class AuditSession(native):
        def __init__(self, backend, context):
            self.job = j = json.loads(active.read_text())
            self.arm, self.task, self.out = j["arm"], j["task"], Path(j["path"])
            self.privileged = self.arm not in ("base", "zero", "reset")
            require(self.arm in ARMS and self.out.is_dir() and self.out.resolve() == self.out
                    and self.out.is_relative_to(root), "Unexpected trial")
            v1 = self.task.startswith("reasoning_pnp_")
            require(j["budget"] == (1152 if v1 else 768), "Unexpected action budget")
            if v1:
                require(context.seed == 10000 + j["seed"], "Policy seed mismatch")
            else:
                require(context.seed in (None, 0) and self.arm == "base", "Unexpected Crank configuration")
            self.mode = j.get("reset_trigger", "done_or_budget")
            require(self.arm not in RESET or self.mode in ("done", "done_or_budget"), "Unknown reset trigger")
            self.at = (2 * j["budget"] + 4) // 5
            self.actions = self.leg = self.turn_offset = 0
            self.fresh(backend, context)
            self.original = self.prompt
            self.extra, self.plan = j.get("prompt_extra") or "", j.get("assistant_plan") or ""
            self.length = None
            if self.arm in RESET | {"base", "zero", "micro"}:
                require(not self.extra and not self.plan, "Unexpected opening intervention")
            else:
                require(bool(self.extra) != bool(self.plan), "Expected exactly one injection channel")
            if self.arm == "prefill":
                require(self.plan, "Assistant plan missing")
            if self.arm == "semantic":
                self.extra, self.length = match_length(self.encode, self.original, self.extra, j["length_reference"])
            if self.arm == "shifted" and j.get("length_reference"):
                expected = len(self.encode(self.original + "\n" + j["length_reference"]))
                actual = len(self.encode(self.original + "\n" + self.extra))
                self.length = dict(reference_user_tokens=expected, unpadded_user_tokens=actual,
                                   user_token_delta=actual - expected, padding="")
            if self.arm == "discrete":
                require(not self.plan and not re.search(r"(?:point|path|bbox)_2d", self.extra),
                        "Expected discrete user text only")
            if self.extra:
                self.prompt += "\n" + self.extra

        def fresh(self, backend, context):
            # Run the same constructor as a new stock episode, including
            # repeat guard, action temperature and turn counters. No station RPC.
            native.__init__(self, backend, context)
            p = backend.policy
            require(p.protocol.done_token_id == old.DONE == 252173, "Unexpected stop token")
            self.session = AuditHF(backend.engine, backend.session_cfg, p.protocol, None,
                                   (p.terminal_id, p.terminal_b_id), self.session.session_id, context.seed or 0)
            require(self.turns == 0 and not self.opened and not self.chat_active
                    and self.prev_action is None and self.next_temperature is None
                    and self.last_base_temperature is None and self.repeat_slot == self.session.n_slots - 1,
                    "Residual policy history")

        def encode(self, text):
            return self.backend.policy.tokenizer.encode(text, add_special_tokens=False)

        def decode(self, ids):
            return self.backend.policy.tokenizer.decode(ids, skip_special_tokens=False,
                                                       clean_up_tokenization_spaces=False)

        def context_fields(self, obs):
            return dict(task=self.task, seed=self.job["seed"], arm=self.arm,
                        session_index=self.leg, hf_turn=self.session.turn,
                        total_hf_turns=self.turn_offset + self.session.turn,
                        chunk=self.actions, remaining_chunks=self.job["budget"] - self.actions,
                        observation_seq=obs.observation_seq, capture_time_ns=obs.capture_time_ns)

        def note(self, obs, event, **fields):
            row = dict(event=event, **self.context_fields(obs), resident=self.session.resident_tokens,
                       monotonic_ns=time.monotonic_ns(), privileged=self.privileged)
            row.update(fields)
            write(self.out / "interventions.jsonl", row, append=True)

        def metrics(self):
            # R1 never reads simulator success or submetrics, even for logging.
            require(self.arm != "reset", "R1 cannot inspect task state")
            row = tail(self.out / "captures.jsonl")
            require(row["chunk"] == self.actions and isinstance(row["metrics"], dict), "Stale decision metrics")
            return row["metrics"]

        def sample(self, obs):
            c = tail(self.out / "captures_public.jsonl")
            require(c["chunk"] == self.actions and not obs.proprioception_noise and len(obs.images) == 3
                    and len(c["rgb_sha256"]) == 3 and np.allclose(c["state20"], obs.state, rtol=0, atol=1e-6),
                    "Latest policy capture mismatch")
            if not self.turns:
                require(obs.observation_seq == self.actions == 0, "Unexpected initial observation")
                for side, image, digest in zip(("top", "left", "right"), obs.images, c["rgb_sha256"], strict=True):
                    buf = (self.out / "frames" / f"0000-initial-{side}.jpg").read_bytes()
                    require(digest == sha256(buf).hexdigest()
                            and np.array_equal(image, decode_jpeg_rgb(buf, (450, 600, 3))), "Initial JPEG mismatch")
            return dict(jpeg_sha256=c["rgb_sha256"], decoded_rgb_sha256=[sha256(x.tobytes()).hexdigest()
                                                                      for x in obs.images],
                        state20=obs.state.tolist(), state_sha256=sha256(obs.state.tobytes()).hexdigest())

        def input_name(self):
            return "opening_input.json" if not self.leg else f"reset-{self.leg}_input.json"

        def verify(self, obs, sample, suffix=()):
            hf = self.session.opening
            ids = hf["input_ids"]
            require(self.turns == self.session.turn == 1 and hf["prefill"] == bool(suffix)
                    and len(ids) == hf["engine_prompt_tokens"]
                    and hf["force_id"] == self.backend.policy.protocol.think_token_id,
                    "Opening route or token count changed")
            prefix = self.decode(ids[:len(ids) - len(suffix)])
            require(self.prompt in prefix, "User prompt absent from HF input")
            if suffix:
                require(ids[-len(suffix):] == list(suffix) and self.session.resident_tokens == len(ids)
                        and self.plan in self.decode(list(suffix)) and self.plan not in prefix,
                        "Assistant plan was not a distinct, committed prefill")
            record = dict(**self.context_fields(obs), **sample, **hf, original_prompt=self.context.prompt,
                          effective_prompt=self.prompt, user_tokens=len(self.encode(self.prompt)),
                          prompt_extra=self.extra, assistant_prefill=self.plan, assistant_token_ids=list(suffix),
                          length_match=self.length, policy_seed=self.context.seed, effective_seed=self.session.seed,
                          privileged=self.privileged, verified=True, generated=False)
            write(self.out / self.input_name(), record)

        async def restart(self, obs, trigger):
            require(self.leg < 2 and self.actions < self.job["budget"] and self.arm in RESET
                    and self.opened and self.turns == self.session.turn, "Invalid reset")
            start = time.monotonic_ns()
            sample = self.sample(obs)
            diag = self.arm == "reset_diag"
            metrics = self.metrics() if diag else None
            text = old.diagnosis(self.task, self.original, metrics, self.job.get("colors")) if diag else ""
            require(not re.search(r"[\d{}]", text), "Diagnosis must be qualitative")
            previous = cache_status(self.session)
            require(all(previous["kv_lengths"]) and all(previous["conv_elements"])
                    and all(previous["recurrent_elements"]) and all(previous["gdn_initialized"]),
                    "No confirmed populated history before reset")
            previous_id = self.session.session_id
            refs = [weakref.ref(x) for x in (self.session, self.session.cache, *self.session.cache.layers)]
            await native.close(self)
            require(self.session._closed.is_set() and self.session.cache is None and not self.session._kv,
                    "HF cache close failed")
            self.turn_offset += self.session.turn
            self.leg += 1
            del self.session
            if any(ref() is not None for ref in refs):
                gc.collect()
            require(all(ref() is None for ref in refs), "Old session or cache layers still reachable")
            self.fresh(self.backend, self.context)
            require(self.prompt == self.original and self.session.session_id != previous_id, "Session reuse")
            self.extra = text
            if text:
                self.prompt += "\n" + text
            await self._open()
            current = cache_status(self.session)
            require(not any(current["kv_lengths"]) and current["gdn_tensor_elements"] == 0
                    and not any(current["gdn_initialized"])
                    and current["turns"] == current["resident"] == current["position"] == 0
                    and not any(current["tokens"].values()) and current["seed"] == previous["seed"],
                    "New HF session is not empty")
            self.note(obs, "intervention", trigger=trigger, channel="fresh_session", text=text,
                      token_ids=self.encode(text), token_id=old.DONE if trigger == "done" else None,
                      source="external", generated=False, privileged=diag, metrics=metrics,
                      reset_trigger=self.mode, before=previous, after=current, old_session_released=True,
                      input_log=self.input_name(), jpeg_sha256=sample["jpeg_sha256"],
                      start_ns=start, duration_ms=(time.monotonic_ns() - start) / 1e6)
            return sample

        def record_text(self, obs, *, chat=False):
            # The native client receives only visible deltas. A stop before
            # normal closure has its own generated segment, never a text_delta.
            r = self.session.last
            if r["kind"] in ("text", "truncated", "done"):
                write(self.out / "policy_text.jsonl", dict(**self.context_fields(obs), **r, generated=True,
                      chat=chat, privileged=self.privileged, text=self.decode(r["token_ids"]),
                      streamed_as_text=r["kind"] != "done"), append=True)

        async def infer_chat(self, chat):
            # A native task-prompt update is a separate visible chat turn.
            first = True
            async with aclosing(native.infer_chat(self, chat)) as stream:
                async for event in stream:
                    if first:
                        first = False
                        self.record_text(chat.observation, chat=True)
                    yield event

        async def infer(self, observation):
            obs = observation
            sample = None
            if not self.turns:
                sample = self.sample(obs)
                if self.extra or self.plan:
                    start = time.monotonic_ns()
                    if self.plan:
                        self.backend.tick()
                        suffix = await self.prefill_assistant(StreamingAssistantPrefill(
                            request_id="opening-plan", reasoning=self.plan, author="external-spatial-plan",
                            observation=obs))
                        self.verify(obs, sample, suffix)
                        sample = None
                    self.note(obs, "intervention", trigger="opening", text=self.plan or self.extra,
                              token_ids=list(suffix) if self.plan else self.encode(self.extra), token_id=None,
                              channel="assistant_prefill" if self.plan else "initial_prompt",
                              source="external", generated=False, privileged=True, metrics=self.metrics(),
                              input_log=self.input_name(), length_match=self.length,
                              start_ns=start, duration_ms=(time.monotonic_ns() - start) / 1e6)
            elif self.arm in RESET and not self.leg and self.mode == "done_or_budget" and self.actions == self.at:
                sample = await self.restart(obs, "budget40")
            while True:
                first = True
                async with aclosing(native.infer(self, obs)) as stream:
                    async for event in stream:
                        if first:
                            first = False
                            if sample is not None:
                                self.verify(obs, sample)
                                sample = None
                            self.record_text(obs)
                        if isinstance(event, BackendActionResult):
                            require(self.actions < self.job["budget"], "Exceeded physical budget")
                            self.actions += 1
                        if not isinstance(event, BackendTaskDoneEvent):
                            yield event
                            continue
                        r = self.session.last
                        require(r["kind"] == "done" and event.token_id == r["token_ids"][-1] == old.DONE,
                                "Unexpected completion route")
                        reject = self.arm in RESET and self.leg < 2 and self.actions < self.job["budget"]
                        self.note(obs, "stop_attempt", token_id=old.DONE, rejected=reject, **r,
                                  metrics=None if self.arm == "reset" else self.metrics(),
                                  text=self.decode(r["token_ids"][:-1]), generated=True, closure_ids=[])
                        if not reject:
                            yield event
                            return
                        break
                    else:
                        return
                # Never let the actor see a rejected stop, or mutate the old
                # cache to repair its uncommitted prefix. Dispose of it whole.
                sample = await self.restart(obs, "done")

    stock.SimulationSession = AuditSession


if __name__ == "__main__":
    service = Path(os.environ["ORA_REPO"]) / "research/ora_sim/serve.py"
    spec = importlib.util.spec_from_file_location("deep_original_abc_service", service)
    stock = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = stock
    spec.loader.exec_module(stock)
    sys.path.insert(0, str(PROBES))
    install(stock)
    stock.main()
