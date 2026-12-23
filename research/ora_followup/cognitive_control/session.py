"""One frozen Ora per worker. Motor legs and cognitive dialogues never share a cache."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from ora.inference.streaming.backend import (
    BackendActionResult, BackendTaskDoneEvent, StreamingChat, StreamingObservation,
)
from ora.playground.presets import SIM
from ora.robot.protocol import ChatAttachment, decode_jpeg_rgb
from research.ora_followup.rl_native.adapters import load_model
from research.ora_sim.hf_session import HFSession
from serving.sglang.serve import SglangSession, canonical_groundings

from .protocol import CAMERAS, answer, instructions, operator_prompt, parse
from .tools import run_python, zoom


def observe(images, state):
    rgb = tuple(decode_jpeg_rgb(x, (450, 600, 3)) for x in images)
    return StreamingObservation(0, 0, 2000., rgb, np.asarray(state, dtype=np.float32))


def literal(text):
    """Model-authored prose must not inject control tokens or invalid camera IDs."""
    text = re.sub(r"<\|[^|]+\|>|</?think>|<done>", "", text)
    try:
        return canonical_groundings(text)
    except ValueError:
        return text.replace("{", "｛").replace("}", "｝")


class ChatHF(HFSession):
    """Stop at an emitted XML boundary before the model guesses the tool result."""

    def _sample(self, logits, ids, rule, *, chat, guard):
        if chat and ids and self.thinking:
            self.thinking = ids[-1] != self.end_think
            # Leave room for the visible command even if the model keeps deliberating.
            if self.thinking and len(ids) >= self.cfg.max_text_tokens - 160:
                self.think_budget_hit = True
                return self.end_think, False
        if chat and ids and not self.thinking:
            tail = self.tokenizer.decode(ids[-12:], skip_special_tokens=False).rstrip()
            if tail.endswith(("</tool:python>", "</tool:zoom>", "</plan>", "</fold>", "<done/>")):
                self.tag_stop = True
                return self.protocol.stop_token_id, False
        return super()._sample(logits, ids, rule, chat=chat, guard=guard)

    async def generate(self, *args, **kwargs):
        self.tag_stop = self.think_budget_hit = False
        self.thinking = kwargs.get("force") == self.protocol.think_token_id
        result = await super().generate(*args, **kwargs)
        self.kind, self.ids, _ = result
        return result


class FrozenOra:
    processor = None
    prevent_repeats = adaptive_action_temperature = force_opening_reasoning = True
    action_temperature_max = 1.0
    default_sampling = SIM

    def __init__(self):
        self.engine, self.policy, self.session_cfg = load_model(None)
        self.chat_cfg = self.session_cfg.model_copy(update={"max_text_tokens": 512})
        self.fsq = self

    async def decode(self, ids):
        with torch.inference_mode():
            return self.policy.decoder.decode(ids)

    @asynccontextmanager
    async def session(self, prompt: str, seed: int, *, chat=False):
        ctx = SimpleNamespace(prompt=prompt, seed=seed, session_id="chat" if chat else "motor", debug_fields=False)
        stream = SglangSession(self, ctx)
        p = self.policy
        cls = ChatHF if chat else HFSession
        stream.session = cls(self.engine, self.chat_cfg if chat else self.session_cfg, p.protocol, None,
                             (p.terminal_id, p.terminal_b_id), stream.session.session_id, seed)
        if chat:
            stream.session.tokenizer = p.tokenizer
            stream.session.end_think = p.tokenizer.convert_tokens_to_ids("</think>")
        await stream._open()
        try:
            yield stream
        finally:
            await stream.close()  # drop all recurrent layers and full-attention KV, including pending done


async def motor_step(stream, obs):
    """Replay the same sensory frame across reasoning turns, as in the native client."""
    while True:
        action, done = None, False
        async for event in stream.infer(replace(obs, observation_seq=stream.turns)):
            if isinstance(event, BackendActionResult):
                action = event.actions
            elif isinstance(event, BackendTaskDoneEvent):
                done = True
        if done or action is not None:
            return action


async def ask(stream, text, obs, attachment, sampling):
    if obs is not None:
        obs = replace(obs, **sampling)
    chat = StreamingChat(text, obs, attachment, enable_thinking=False,
                         **(sampling if obs is None else {}))
    async for _ in stream.infer_chat(chat):
        pass
    hf = stream.session
    raw = stream.backend.policy.tokenizer.decode(hf.ids, skip_special_tokens=False,
                                                 clean_up_tokenization_spaces=False)
    return dict(request=text, response=raw, **parse(raw), truncated=hf.kind == "truncated",
                enable_thinking=chat.enable_thinking, tag_stop=hf.tag_stop, response_ids=hf.ids,
                think_budget_hit=hf.think_budget_hit,
                tokens_in=hf.tokens["turn_in"], tokens_out=hf.tokens["turn_out"],
                resident=hf.resident_tokens, executed=False, error=False, result=None)


def call_tool(turn, obs, path):
    start = perf_counter()
    turn["executed"] = True
    attachment = None
    if turn["kind"] == "python":
        output, turn["error"] = run_python(turn["value"])
    else:
        frame, bounds = zoom(dict(zip(CAMERAS, obs.images)), **turn["value"])
        Image.fromarray(frame).save(path)
        attachment = ChatAttachment("image", path.name, path.read_bytes())
        turn.update(pixel_bounds=bounds, zoom_image=str(path))
        output = f"Attached crop of {turn['value']['camera']}."
    turn["tool_s"] = perf_counter() - start
    turn["result"] = f"<tool_result>{output}</tool_result>"
    return attachment


async def cognition(model, job, folder: Path, task, obs, jpegs, chunk, trigger, index):
    """Handle a single snapshot, retaining KV only across its tool exchanges."""
    start = perf_counter()
    stage = "opening" if trigger == "start" else "check"
    left = (3 if stage == "opening" else 1) if job["arm"] == "Unified" else 0
    seed = job["policy_seed"] + 100_000 * job["sample"] + 10_000_000 * index
    sampling = dict(text_temperature=job["text_T"], text_top_k=job["top_k"])
    images = {}
    for camera, jpeg in zip(CAMERAS, jpegs):
        path = folder / f"{index}-{camera}.jpg"
        path.write_bytes(jpeg)
        images[camera] = str(path)
    turns = []
    request, attachment = instructions(stage, left), None
    async with model.session(operator_prompt(task), seed, chat=True) as stream:
        while True:
            t0 = perf_counter()
            request = literal(request)
            turn = await ask(stream, request, None if turns else obs, attachment, sampling)
            turns.append(turn)
            kind = turn["kind"]
            use_tool = kind in ("zoom", "python") and left and turn["valid"] and not turn["truncated"]
            if use_tool:
                attachment = call_tool(turn, obs, folder / f"{index}-zoom-{len(turns)}.png")
                left -= 1
                request = turn["result"] + "\n" + instructions(stage, left)
            turn["elapsed_s"] = perf_counter() - t0
            print("CHAT", job["id"], chunk, stage, kind, f"valid={turn['valid']}",
                  f"strict_tag={turn['strict_tag']}", turn["tokens_out"], flush=True)
            if not use_tool:
                break
        tokens = stream.session.tokens.copy()
        rendered_prompt = stream.prompt
    expected = ("plan",) if stage == "opening" else ("done", "fold")
    valid = kind in expected and turn["valid"] and not turn["truncated"]
    value = turn["value"]
    if not valid:
        # Free prose can guide the next leg, but never becomes a training label or a stop.
        prose = re.sub(r"<tool:[^>]+>.*?(?:</tool:[^>]+>|$)", "", answer(turn["response"]), flags=re.S)
        value = re.sub(r"</?(?:fold|plan|done)\s*/?>", "", prose).strip()
        kind = "fold" if stage == "check" else "plan"
        turn.update(attempted_kind=turn["kind"], attempted_valid=turn["valid"], fallback=True,
                    kind=kind, value=value, valid=bool(value), strict_tag=False)
    strict = valid and all(t["strict_tag"] for t in turns)
    return dict(stage=stage, trigger=trigger, chunk=chunk, seed=seed, prompt=rendered_prompt,
                images=images, state=obs.state.tolist(), turns=turns, clean=valid, tokens=tokens,
                kind=kind, value=value, strict_tag=strict, fallback=not valid, elapsed_s=perf_counter() - start)
