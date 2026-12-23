"""Fresh Ora B0. Only the checkpoint and its processors live across episodes."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
import weakref


def policy_input(capture: dict) -> dict:
    """Project a station capture before IPC. The task and policy seed are set separately."""
    images = capture.get("jpegs")
    if images is None:
        images = capture["images"]
    if len(images) != 3 or not all(isinstance(frame, bytes) for frame in images):
        raise ValueError("Expected three encoded camera frames")
    state = [float(x) for x in capture["state"]]
    if len(state) != 20:
        raise ValueError("Expected 20 measured end-effector coordinates")
    return {"images": list(images), "state": state}


def _snapshot(stream):
    from transformers.cache_utils import LinearAttentionLayer

    hf = stream.session
    gdn = [layer for layer in hf.cache.layers if isinstance(layer, LinearAttentionLayer)]
    return dict(
        turn=hf.turn, resident_tokens=hf.resident_tokens, next_position=hf.next_position,
        kv_layers=len(hf._kv), kv_lengths=[int(x.get_seq_length()) for x in hf._kv],
        gdn_layers=len(gdn),
        conv_initialized=sum(any(x.is_conv_states_initialized.values()) for x in gdn),
        recurrent_initialized=sum(any(x.is_recurrent_states_initialized.values()) for x in gdn),
        previous_state=sum(any(x.has_previous_state.values()) for x in gdn),
        repeat_slot=stream.repeat_slot, previous_action=stream.prev_action is not None,
        next_temperature=stream.next_temperature, last_base_temperature=stream.last_base_temperature,
    )


class FreshOra:
    """One resident frozen BF16 model, one native SimulationSession at a time."""

    def __init__(self):
        # Keep the pure observation projection importable in the separate station environment.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ora_sim"))
        from research.ora_sim import serve

        self.native = serve
        self.stream = None
        torch = serve.torch
        torch.manual_seed(42)
        limit = int(os.environ.get("ORA_POLICY_GIB", 32))
        torch.cuda.set_per_process_memory_fraction(limit * serve.GIB / torch.cuda.mem_get_info()[1])
        checkpoint = serve.RUNTIME / "models/bf16-88b95839"
        policy = serve.Policy(checkpoint, max_input_tokens=serve.PRESET["serving"]["context"])
        model = serve.load_model(checkpoint, limit).requires_grad_(False)
        args = SimpleNamespace(station_port=8893, episodes=sys.maxsize)  # identity only, no socket
        self.backend = serve.SimulationBackend(model, policy, serve.session_config(policy), args)

    async def start(self, prompt: str, seed: int = 0, *, explore=False, history=None, motor=False) -> dict:
        from ora.inference.streaming.backend import EpisodeContext

        if self.stream is not None:
            raise RuntimeError("Close the current episode before opening another")
        self.backend.default_sampling = (*self.native.SIM[:2], .30, 50) if explore else self.native.SIM
        self.backend.adaptive_action_temperature = not explore
        self.native.torch.cuda.reset_peak_memory_stats()
        context = EpisodeContext(session_id="fresh", prompt=prompt, seed=seed, debug_fields=True,
                                 robot_id=self.backend.station_id, action_space_id=self.native.EMBODIMENT)
        stream = await self.backend.open_session(context)
        await stream._open()
        self.stream = stream
        self.done = False
        state = _snapshot(stream)
        fresh = (state["kv_lengths"] == [0] * 8 and state["gdn_layers"] == 24
                 and not any(state[k] for k in ("turn", "resident_tokens", "next_position", "conv_initialized",
                                                "recurrent_initialized", "previous_state", "previous_action"))
                 and stream.repeat_slot == 4 and stream.next_temperature is stream.last_base_temperature is None)
        if not fresh:
            await self.close_episode()
            raise RuntimeError(f"Nonempty initial Ora state: {state}")
        self.control = None
        if motor:
            from .fsq_candidates import install
            self.control = install(stream, batch_size=4)
        if history is not None:
            await self._history(history)
            state["history_tokens"] = stream.session.resident_tokens
        return dict(fresh=fresh, **state)

    async def _history(self, history):
        """B2: one literal prior observation and associated motor block in an authored turn."""
        from ora.robot.protocol import decode_jpeg_rgb

        images = tuple(decode_jpeg_rgb(b, shape) for b, shape in
                       zip(history["images"], self.native.SHAPES, strict=True))
        state = self.native.np.asarray(history["state"], dtype=self.native.np.float32)
        obs = self.native.StreamingObservation(0, 0, 2000., images, state)
        stream = self.stream
        prompt = stream.prompt
        stream.prompt = "Archived observation and motor command from an earlier episode. " + history["task"]
        await stream.prefill_assistant(SimpleNamespace(observation=obs, reasoning=history["text"]))
        # An authored prefix consumes positions but is not a sampled policy turn.
        # Keep the t=0 forced reasoning and sampling-seed schedule of the actual task.
        stream.turns = stream.session.turn = 0
        stream.prompt = prompt

    async def step(self, images: list[bytes], state: list[float], *, goal=None) -> dict:
        """Consume whole turns, reusing this capture through reasoning as in Suite.trial."""
        from ora.inference.streaming.backend import (
            BackendActionResult, BackendDebugEvent, BackendRouteEvent, BackendTaskDoneEvent,
        )
        from ora.robot.protocol import decode_jpeg_rgb

        stream = self.stream
        if stream is None or self.done:
            raise RuntimeError("Expected an active episode")
        t0 = perf_counter()
        if self.control is not None:
            from .memory.steering import ranker
            self.control.reranker = None if goal is None else ranker(goal)
        frame = policy_input(dict(images=images, state=state))
        rgb = tuple(decode_jpeg_rgb(jpeg, shape) for jpeg, shape in zip(frame["images"], self.native.SHAPES, strict=True))
        measured = self.native.np.asarray(frame["state"], dtype=self.native.np.float32)
        hf = stream.session
        first_turn = stream.turns
        route = route_id = route_turn = action = done_id = None
        debug = {}
        while action is None and done_id is None:
            turn_id = stream.turns
            forced = turn_id == 0 and self.backend.force_opening_reasoning
            obs = self.native.StreamingObservation(turn_id, 0, 2000., rgb, measured)
            # Debug and repeat-guard updates follow the action yield.
            async for event in stream.infer(obs):
                if isinstance(event, BackendRouteEvent) and not forced and route is None:
                    route, route_id, route_turn = event.route.value, event.token_id, turn_id
                elif isinstance(event, BackendActionResult):
                    action = event
                elif isinstance(event, BackendDebugEvent):
                    debug = event.fields
                elif isinstance(event, BackendTaskDoneEvent):
                    done_id = event.token_id
                    # A done turn emits no route event. A multi-token done began as text.
                    if not forced and route is None:
                        route_turn = turn_id
                        if hf.tokens["turn_out"] == 1:
                            route, route_id = "done", done_id
                        else:
                            route, route_id = "text", hf.protocol.think_token_id
        self.done = done_id is not None
        return dict(
            kind="done" if self.done else "action", done_id=done_id,
            actions=None if self.done else action.actions.tolist(),
            token_ids=[] if self.done else list(action.token_ids),
            route=route, route_id=route_id, route_turn=route_turn,
            forced_opening=first_turn == 0 and self.backend.force_opening_reasoning,
            turn_id=turn_id, turns=stream.turns, tokens=hf.tokens.copy(),
            model_ms=(perf_counter() - t0) * 1000, timing={} if self.done else dict(action.timing),
            guard_fired=debug.get("anti_stall.repeat_attempted", False),
            action_temperature=debug.get("sampling.action_temperature"),
            action_top_k=debug.get("sampling.action_top_k"),
            candidates=None if self.control is None else self.control.last,
        )

    async def close_episode(self) -> dict:
        """Release all state and check object lifetimes independently of CUDA's allocator."""
        stream = self.stream
        if stream is None:
            return {"released": True}
        hf = stream.session
        final = _snapshot(stream)
        refs = [weakref.ref(x) for x in (hf.cache, *hf.cache.layers)]
        await stream.close()
        self.stream = self.control = None
        encoder = self.backend.policy.encoder
        encoder._observation_layouts.clear()  # includes the original prompt and its tokenized prefix
        encoder._positions.clear()
        if any(ref() is not None for ref in refs):
            gc.collect()
        released = hf.cache is None and not hf._kv and all(ref() is None for ref in refs)
        if not released:
            raise RuntimeError("Previous Ora cache or attention layers still reachable")
        cuda = self.native.torch.cuda
        if "ORA_POLICY_GIB" in os.environ:
            cuda.empty_cache()  # release allocator slack to the other two workers after verified teardown
        return dict(released=released, final=final, tokens=hf.tokens.copy(),
                    peak_allocated_gib=cuda.max_memory_allocated() / self.native.GIB,
                    peak_reserved_gib=cuda.max_memory_reserved() / self.native.GIB)

    def shutdown(self):
        if self.stream is not None:
            raise RuntimeError("Await close_episode() before shutdown")
        self.backend.policy.encoder.close()
        self.backend = None
