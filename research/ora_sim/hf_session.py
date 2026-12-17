"""One Ora episode on the HF Qwen3.5 BF16 model (Transformers 5.19).

Drop-in for serving.sglang.serve.EngineSession. The caller owns observation
preprocessing, the FSQ decoder and the WebSocket protocol. The model may be
shared across episodes but only one session may run at once on this worker.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


class HFSession:
    """Retain recurrent memory across *all* turns and KV only across reasoning turns."""

    def __init__(self, engine, cfg, protocol, processor, terminals, session_id, seed):
        self.engine = engine
        self.device = engine.get_input_embeddings().weight.device
        self.cfg, self.protocol = cfg, protocol
        self.session_id, self.seed = session_id, seed
        self.terminal_id, self.terminal_b_id = terminals
        self.n_slots = len(protocol.action_schedule)
        self.turn = self.resident_tokens = self.next_position = 0
        self.tokens = dict.fromkeys(("in", "out", "turn_in", "turn_out", "engine_prompt", "engine_completion"), 0)
        self._lock = asyncio.Lock()
        self._closed = threading.Event()
        self.cache = None
        self._kv = []

    async def open(self):
        if self.cache is not None or self._closed.is_set():
            raise RuntimeError("Expected a fresh episode")
        if self.engine.training:
            raise RuntimeError("Load the policy in eval mode")
        config = self.engine.config.get_text_config(decoder=True)
        self.cache = DynamicCache(config=config)
        for kind, layer in zip(config.layer_types, self.cache.layers, strict=True):
            if kind == "full_attention" and type(layer) is DynamicLayer:
                self._kv.append(layer)
            elif kind != "linear_attention" or type(layer) is not LinearAttentionLayer:
                raise RuntimeError(f"Unexpected Qwen3.5 cache layout: {kind} / {type(layer).__name__}")
        if not 0 < len(self._kv) < len(self.cache.layers):
            raise RuntimeError("Expected both full-attention and recurrent layers")
        self._rng = torch.Generator(device=self.device)
        # Ascending indices give greedy ties the same ordering as a full masked vocabulary.
        self._route = torch.tensor(sorted(self.protocol.route.allowed_token_ids), device=self.device)
        self._slots = [torch.tensor(sorted(slot), device=self.device) for slot in self.protocol.action_schedule]

    async def close(self):
        self._closed.set()
        async with self._lock:
            self.cache = None
            self._kv.clear()

    async def generate(self, prepared, sampling_rule, *, force=None, chat=False, guard=None,
                       prefill=False, base=None, evict=False) -> tuple[str, list[int], bool]:
        """Keep the event loop responsive to pings. Never reuse a half-committed turn."""
        async with self._lock:
            if self.cache is None or self._closed.is_set():
                raise RuntimeError("Episode is not open")
            worker = asyncio.create_task(asyncio.to_thread(
                self._generate, prepared, sampling_rule, force, chat, guard, prefill, base, evict
            ))
            try:
                return await asyncio.shield(worker)
            except BaseException:
                self._closed.set()
                # Cancelling an asyncio task alone does not stop its thread. Wait
                # for the current forward before releasing the session's state.
                await asyncio.gather(worker, return_exceptions=True)
                raise

    def _forward(self, ids, positions, **media):
        if self._closed.is_set():
            raise RuntimeError("Episode closed during inference")
        out = self.engine(
            input_ids=ids.reshape(1, -1),
            position_ids=positions.reshape(3, 1, -1),
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
            logits_to_keep=1,
            **media,
        )
        if out.past_key_values is not self.cache:
            raise RuntimeError("The policy replaced its episode cache")
        return out.logits[0, -1]

    def _commit(self, consumed: int, next_position: int, evict: bool) -> None:
        expected = self.resident_tokens + consumed
        if any(layer.get_seq_length() != expected for layer in self._kv):
            raise RuntimeError(f"Unexpected KV length after turn {self.turn}, expected {expected}")
        if evict:
            # DynamicCache.crop would also touch linear layers. GDN recurrent
            # and convolution states must retain the entire action, including
            # both suffix tokens. Only rewind full attention and its M-RoPE.
            for layer in self._kv:
                layer.crop(-consumed)
        else:
            self.resident_tokens = expected
            self.next_position = next_position
        if any(layer.get_seq_length() != self.resident_tokens for layer in self._kv):
            raise RuntimeError("KV lengths disagree after attention eviction")

    def _draw(self, scores, temperature: float, top_k: int) -> int:
        if temperature == 0 or top_k == 1:
            # Refuse invalid distributions instead of turning them into a plausible token.
            index = scores.argmax()
            return int(torch.where(scores[index].isfinite(), index, -1).item())
        scores = scores.float() / temperature
        if 0 < top_k < scores.numel():
            threshold = scores.topk(top_k).values[-1]
            scores.masked_fill_(scores < threshold, -torch.inf)
        return int(torch.multinomial(scores.softmax(-1), 1, generator=self._rng).item())

    def _sample(self, logits, ids, rule, *, chat, guard):
        p = self.protocol
        slot = len(ids)
        if slot == 0:
            support, temp, k = self._route, 0, 1
        elif ids[0] in p.action_schedule[0]:
            if slot == self.n_slots:
                return p.stop_token_id, False
            support, temp, k = self._slots[slot], rule[2], rule[3]
        else:
            # Text excludes the guard terminal and all action/padding rows.
            # Only a non-chat turn may signal that the task is done.
            size = p.text_vocabulary_size
            scores = logits[:size].clone()
            if self.terminal_b_id < size:
                scores[self.terminal_b_id] = -torch.inf
            if p.done_token_id is not None:
                if chat and p.done_token_id < size:
                    scores[p.done_token_id] = -torch.inf
                elif not chat and p.done_token_id >= size:
                    scores = torch.cat((scores, logits[p.done_token_id].view(1)))
            index = self._draw(scores, rule[0], rule[1])
            if index < 0:
                raise RuntimeError("Invalid text logits")
            return (p.done_token_id if index == size else index), False

        index = self._draw(logits.index_select(0, support), temp, k)
        if index < 0:
            raise RuntimeError("Invalid route or action logits")
        token = int(support[index].item())
        # Sampling once and redrawing on a guard hit is the same conditional
        # distribution as FastProtocolProcessor's split into hit/miss branches.
        if guard is not None and slot == guard[0] and ids == guard[1:slot + 1] and token == guard[slot + 1]:
            support = self._slots[slot]  # the replacement route must remain an action
            scores = logits.index_select(0, support).masked_fill_(support == token, -torch.inf)
            index = self._draw(scores, temp, k)
            if index < 0:
                raise RuntimeError("No legal replacement action")
            return int(support[index].item()), True
        return token, False

    @torch.inference_mode()
    def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
        ids = prepared.input_ids.reshape(-1)
        n = ids.numel()
        available = self.cfg.max_context_tokens - self.resident_tokens - n
        if available < self.n_slots + 3:
            raise RuntimeError("context budget exhausted: the episode must be reset")
        if not n or prepared.position_ids.numel() != 3 * n:
            raise ValueError("Expected one M-RoPE triple per token")
        if (prefill or chat) and force is None:
            raise ValueError("Missing forced route for chat or prefill")
        if guard is not None and (len(guard) != self.n_slots + 1 or not 0 <= guard[0] < self.n_slots):
            raise ValueError("Invalid action repeat guard")
        digest = hashlib.sha256(f"{self.seed}:{self.turn}".encode()).digest()
        self._rng.manual_seed(int.from_bytes(digest[:8], "little") % (1 << 63))

        positions = prepared.position_ids.reshape(3, -1) + (self.next_position if base is None else base)
        first_pos = int(positions.max()) + 1
        media = dict(getattr(prepared, "video", None) or {})
        if prepared.pixel_values is not None:
            media.update(pixel_values=prepared.pixel_values, image_grid_thw=prepared.image_grid_thw)
        # Policy.prepare_gpu has already normalized and patchified the camera pixels.
        logits = self._forward(ids.to(self.device), positions.to(self.device),
                               **{k: v.to(self.device) for k, v in media.items()})
        if logits.numel() < self.protocol.vocabulary_size:
            raise RuntimeError("Policy output cannot represent the action vocabulary")
        limit = 1 if prefill else min(self.cfg.max_text_tokens + 2, available)
        generated = []
        fired = False
        stops = (self.terminal_id, self.terminal_b_id, self.protocol.done_token_id)
        for i in range(limit):
            if i == 0 and force is not None:
                token = force
            elif i and generated[-1] == self.protocol.stop_token_id:
                token = self.cfg.newline_token_id
            elif i >= 2 and generated[-2] == self.protocol.stop_token_id:
                token = self.terminal_b_id if fired else self.terminal_id
            else:
                token, hit = self._sample(logits, generated, rule, chat=chat, guard=guard)
                fired |= hit
            generated.append(token)
            # The final sampled token is never consumed. At normal closure
            # it is the synthetic terminal following im_end and the newline.
            if token in stops or i + 1 == limit:
                break
            token_id = torch.tensor([token], device=self.device)
            pos = torch.full((3, 1), first_pos + i, dtype=torch.long, device=self.device)
            logits = self._forward(token_id, pos)

        if prefill:
            kind, tokens = "text", generated
        elif force is None and generated[0] in self.protocol.action_schedule[0]:
            if len(generated) != self.n_slots + 3 or generated[-1] not in stops[:2]:
                raise RuntimeError("Action turn ended before its forced suffix")
            kind, tokens = "action", generated[:self.n_slots]
        elif generated[-1] == self.protocol.done_token_id:
            kind, tokens = "done", generated
        elif generated[-1] == self.terminal_id:
            kind, tokens = "text", generated[:-2]
        else:
            kind, tokens = "truncated", generated
        used = len(generated) - 1
        self._commit(n + used, first_pos + used, evict or kind == "action")
        n_out = 0 if prefill else len(tokens)
        self.tokens.update(turn_in=n, turn_out=n_out)
        self.tokens["in"] += n
        self.tokens["out"] += n_out
        self.tokens["engine_prompt"] += n
        self.tokens["engine_completion"] += len(generated)
        self.turn += 1
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return kind, tokens, fired
