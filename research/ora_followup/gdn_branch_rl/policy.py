"""One resident HF worker. The parent must own a followup-01 card lock.

Call from the venv-native interpreter, inside ora-runtime. This module is
also imported by the trainer for restore() and differentiable scale_gdn().
No generation kernel or model is enabled as a side effect of that import.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path("/data1/workspace/gaoyuxuan2/ora-runtime/followup-08-gdn-branch-rl")
sys.path[:0] = [str(HERE.parent/"rl_native"), str(HERE.parents[1]/"ora_sim"), str(HERE.parents[2])]
from hf_session import HFSession
from transformers.cache_utils import DynamicLayer, LinearAttentionLayer

TRAIN = [0.6, 20, 0.5, 0]
REV = "88b958391af7f29bcbbd166727d104d45391b713"
OUTER = ("turns", "prev_action", "repeat_slot", "next_temperature", "last_base_temperature", "chat_active")


def room():
    if shutil.disk_usage(ROOT).free < 200 << 30:
        raise RuntimeError("Less than 200 GiB remaining")
    if time.time() >= float(os.environ.get("PROBE_DEADLINE", "inf")):
        raise TimeoutError("Branch study wall limit")


def local(path):
    p = Path(path)
    assert p.is_absolute() and p.is_relative_to(ROOT) and p.resolve() == p
    return p


def write_tensor(path, obj):
    room()
    path = local(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.writing")
    with tmp.open("xb") as out:
        torch.save(obj, out)
    os.link(tmp, path)
    tmp.unlink()


def scale_gdn(cursor, alpha):
    """Replace recurrent tensors out of place. Caller must own the layer dicts.

    No detach: a window spanning a decay boundary has derivative alpha there.
    Even alpha=0 leaves the convolution state and the initialized flags intact.
    """
    alpha = float(alpha)
    if not 0. <= alpha <= 1.:
        raise ValueError("Invalid GDN decay")
    if alpha == 1.:
        return
    n = 0
    for layer in cursor.cache.layers:
        if type(layer) is LinearAttentionLayer:
            assert layer.is_recurrent_states_initialized[0] and layer.is_conv_states_initialized[0]
            layer.recurrent_states[0] = layer.recurrent_states[0] * alpha
            n += 1
    assert n == 24 and len(cursor._kv) == 8


def transfer(value, target):
    # No class instances in cache files. In particular, no pickled model, locks
    # or imported callables. Copy cropped slices without saving their backing KV.
    if isinstance(value, torch.Tensor):
        return value.detach().to(target, copy=True)
    if isinstance(value, dict):
        return {k: transfer(v, target) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(transfer(v, target) for v in value)
    if isinstance(value, torch.device):
        return value
    if value is None or isinstance(value, (int, float, str, bool, torch.dtype)):
        return value
    raise TypeError(f"Unexpected cache metadata {type(value)}")


def checked_tensors(cursor):
    count = 0
    for layer in cursor.cache.layers:
        if type(layer) is DynamicLayer:
            assert layer.get_seq_length() == cursor.resident_tokens > 0
            yield layer.keys
            yield layer.values
        else:
            assert type(layer) is LinearAttentionLayer
            assert layer.is_conv_states_initialized[0] and layer.is_recurrent_states_initialized[0]
            assert layer.has_previous_state[0]
            yield layer.conv_states[0]
            yield layer.recurrent_states[0]
        count += 1
    assert count == 32 and len(cursor._kv) == 8


def signature(cursor, outer=None):
    h = hashlib.sha256()
    h.update(json.dumps([cursor.turn, cursor.resident_tokens, cursor.next_position,
                         cursor.tokens, outer], sort_keys=True, allow_nan=False).encode())
    for value in checked_tensors(cursor):
        h.update(str((value.shape, value.dtype)).encode())
        h.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def restore(cursor, path):
    """Restore into a new, opened native session. Preserve the branch RNG seed."""
    assert cursor.turn == cursor.resident_tokens == cursor.next_position == 0
    data = torch.load(local(path), map_location="cpu", weights_only=True)
    assert data["revision"] == REV and 20 <= data["seed"] < 60
    for k in ("tokens", "turn", "resident_tokens", "next_position"):
        setattr(cursor, k, data[k])
    for layer, (kind, fields) in zip(cursor.cache.layers, data.pop("layers"), strict=True):
        assert kind == type(layer).__name__
        vars(layer).update(transfer(fields, cursor.device))
    assert cursor.turn == data["outer"]["turns"]
    # A real byte check guards against wrong snapshot order, cursor corruption
    # and accidental casting of the mixed BF16/FP32 recurrent and conv tensors.
    assert signature(cursor, data["outer"]) == data["signature"]
    return data


class Recorder(HFSession):
    """Native generation with branch sampling only when explicitly training."""

    def category(self, token):
        if token == self.protocol.think_token_id:
            return "think"
        if token == self.protocol.done_token_id:
            return "done"
        assert token in self.protocol.action_schedule[0]
        return "action"

    def greedy(self, logits):
        scores = logits.index_select(0, self._route)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite route logits")
        return self.category(int(self._route[scores.argmax()].item()))

    def _sample(self, logits, ids, rule, *, chat, guard):
        if ids and len(ids) % 64 == 0:
            room()
        if not self.train:
            return super()._sample(logits, ids, rule, chat=chat, guard=guard)
        assert not chat and guard is None and rule == TRAIN
        assert len(ids) == len(self.records)
        if not ids and self.scan:
            # Same prefill input, same cache *before* the intervention, same
            # per-turn generator state. Do not advance the live generator.
            ref = self.shadow if self.shadow is not None else logits
            gen = torch.Generator(device=self.device)
            gen.set_state(self._rng.get_state())
            baseline, _ = self.kernel.sample(ref, ids, gen)
            self.route0, self.route1 = self.greedy(ref), self.greedy(logits)
            self.sample0 = self.category(baseline)
            self.shadow = None
        token, record = self.kernel.sample(logits, ids, self._rng)
        if not ids and self.scan:
            self.sample1 = self.category(token)
            if self.scale == 1.:
                assert baseline == token and self.route0 == self.route1
        self.records.append(record)
        return token, False

    def counterfactual(self, prepared):
        from windows import _fork
        # Prefill on private GDN storage. DynamicLayer appends keys/values via cat.
        fork = _fork(self, detach=True)
        for layer in fork.cache.layers:
            if type(layer) is LinearAttentionLayer:
                layer.conv_states[0] = layer.conv_states[0].clone()
                layer.recurrent_states[0] = layer.recurrent_states[0].clone()
        positions = prepared.position_ids.reshape(3, -1) + self.next_position
        return fork._forward(prepared.input_ids.reshape(-1).to(self.device), positions.to(self.device),
                             pixel_values=prepared.pixel_values.to(self.device),
                             image_grid_thw=prepared.image_grid_thw.to(self.device)).clone()

    @torch.inference_mode()
    def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
        room()
        start = time.monotonic()
        assert not chat and not prefill and base is None and not evict
        assert force == (self.protocol.think_token_id if self.turn == 0 else None)
        self.route0 = self.route1 = self.sample0 = self.sample1 = None
        prev, pos, out0 = self.resident_tokens, self.next_position, self.tokens["engine_completion"]
        args = (prepared, rule, force, chat, guard, prefill, base, evict)
        details = {}
        if self.train:
            assert force is None and guard is None and rule == TRAIN
            self.shadow = self.counterfactual(prepared) if self.scan and self.scale != 1. else None
            scale_gdn(self, self.scale)
            self.records = []
            features = []
            if self.record:
                model = self.engine.model
                original = model.get_image_features

                def capture(*a, **kw):
                    result = original(*a, **kw)
                    v = result.pooler_output
                    features.append(v.detach() if torch.is_tensor(v) else torch.cat(tuple(v), dim=0).detach())
                    return result

                with patch.object(model, "get_image_features", capture):
                    result = super()._generate(*args)
            else:
                result = super()._generate(*args)
            kind, ids, fired = result
            assert not fired
            details = self.finish(prepared, kind, ids, prev, pos, out0, features)
            self.records.clear()
        else:
            assert not self.scan and self.scale == 1. and rule[:2] == [0., 10] and rule[3] == 25
            result = super()._generate(*args)
            kind, ids, fired = result
        row = dict(turn=self.turn, kind=kind, returned_ids=ids, resident=self.resident_tokens,
                   seconds=time.monotonic()-start, guarded=fired, sampling=rule, gdn_scale=self.scale,
                   scan=self.scan, route0=self.route0, route1=self.route1, sample0=self.sample0,
                   sample1=self.sample1, flip=self.route0 == "action" and self.route1 == "think",
                   sample_flip=self.sample0 == "action" and self.sample1 == "think", **details)
        with (self.path/"turns.jsonl").open("a") as output:
            print(json.dumps(row, allow_nan=False), file=output)
        self.rows.append(row)
        return result

    def finish(self, prepared, kind, returned, prev, pos, out0, features):
        from distribution import audit_turn
        count = self.tokens["engine_completion"] - out0
        extra = count - len(self.records)
        assert extra in (0, 1, 2)
        if extra:
            assert self.records[-1]["token"] == self.protocol.stop_token_id
            self.records.append(self.kernel.forced(self.cfg.newline_token_id, "newline"))
            if extra == 2:
                self.records.append(self.kernel.forced(self.terminal_id, "terminal"))
        emitted = [r["token"] for r in self.records]
        assert len(emitted) == count
        assert returned == (emitted[:5] if kind == "action" else
                            emitted[:-2] if kind == "text" else emitted)
        n = prepared.input_ids.numel()
        mask = audit_turn(self.kernel, self.records, n, None, kind)
        if self.record:
            # These are precisely HFSession._generate's prefill and consumed
            # suffix. The final token isn't consumed even if it's a sampled done.
            assert len(features) == 1
            ids = torch.cat((prepared.input_ids.cpu().reshape(-1), torch.tensor(emitted[:-1], dtype=torch.long)))
            p = prepared.position_ids.cpu().reshape(3, n) + pos
            first = int(p.max()) + 1
            positions = torch.cat((p, torch.arange(first, first+count-1).expand(3, -1)), dim=1)
            visual = features[0].to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
            assert visual.shape == (int((ids[:n] == self.cfg.image_token_id).sum()), self.cfg.hidden_size)
            assert self.resident_tokens == (prev if kind == "action" else prev + ids.numel())
            assert self.next_position == (pos if kind == "action" else first+count-1)
            packet = dict(turn=self.turn, kind=kind, seed=self.scenario, policy_seed=self.seed,
                          ids=ids, positions=positions, n_input=n, force=None, steps=self.records,
                          image_token_id=self.cfg.image_token_id, visual_features=visual,
                          image_grid_thw=prepared.image_grid_thw.detach().to("cpu", copy=True),
                          policy_token_mask=mask, evicted=kind == "action", resident_before=prev,
                          resident_after=self.resident_tokens, next_position_before=pos,
                          next_position_after=self.next_position, gdn_scale=self.scale)
            write_tensor(self.path/f"turn-{self.turn:04d}.pt", packet)
        channels = {}
        for name in ("think", "action", "done"):
            rows = [r for r in self.records if r["mask"] and r["channel"] == name]
            channels[name] = dict(token_count=len(rows), entropy_sum=sum(r["entropy"] for r in rows),
                                  logprob_sum=sum(r["lp"] for r in rows))
        assert sum(s["token_count"] for s in channels.values()) == sum(mask)
        return dict(n_input=n, consumed_ids=n+count-1, new_ids=count, policy_tokens=sum(mask), channels=channels)


class Policy:
    """Synchronous station-facing API around the original streaming turn loop."""
    def __init__(self):
        import adapters
        import canary_pool
        from ora.playground.presets import SIM

        room()
        gpu = os.environ["CUDA_VISIBLE_DEVICES"]
        assert gpu in ("1", "3", "4", "5", "6") and gpu == os.environ["MUJOCO_EGL_DEVICE_ID"]
        assert Path.cwd() == ROOT.parent and os.environ["HF_HUB_OFFLINE"] == "1"
        assert torch.cuda.device_count() == 1 and list(SIM) == [0., 10, .05, 25]
        self.gpu = int(gpu)
        if self.gpu != 1:
            _, total = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(23 * (1 << 30) / total, 0)
        canary_pool.activate_kernel()
        self.wrapper, self.p, self.cfg = adapters.load_model("gdn_only")
        self.model = self.wrapper.get_base_model()
        self.params = {k: v for k, v in self.wrapper.named_parameters() if v.requires_grad}
        assert len(self.params) == 240 and sum(v.numel() for v in self.params.values()) == 14180352
        self.wrapper.requires_grad_(False).eval()
        self.wrapper.base_model.disable_adapter_layers()
        self.runner = asyncio.Runner()
        self.session = self.engine = None
        self.digest = None
        self.clock = time.monotonic

    @torch.no_grad()
    def switch(self, adapter, digest):
        assert self.session is None and (adapter is None) == (digest is None)
        if adapter is None:
            self.wrapper.base_model.disable_adapter_layers()
        else:
            if digest != self.digest:
                path = local(adapter)
                assert path.stat().st_size < 128 << 20
                raw = path.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == digest
                state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                assert state.keys() == self.params.keys()
                for name, param in self.params.items():
                    t = state[name]
                    assert t.dtype == param.dtype == torch.float32 and t.shape == param.shape
                    assert torch.isfinite(t).all()
                for name, param in self.params.items():
                    param.copy_(state[name])
                self.digest = digest
            self.wrapper.base_model.enable_adapter_layers()
        self.wrapper.requires_grad_(False).eval()
        mods = [m for m in self.model.modules() if hasattr(m, "lora_A") and hasattr(m, "lora_B")]
        assert len(mods) == 120 and all(not m.merged and m.disable_adapters == (digest is None) for m in mods)
        torch.cuda.synchronize()

    def start(self, path, seed, policy_seed, prompt, *, snapshot=None, train=False,
              adapter=None, digest=None, record=True):
        from distribution import Kernel
        from ora.playground.presets import SIM
        from serving.sglang.serve import SglangSession

        room()
        path = local(path)
        assert path.is_dir() and not (path/"turns.jsonl").exists()
        assert not train or (snapshot is not None and 20 <= seed < 60 and policy_seed is not None)
        assert snapshot is None or 20 <= seed < 60
        assert type(seed) is int and (policy_seed is None or type(policy_seed) is int)
        started = self.clock()
        self.switch(adapter, digest)
        backend = SimpleNamespace(engine=self.model, policy=self.p, session_cfg=self.cfg, processor=None,
                                  prevent_repeats=not train, adaptive_action_temperature=not train,
                                  action_temperature_max=None if train else 1., force_opening_reasoning=True,
                                  default_sampling=list(TRAIN if train else SIM), fsq=self)
        context = SimpleNamespace(prompt=prompt, seed=policy_seed, session_id=path.name, debug_fields=False)
        self.session = s = SglangSession(backend, context)
        self.engine = b = Recorder(self.model, self.cfg, self.p.protocol, None,
                                   (self.p.terminal_id, self.p.terminal_b_id), s.session.session_id,
                                   policy_seed or 0)
        b.train, b.path, b.scenario, b.record = train, path, seed, record
        b.kernel = Kernel(self.p.protocol, self.p.terminal_b_id, self.p.newline_token_id, self.p.terminal_id)
        s.session = b
        self.runner.run(s._open())
        if snapshot is not None:
            frozen = restore(b, snapshot)
            assert frozen["seed"] == seed and frozen["prompt"] == s.prompt
            if not train:
                assert frozen["policy_seed"] == b.seed and adapter is None
            for name in OUTER:
                setattr(s, name, frozen["outer"][name])
        assert s.turns == b.turn
        meta = dict(adapter=str(adapter) if adapter is not None else None, digest=digest, enabled=digest is not None,
                    policy_pid=os.getpid(), gpu=self.gpu, seed=seed, policy_seed=policy_seed, effective_seed=b.seed,
                    load_s=self.clock()-started, train=train, snapshot=str(snapshot) if snapshot else None,
                    prefix_turns=b.turn, prefix_kv=b.resident_tokens, prefix_position=b.next_position)
        with (path/"loaded.json").open("x") as f:
            print(json.dumps(meta, allow_nan=False), file=f)
        return meta

    async def decode(self, ids):
        with torch.inference_mode():
            actions = self.p.decoder.decode(ids)
        assert actions.shape == (self.p.model_cfg.emitted_action_horizon, 20) and np.isfinite(actions).all()
        return actions

    async def _infer(self, images, state, scale, scan):
        from ora.inference.streaming.backend import BackendActionResult, BackendTaskDoneEvent, StreamingObservation
        from ora.robot.protocol import decode_jpeg_rgb
        s, b = self.session, self.engine
        b.scale, b.scan, b.rows = float(scale), bool(scan), []
        assert b.train or (b.scale == 1. and not b.scan)
        rgb = tuple(decode_jpeg_rgb(x, (450, 600, 3)) if isinstance(x, bytes) else x for x in images)
        assert len(rgb) == 3 and all(x.shape == (450, 600, 3) for x in rgb)
        while True:
            obs = StreamingObservation(observation_seq=b.turn, capture_time_ns=0, deadline_budget_ms=2000.,
                                       images=rgb, state=np.asarray(state, dtype=np.float32))
            actions = None
            done = False
            async for event in s.infer(obs):
                if isinstance(event, BackendActionResult):
                    actions = event.actions
                elif isinstance(event, BackendTaskDoneEvent):
                    done = True
            assert b.turn == s.turns
            if actions is not None or done:
                assert b.rows[-1]["kind"] == ("done" if done else "action")
                return actions, b.rows
            # A thinking turn reprocesses the same observation. A scheduled
            # perturbation belongs to the block's first turn only.
            b.scale, b.scan = 1., False

    def step(self, images, state, scale=1., scan=False):
        return self.runner.run(self._infer(images, state, scale, scan))

    def signature(self):
        return signature(self.engine, {k: getattr(self.session, k) for k in OUTER})

    def save(self, path):
        s, b = self.session, self.engine
        assert b.turn == s.turns and not b.train and 20 <= b.scenario < 60
        assert not json.loads((b.path/"loaded.json").read_bytes())["enabled"]
        assert b.rows[-1]["kind"] == "action"
        digest = self.signature()
        data = dict(revision=REV, seed=b.scenario, policy_seed=b.seed, prompt=s.prompt,
                    turn=b.turn, tokens=b.tokens.copy(), resident_tokens=b.resident_tokens,
                    next_position=b.next_position, outer={k: getattr(s, k) for k in OUTER},
                    layers=[(type(layer).__name__, transfer(vars(layer), "cpu")) for layer in b.cache.layers],
                    signature=digest)
        write_tensor(path, data)
        with local(path).open("rb") as f:
            return dict(sha256=hashlib.file_digest(f, "sha256").hexdigest(), turn=b.turn,
                        seed=b.scenario, signature=digest, resident=b.resident_tokens, position=b.next_position)

    def end(self):
        if self.session is not None:
            self.runner.run(self.session.close())
            self.session = self.engine = None

    def close(self):
        self.end()
        self.runner.close()
        self.p.encoder.close()
