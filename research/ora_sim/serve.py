"""Single-station ABC policy service using the verified BF16 export, offline.

Use ORA_RUNTIME/sim-v1/policy/bin/python -B and select one GPU before starting.
ORA_RUNTIME defaults to the working directory. Set ORA_REPO for an external copy.
The CLI only accepts the ABC simulator's loopback client and serves one trial by
default. No SGLang scheduler, speculative drafter or hardware bridge is started.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import stat
import sys
import time

if sys.platform != "linux" or os.geteuid() == 0 or sys.version_info[:2] != (3, 12):
    raise RuntimeError("Use Linux Python 3.12 as a non-root user")

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("ORA_REPO") or HERE.parents[1]).expanduser().resolve(strict=True)
RUNTIME = Path(os.environ.get("ORA_RUNTIME") or Path.cwd()).expanduser().resolve(strict=True)
SIM_DIR = RUNTIME / "sim-v1"
if not (REPO / "serving/sglang/serve.py").is_file() or not (HERE / "hf_session.py").is_file():
    raise RuntimeError("Expected a complete Ora checkout and hf_session.py next to this script")
if RUNTIME in (REPO, Path("/")) or not SIM_DIR.is_dir() or SIM_DIR.is_symlink():
    raise RuntimeError("Set ORA_RUNTIME to a separate runtime containing sim-v1/")
if Path(sys.prefix).resolve() != SIM_DIR / "policy" or sys.prefix == sys.base_prefix:
    raise RuntimeError(f"Use the policy virtual environment at {SIM_DIR / 'policy'}")
cache = SIM_DIR / "policy-cache"
if cache.is_symlink():
    raise ValueError(f"Unexpected cache symlink at {cache}")
os.umask(0o077)
sys.dont_write_bytecode = True
os.environ.update(
    XDG_CACHE_HOME=str(cache),
    HF_HOME=str(cache / "huggingface"),
    TORCH_HOME=str(cache / "torch"),
    TRITON_CACHE_DIR=str(cache / "triton"),
    TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_PROGRESS_BARS="1",
    TOKENIZERS_PARALLELISM="false",
)

sys.path[:0] = [str(REPO), str(HERE)]

import numpy as np
import torch
from transformers import Qwen3_5ForConditionalGeneration

from ora.inference.checkpoint import policy_precision
from ora.inference.streaming.backend import StreamingObservation
from ora.inference.streaming.server import StreamingInferenceServer, StreamingServerCfg
from ora.playground.presets import PRESETS, SIM
from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
from serving.sglang.serve import CAMERAS, EMBODIMENT, Policy, SglangSession

HOST = "127.0.0.1"
GIB = 1 << 30
PRESET = PRESETS["abc-sim"]
SHAPES = tuple((*map(int, size.split("x")), 3) for size in PRESET["camera_shapes"])


class SimulationSession(SglangSession):
    """Reuse Ora's action routing, repeat guard, FSQ and prompt-update handling."""

    def __init__(self, backend, context):
        from hf_session import HFSession

        super().__init__(backend, context)
        p = backend.policy
        # The parent constructor only builds a descriptor. Replace it before open().
        self.session = HFSession(
            backend.engine, backend.session_cfg, p.protocol, None,
            (p.terminal_id, p.terminal_b_id), self.session.session_id, context.seed or 0,
        )

    async def infer(self, observation):
        self.backend.tick()
        async for event in super().infer(observation):
            yield event

    async def infer_chat(self, chat):
        self.backend.tick()
        async for event in super().infer_chat(chat):
            yield event


class SimulationBackend:
    supports_decode_options_override = True
    supports_chat_attachments = False
    supports_proprioception_options = True
    force_opening_reasoning = True
    prevent_repeats = True
    adaptive_action_temperature = True
    action_temperature_max = 1.0
    default_sampling = SIM
    processor = None

    def __init__(self, model, policy, session_cfg, args):
        self.engine = model
        self.policy = policy
        self.session_cfg = session_cfg
        self.station_id = f"pg{args.station_port}"
        self.fsq = self
        self.started = 0
        self.limit = args.episodes
        self.finished = asyncio.Event()
        self.last_activity = time.monotonic()

    def tick(self):
        self.last_activity = time.monotonic()
        if torch.cuda.mem_get_info()[0] < 6 * GIB:
            raise RuntimeError("Insufficient GPU headroom to continue this trial")

    async def open_session(self, context):
        if context.robot_id != self.station_id or context.action_space_id != EMBODIMENT:
            raise ValueError("Expected the configured ABC evaluation station")
        if self.started >= self.limit:
            raise RuntimeError("Trial count reached")
        self.tick()
        session = SimulationSession(self, context)
        self.started += 1
        print("ABC trial", self.started, "seed", context.seed, flush=True)
        return session

    async def decode(self, ids):
        # The upstream policy exposes the GPU decoder used as the CPU pool's reference.
        with torch.inference_mode():
            actions = self.policy.decoder.decode(ids)
        if actions.shape != (self.policy.model_cfg.emitted_action_horizon, 20) or not np.isfinite(actions).all():
            raise RuntimeError("Invalid action chunk")
        return actions


class SimulationServer(StreamingInferenceServer):
    async def _handle_admitted_client(self, websocket):
        b = self._backend
        prior = b.started
        try:
            await super()._handle_admitted_client(websocket)
        finally:
            if b.started > prior:
                b.last_activity = time.monotonic()
                print("ABC disconnected", b.started, "peak allocated GiB",
                      round(torch.cuda.max_memory_allocated() / GIB, 3), "peak reserved GiB",
                      round(torch.cuda.max_memory_reserved() / GIB, 3), flush=True)
                if b.started >= b.limit:
                    b.finished.set()


def session_config(policy):
    return Qwen35SglangSessionCfg(
        protocol=policy.protocol, temperature=1.0,
        max_context_tokens=PRESET["serving"]["context"], max_text_tokens=PRESET["serving"]["max_text_tokens"],
        newline_token_id=policy.newline_token_id, image_token_id=policy.image_token_id,
        hidden_size=policy.hidden_size, capture_visual_features=False,
    )


def make_server(policy, backend, args):
    cfg = policy.model_cfg
    state = policy.norm_stats.state
    processor = policy.adapter.processor.image_processor

    def image_tokens(shape):
        if shape not in SHAPES:
            raise ValueError("Only ABC preset camera sizes are accepted")
        return processor.get_number_of_image_patches(shape[0], shape[1], {}) // processor.merge_size**2

    # The official suite declares its camera shapes on every start_episode, so
    # the streaming server requires the image token budget even for a fixed rig.
    config = StreamingServerCfg(
        checkpoint_sha256="ora-bf16-88b958391af7f29bcbbd166727d104d45391b713",
        config_sha256=hashlib.sha256((policy.checkpoint / "ora_config.json").read_bytes()).hexdigest(),
        server_id="ora-abc-transformers-bf16", camera_keys=CAMERAS, camera_shapes=SHAPES,
        state_dim=len(state["q01"] if "q01" in state else state["mean"]),
        action_space_id=EMBODIMENT, action_horizon=cfg.emitted_action_horizon, action_dim=20,
        replan_stride=cfg.trained_replan_stride, action_start_offset_steps=cfg.trained_action_start_offset_steps,
        max_context_tokens=backend.session_cfg.max_context_tokens, host=HOST, port=args.port, max_image_tokens=4096,
    )
    return SimulationServer(backend, config, image_tokens=image_tokens)


async def verify_policy(policy, backend, config):
    rng = np.random.default_rng(42)
    obs = StreamingObservation(
        observation_seq=0, capture_time_ns=0, deadline_budget_ms=2000,
        images=tuple(rng.integers(0, 256, shape, dtype=np.uint8) for shape in SHAPES),
        state=np.zeros(config.state_dim, dtype=np.float32),
    )
    lengths = []
    for prompt in ("Put the plastic bottles in the bin.", None, None):
        turn = await asyncio.to_thread(policy.prepare_gpu, obs, prompt)
        n = turn.input_ids.numel()
        if turn.position_ids.shape != (3, n) or turn.image_grid_thw.shape != (3, 3):
            raise RuntimeError("Unexpected multimodal prefix layout")
        if turn.pixel_values.dtype != torch.bfloat16 or not torch.isfinite(turn.pixel_values).all():
            raise RuntimeError("Invalid camera input")
        lengths.append(n)
    schedule = policy.protocol.action_schedule
    chunk = await backend.decode([slot[0] for slot in schedule])
    print("ABC_POLICY_OK", json.dumps(dict(camera_shapes=SHAPES, state_dim=config.state_dim,
          prefix_lengths=lengths, slots=len(schedule), action_shape=list(chunk.shape))), flush=True)


def load_model(checkpoint, limit):
    model, report = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(checkpoint), local_files_only=True, token=False, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_kernels=False, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if report.get(key):
            raise RuntimeError(f"Model loading issue {key}: {str(report[key])[:240]}")
    if torch.cuda.mem_get_info()[0] < (limit + 4) * GIB:
        raise RuntimeError("GPU headroom changed while loading weights")
    return model.eval().to("cuda:0")


async def run(policy, args):
    backend = SimulationBackend(None, policy, session_config(policy), args)
    server = make_server(policy, backend, args)
    await verify_policy(policy, backend, server.config)
    if args.check_policy:
        return
    from hf_session import HFSession  # noqa: F401

    backend.engine = load_model(policy.checkpoint, args.memory_gib)
    if backend.engine.config.text_config.vocab_size < policy.protocol.vocabulary_size:
        raise RuntimeError("HF vocabulary smaller than action vocabulary")
    torch.cuda.synchronize()
    async with server.serve():
        backend.tick()
        if args.exit_on_stdin_eof:
            # Only the private multi-trial worker passes a dedicated input pipe.
            # Its EOF (including parent exit) closes this server's own context.
            loop = asyncio.get_running_loop()
            fd = sys.stdin.fileno()
            if not stat.S_ISFIFO(os.fstat(fd).st_mode):
                raise ValueError("--exit-on-stdin-eof requires a private pipe")

            def parent_ready():
                if not os.read(fd, 1):
                    loop.remove_reader(fd)
                    backend.finished.set()

            loop.add_reader(fd, parent_ready)
        print("OMNI_READY", HOST, args.port, "station", args.station_port, "episodes", args.episodes, flush=True)
        while not backend.finished.is_set():
            remaining = args.idle_timeout - (time.monotonic() - backend.last_activity)
            if remaining <= 0:
                raise TimeoutError("No ABC activity within the requested timeout")
            try:
                await asyncio.wait_for(backend.finished.wait(), remaining)
            except TimeoutError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18393)
    parser.add_argument("--station-port", type=int, default=8893)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--idle-timeout", type=int, default=900)
    parser.add_argument("--memory-gib", type=int, default=32)
    parser.add_argument("--exit-on-stdin-eof", action="store_true", help=argparse.SUPPRESS)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-imports", action="store_true")
    checks.add_argument("--check-policy", action="store_true")
    args = parser.parse_args()
    if not (1024 <= args.port <= 65535 and 1024 <= args.station_port <= 65535 and args.port != args.station_port):
        parser.error("Use two distinct nonprivileged ports")
    if min(args.episodes, args.idle_timeout) < 1 or not 24 <= args.memory_gib <= 48:
        parser.error("Positive episode count, positive timeout and 24 to 48 GiB memory limit required")
    if args.check_imports:
        import msgpack
        import scipy
        import websockets
        from ora.inference.qwen3_5_trt_chat import _load_chat_cfg  # noqa: F401
        from ora.inference.streaming import trt_backend, proprioception  # noqa: F401
        from ora.models.qwen3_5_action import Qwen3_5ActionModelAdapter  # noqa: F401

        print("ABC_IMPORTS_OK", torch.__version__, scipy.__version__, msgpack.__version__, websockets.__version__)
        return
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not args.check_policy:
        with socket.socket() as sock:
            sock.bind((HOST, args.port))
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select exactly one BF16 GPU in CUDA_VISIBLE_DEVICES")
    free, total = torch.cuda.mem_get_info()
    limit = 3 if args.check_policy else args.memory_gib
    if free < (limit + 5) * GIB:
        raise RuntimeError("Insufficient free GPU memory for policy")
    torch.cuda.set_per_process_memory_fraction(limit * GIB / total, 0)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    checkpoint = RUNTIME / "models/bf16-88b95839"
    if checkpoint.resolve() != checkpoint or not checkpoint.is_dir():
        raise ValueError(f"Expected the verified BF16 checkpoint directory at {checkpoint}")
    for required in ("config.json", "ora_config.json", "norm_stats.json", "model.safetensors"):
        if not (checkpoint / required).is_file():
            raise FileNotFoundError(checkpoint / required)
    if policy_precision(checkpoint) not in ("bf16", None):
        raise RuntimeError("Expected the unquantized BF16 checkpoint")
    policy = Policy(checkpoint, max_input_tokens=PRESET["serving"]["context"])
    try:
        asyncio.run(run(policy, args))
    finally:
        policy.encoder.close()


if __name__ == "__main__":
    main()
