"""Frame-pack transport for Ora's unchanged native video-chat implementation.

Only decoding is replaced: frames are already uint8 RGB from the robot camera.
The sampling and resize equations match decode_chat_video's strict branch.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from time import perf_counter

import numpy as np
import torch

from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES, plan_chat_video

TOKEN_BUDGET = 6144
FPS = 6.0


def frame_video(frames, cfg, *, token_budget=TOKEN_BUDGET, max_resolution=None):
    from torchvision.transforms.v2.functional import InterpolationMode, resize

    if frames.dtype != torch.uint8 or frames.ndim != 4 or frames.shape[1] != 3 or not len(frames):
        raise ValueError("Expected nonempty uint8 TCHW frame pack")
    count, _, height, width = frames.shape
    duration = count / FPS
    plan = plan_chat_video(cfg.video_token_estimator(), stream_start=0., duration=duration,
                           source_fps=FPS, width=width, height=height, token_budget=token_budget,
                           source_frame_count=count, max_decoded_bytes=DEFAULT_MAX_DECODED_BYTES,
                           max_fps=FPS, max_resolution=max_resolution)
    if plan.frames == count:
        indices = list(range(count))
    else:
        times = ([duration / 2] if plan.frames == 1 else
                 [i * ((duration - 1 / FPS) / (plan.frames - 1)) for i in range(plan.frames)])
        # The displayed frame owns [PTS_i, PTS_{i+1}), as get_frames_played_at.
        pts = np.arange(count, dtype=np.float64) / FPS
        indices = (np.searchsorted(pts, times, side="right") - 1).clip(0, count-1).tolist()
    selected = frames[indices]
    if plan.resize_to is not None and tuple(selected.shape[-2:]) != plan.resize_to:
        selected = resize(selected, list(plan.resize_to), interpolation=InterpolationMode.BICUBIC,
                          antialias=True)
    timestamps = (torch.tensor(indices, dtype=torch.float64) / FPS).to(torch.float32)
    timestamps[0].clamp_(min=0.)
    video = dict(type="video", window=(0., duration), frames=selected,
                 timestamps=timestamps, fps=plan.frames / duration)
    audit = dict(plan=asdict(plan), source_frames=count, duration=duration, source_fps=FPS,
                 sampled_indices=indices, sampled_timestamps=timestamps.tolist(),
                 sampled_frame_sha256=hashlib.sha256(selected.numpy().tobytes()).hexdigest(),
                 video_token_budget=token_budget, max_fps=FPS)
    return video, audit


async def inject(ora, frame, bank_entry, root):
    """Delegate segmentation, normalization, base/evict/prefill and chat to Ora.

    The instance-local encoder shim supplies an already decoded VideoContent.
    No frozen source is patched, and the original method is restored in finally.
    """
    from ora.data.types import BaseObservation, Message, TextContent
    from ora.inference.streaming.backend import StreamingChat, StreamingObservation
    from ora.models.qwen3_vl_action.action_content import convert_state_content
    from ora.robot.protocol import ChatAttachment, decode_jpeg_rgb

    p, hf = ora.backend.policy, ora.stream.session
    with np.load(root / bank_entry["video_path"], allow_pickle=False) as pack:
        frames = torch.from_numpy(pack["frames"])
    video, audit = frame_video(frames, p.adapter.cfg)
    images = tuple(decode_jpeg_rgb(x, shape) for x, shape in zip(frame["images"], ora.native.SHAPES, strict=True))
    obs = StreamingObservation(0, 0, 2000., images, np.asarray(frame["state"], dtype=np.float32))
    # This nonempty descriptor selects the official media branch; it is never decoded.
    chat = StreamingChat("follow the demo", obs, ChatAttachment("video", "experience.npz", b"frame-pack"))
    encoder = p.encoder
    original_prepare, original_generate = encoder.prepare_media_chat, hf.generate
    segments = []

    def prepare(bound_chat, *, prompt, token_budget):
        content = encoder._observation_content(bound_chat.observation)
        content = convert_state_content([Message(role="user", content=content)], p.adapter._state_tokenizer,
                                        p.adapter.cfg.state_norm_type)[0]["content"]
        text = f"{prompt}\n{bound_chat.text}" if prompt else bound_chat.text
        observation = BaseObservation(kind="vlm", messages=[Message(role="user", content=[
            *content, video, TextContent(type="text", text=text)])])
        prepared = p.adapter.prepare_text_prefix(observation, enable_thinking=bound_chat.enable_thinking)
        if not p.adapter.cfg.eviction:
            raise RuntimeError("Checkpoint does not enable native video eviction")
        ids = prepared["input_ids"]
        actual_video = int((ids == p.video_token_id).sum())
        if ids.numel() > token_budget or actual_video > TOKEN_BUDGET:
            raise RuntimeError("Video prefix exceeds the declared context or video budget")
        audit.update(video_tokens=actual_video, total_prefix_tokens=ids.numel(),
                     video_grid_thw=prepared["video_grid_thw"].tolist(),
                     effective_prompt=text, checkpoint_eviction=True)
        return prepared

    async def generate(prepared, rule, **kwargs):
        before, start = hf.resident_tokens, perf_counter()
        result = await original_generate(prepared, rule, **kwargs)
        segments.append(dict(input_tokens=prepared.input_ids.numel(), before=before,
                             after=hf.resident_tokens, next_position=hf.next_position,
                             kv_lengths=[int(x.get_seq_length()) for x in hf._kv],
                             prefill=kwargs.get("prefill", False), evict=kwargs.get("evict", False),
                             base=kwargs.get("base"), chat=kwargs.get("chat", False),
                             elapsed_ms=1000 * (perf_counter()-start)))
        return result

    start = perf_counter()
    encoder.prepare_media_chat, hf.generate = prepare, generate
    try:
        async for _ in ora.stream.infer_chat(chat):
            pass
    finally:
        encoder.prepare_media_chat, hf.generate = original_prepare, original_generate
    audit.update(segments=segments, opening_chat_ms=1000*(perf_counter()-start),
                 video_prefill_ms=sum(s["elapsed_ms"] for s in segments if s["prefill"]),
                 resident_after_prefill=segments[-1]["before"], resident_after_chat=hf.resident_tokens,
                 peak_allocated_gib=torch.cuda.max_memory_allocated() / (1 << 30),
                 peak_reserved_gib=torch.cuda.max_memory_reserved() / (1 << 30))
    if not any(s["evict"] for s in segments) or not segments[-1]["chat"] or segments[-1]["evict"]:
        raise RuntimeError("Expected evicted intermediate video patches and kept generation tail")
    for s in segments:
        if s["evict"] and s["before"] != s["after"]:
            raise RuntimeError("Intermediate video K/V was not evicted")
        if s["kv_lengths"] != [s["after"]] * 8:
            raise RuntimeError("Native K/V resident-length mismatch")
    return audit
