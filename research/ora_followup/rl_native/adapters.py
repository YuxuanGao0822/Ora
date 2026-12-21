"""Frozen native Ora backbone, with an optional projection-only LoRA.
Nothing in this module loads model code from the Hub or writes a checkpoint.
"""
from __future__ import annotations

import fcntl
from pathlib import Path
import os
import shutil
import subprocess
import sys

RT = Path("/data1/workspace/gaoyuxuan2/ora-runtime")
P = RT / "followup-05-rl-native"
BASE = RT / "models/bf16-88b95839"
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "research/ora_sim"), str(REPO / "research/ora_baseline")]

FULL = ("q_proj", "k_proj", "v_proj", "o_proj")
GDN = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
ARMS = ("all_lm", "full_attn_only", "gdn_only")


def check(sha):
    assert __debug__ and os.geteuid() and sys.flags.isolated and Path.cwd() == RT
    assert P.resolve() == P and REPO == P / "src"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"
    assert os.environ["HF_HUB_OFFLINE"] == "1" and shutil.disk_usage(P).free >= 200 << 30
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sha
    assert not subprocess.check_output(["git", "-C", REPO, "status", "--porcelain"])
    lock = RT / "followup-01/job-1.lock"
    fd, = (int(p.name) for p in Path("/proc/self/fd").iterdir() if p.is_symlink() and p.readlink() == lock)
    assert os.get_inheritable(fd)
    with lock.open() as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return fd
        raise RuntimeError("missing exclusive lock")


def projection_names(model, arm):
    import torch
    assert arm in ARMS
    layers = model.config.text_config.layer_types
    assert layers.count("full_attention") == 8 and layers.count("linear_attention") == 24
    result = []
    for i, kind in enumerate(layers):
        full = kind == "full_attention"
        if (full and arm == "gdn_only") or (not full and arm == "full_attn_only"):
            continue
        prefix = f"model.language_model.layers.{i}." + ("self_attn" if full else "linear_attn")
        expected = FULL if full else GDN
        actual = [k for k, v in model.get_submodule(prefix).named_modules() if isinstance(v, torch.nn.Linear)]
        assert set(actual) == set(expected), (prefix, actual)
        result.extend(f"{prefix}.{name}" for name in expected)
    return result


def attach(model, arm):
    import torch
    from peft import LoraConfig, get_peft_model
    names = projection_names(model, arm)
    expected = sum(16 * sum(model.get_submodule(k).weight.shape) for k in names)
    torch.manual_seed(61)
    cfg = LoraConfig(r=16, lora_alpha=32, target_modules=names, lora_dropout=0.,
                     init_lora_weights=True, bias="none", task_type="CAUSAL_LM")
    wrapper = get_peft_model(model, cfg, autocast_adapter_dtype=True).eval()
    trainable = {k: v for k, v in wrapper.named_parameters() if v.requires_grad}
    assert len(trainable) == 2 * len(names)
    assert all(".lora_" in k and "model.language_model.layers." in k for k in trainable)
    assert sum(v.numel() for v in trainable.values()) == expected
    assert all(v.dtype == torch.float32 for v in trainable.values())
    assert all(not v.detach().count_nonzero().item() for k,v in trainable.items() if ".lora_B." in k)
    print("LORA_READY", arm, len(names), expected, flush=True)
    return wrapper


def load_model(arm="all_lm"):
    from importlib import metadata
    from verify import verify
    assert Path.cwd() == RT and Path(sys.prefix).resolve() == P / "venv-native"
    assert BASE.resolve() == BASE
    verify()
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from ora.playground.presets import PRESETS
    from ora.rl.rollout.sglang_session import Qwen35SglangSessionCfg
    from serving.sglang.serve import Policy
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
    assert [metadata.version(x) for x in ("torch", "transformers", "peft", "triton", "fla-core",
                                           "causal-conv1d")] == [
        "2.14.1+cu126", "5.19.0", "0.22.0", "3.8.0", "0.6.2", "1.7.0"]
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    preset = PRESETS["abc-sim"]["serving"]
    p = Policy(BASE, max_input_tokens=preset["context"])
    cfg = Qwen35SglangSessionCfg(
        protocol=p.protocol, temperature=1.0, max_context_tokens=preset["context"],
        max_text_tokens=preset["max_text_tokens"], newline_token_id=p.newline_token_id,
        image_token_id=p.image_token_id, hidden_size=p.hidden_size, capture_visual_features=False)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(BASE), local_files_only=True, token=False, trust_remote_code=False,
        use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        use_kernels=False, output_loading_info=True)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if info.get(key):
            raise RuntimeError(f"Loading {key}: {str(info[key])[:240]}")
    model.requires_grad_(False).eval().to("cuda:0")
    assert model.config.text_config.vocab_size >= p.protocol.vocabulary_size
    assert p.protocol.done_token_id == 252173
    return (model if arm is None else attach(model, arm)), p, cfg
