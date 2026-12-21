"""0N.1: check dispatch on one frozen GDN layer. Not a speed or parity test."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path.cwd()
P = ROOT / "followup-05-rl-native"
REPO = Path(__file__).resolve().parents[3]


def package(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def trace(name, original, hits):
    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        hits[name] += 1
        return result
    return traced


def main():
    assert __debug__ and os.geteuid() and ROOT.name == "ora-runtime"
    assert REPO.parent == P and Path(sys.prefix) == P / "venv-native"
    assert subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip() == sys.argv[1]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and shutil.disk_usage(P).free >= 200 * 2**30
    assert any(p.is_symlink() and p.readlink() == ROOT/"followup-01/job-1.lock"
               for p in Path("/proc/self/fd").iterdir())
    os.umask(0o077)
    report = P / f"preflight-{time.time_ns()}.json"
    out = dict(sha=sys.argv[1], packages={key:package(key) for key in (
        "torch", "torchvision", "transformers", "triton", "peft", "accelerate",
        "causal-conv1d", "fla-core", "flash-linear-attention", "flash-attn", "ninja", "einops",
        "scipy", "websockets", "msgpack")})
    print(report, out, flush=True)
    assert [out["packages"][k] for k in ("torch", "torchvision", "transformers", "triton")] == [
        "2.14.1+cu126", "0.29.1+cu126", "5.19.0", "3.8.0"]
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import Qwen3_5Config
        from transformers.cache_utils import DynamicCache
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        from safetensors import safe_open

        assert callable(get_peft_model) and LoraConfig(r=16, lora_alpha=32).r == 16
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (8, 0)
        out.update(peft_import=True, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        model = ROOT / "models/bf16-88b95839"
        cfg = Qwen3_5Config.from_pretrained(model, local_files_only=True, token=False).text_config
        assert cfg.layer_types[0] == "linear_attention" and cfg.layer_types.count("linear_attention") == 24
        names = ("causal_conv1d_fn", "causal_conv1d_update", "torch_chunk_gated_delta_rule",
                 "torch_recurrent_gated_delta_rule")
        out["hits"] = dict.fromkeys(names, 0)
        out["impl"] = {}
        for key in names:
            func = getattr(qwen, key)
            closure = inspect.getclosurevars(func).nonlocals
            impl = closure.get("implementation", func)
            out["impl"][key] = dict(module=impl.__module__, name=impl.__name__,
                                    dispatch=closure.get("is_new_implementation"))
        print(out["impl"], flush=True)
        out["hf_source_sha256"] = sha256(Path(qwen.__file__).read_bytes()).hexdigest()
        with torch.device("meta"):
            layer = qwen.Qwen3_5GatedDeltaNet(cfg, 0)
        with safe_open(model/"model.safetensors", framework="pt") as weights:
            keys = [k for k in weights.keys() if ".layers.0.linear_attn." in k]
            state = {k.split(".layers.0.linear_attn.")[1]: weights.get_tensor(k) for k in keys}
        layer.load_state_dict(state, strict=True, assign=True)
        layer.eval().requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)
        out["checked_tensors"] = len(state)
        cache = DynamicCache(config=cfg)
        torch.manual_seed(57)
        with ExitStack() as stack, torch.inference_mode():
            for name in names:
                stack.enter_context(patch.object(qwen, name, trace(name, getattr(qwen, name), out["hits"])))
            for n in (1054, 1, 917, 1):
                x = torch.randn([1, n, cfg.hidden_size], device="cuda", dtype=torch.bfloat16) * 0.1
                y = layer(x, cache_params=cache)
                assert x.shape == y.shape and torch.isfinite(y).all().item()
                print("layer_ok", n, tuple(y.shape), out["hits"], flush=True)
        assert all(out["hits"].values())
        out["finite"] = True
    finally:
        with report.open("x") as f:
            print(json.dumps(out, indent=2), file=f)
    print("PREFLIGHT_OK", flush=True)


if __name__ == "__main__":
    main()
