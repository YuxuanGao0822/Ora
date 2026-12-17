"""Single-device, offline BF16 inference matching the image task input layout."""
import json
import os
from pathlib import Path
import random
import time

import torch
from transformers import Qwen3_5ForConditionalGeneration

from ora.data.types import BaseObservation
from ora.models.qwen3_5.adapter_utils import (
    create_qwen3_5_processor, encode_special_token_ids, encode_vision_boundary_token_ids,
)
from ora.models.qwen3_5.text_prefix import build_text_prefix
from ora.models.qwen3_vl.vision_utils import normalize_uint8_pixels

random.seed(42)
torch.manual_seed(42)
GPU = int(os.environ["ORA_PHYSICAL_GPU"])
GB = 2**30


def free():
    return torch.cuda.mem_get_info()[0] / GB


assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
shared = os.environ.get("ORA_SHARED") == "1"
cap = (23 if free() > 29 else 19.5) if shared else 32
reserve = 4.5 if shared else 14
assert free() > cap + (4.5 if shared else 3)
torch.cuda.set_per_process_memory_fraction(cap * GB / torch.cuda.mem_get_info()[1], 0)
root = Path("models/bf16-88b95839").resolve(strict=True)
repo = Path(os.environ["ORA_REPO"])
config = json.loads((root / "config.json").read_text())
cfg = json.loads((root / "ora_config.json").read_text())
proc = create_qwen3_5_processor(str(root), cfg["min_pixels"], cfg["max_pixels"])
tok, ip = proc.tokenizer, proc.image_processor
template = (repo / "ora/models/qwen3_5/chat_templates/qwen3_5.jinja").read_text()
special = encode_special_token_ids(tok)
end = special[1]
boundary = encode_vision_boundary_token_ids(tok)
cut = tok.get_vocab().get("<|action_0|>", len(tok))
assert cut == json.loads((root / "action_config.json").read_text())["token_layout"]["base_token_count"]
assert end == tok.eos_token_id == tok.convert_tokens_to_ids("<|im_end|>")
start = time.perf_counter()
model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
    str(root), local_files_only=True, token=False, trust_remote_code=False,
    use_safetensors=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    use_kernels=False, output_loading_info=True,
)
assert not any(info.get(k) for k in (
    "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"))
assert free() > cap + (4.5 if shared else 3)
model.eval().to("cuda:0")
torch.cuda.synchronize()
load_s = time.perf_counter() - start
mask = list(range(cut, model.config.text_config.vocab_size))


def checkrope(x, pos):
    actual, _ = model.model.get_rope_index(**{k: v for k, v in x.items() if k != "pixel_values"})
    assert torch.equal(actual, pos - pos.min())


@torch.inference_mode()
def run(x, budget):
    x = {k: v.to("cuda:0") for k, v in x.items()}
    x["pixel_values"] = normalize_uint8_pixels(
        x["pixel_values"], torch.bfloat16, tuple(ip.image_mean), tuple(ip.image_std))
    torch.cuda.synchronize()
    tick = time.perf_counter()
    out = model.generate(
        **x, do_sample=False, max_new_tokens=budget, num_beams=1, use_cache=True,
        return_dict_in_generate=False, eos_token_id=end, suppress_tokens=mask, pad_token_id=tok.eos_token_id)
    ids = out[0, x["input_ids"].numel():].tolist()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tick
    stopped = bool(ids) and ids[-1] == end
    assert all(t < cut for t in ids) and (stopped or len(ids) == budget)
    answer = tok.decode(ids[:-1] if stopped else ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(output=answer, n_out=len(ids), finish="stop" if stopped else "length", generate_s=round(elapsed, 6))
