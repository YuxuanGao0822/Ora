"""Private HF child for the micro-control probe. The action adapter lives at the station.

The prefill replaces the forced opening text turn with one native authored
turn. The model then routes freely on the same observation, as after normal
reasoning. Authored text never travels through the generated-text socket.
"""
from contextlib import aclosing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import time


PROBES = Path(__file__).resolve().parent.parent / "probes"
ARMS = {"zero", "zero_spatial", "micro", "micro_spatial", "prefill"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def authored_plan(guide):
    """Only rephrase the paired JSON in Stage 3's top-view guide, in the supplied order."""
    snippets = re.findall(r"`\{[^{}]+\}`", guide)
    require(snippets and len(snippets) % 2 == 0, "Incomplete spatial guide")
    require(guide == "Top-view placement guide. " + " ".join(snippets), "Unrecognized spatial guide")
    steps = []
    for src, dst in zip(snippets[::2], snippets[1::2], strict=True):
        a, b = json.loads(src[1:-1]), json.loads(dst[1:-1])
        require(a["camera"] == b["camera"] == "base_0_rgb" and "point_2d" in a,
                "Expected a top-view source location")
        label = a["label"].removesuffix(" now")
        require(a["label"] == label + " now", "Missing source label")
        if "path_2d" in b:
            require(b["label"] == label + " target endpoints" and len(b["path_2d"]) == 2,
                    "Rod source and target disagree")
            move = f"lay it flat along {dst} with the ends aligned"
        else:
            require("point_2d" in b and b["label"] == label + " target cell", "Cube source and target disagree")
            move = f"place it in the cell at {dst}"
        steps.append(f"I'll pick up the {label} at {src}, {move}, and release it.")
    return " ".join(steps)


def install(stock):
    # The older private launcher has loaded the stock policy and its dependencies.
    # Reuse its event handling unchanged, bypassing only its hard-coded job layout.
    del sys.modules["policy"]
    import policy as old
    import numpy as np
    import torch
    from ora.robot.protocol import decode_jpeg_rgb

    require(Path(old.__file__).resolve() == PROBES / "policy.py", "Wrong probe service")
    native = stock.SimulationSession
    old.install(stock)
    root = stock.RUNTIME / "followup-03-micro"
    active = Path(os.environ["ORA_PROBE_ACTIVE"])
    require(active.is_relative_to(root) and active.resolve() == active, "Unexpected micro job pointer")

    class OpeningHF(old.ProbeHF):
        """Inspect the first actual HF request, including any jointly consumed suffix."""

        def _generate(self, prepared, rule, force, chat, guard, prefill, base, evict):
            result = super()._generate(prepared, rule, force, chat, guard, prefill, base, evict)
            if self.turn == 1:
                require(not chat and not evict and prepared.image_grid_thw.shape == (3, 3),
                        "Expected a three-camera opening turn")
                pixels = prepared.pixel_values.detach().contiguous().view(torch.uint8).cpu().numpy()
                self.opening = dict(input_ids=prepared.input_ids.reshape(-1).tolist(),
                                    image_grid_thw=prepared.image_grid_thw.tolist(),
                                    patches_sha256=sha256(pixels.tobytes()).hexdigest(),
                                    force_id=force, prefill=prefill, sampling_rule=rule,
                                    resident_tokens=self.resident_tokens, rng_turn=0,
                                    engine_prompt_tokens=self.tokens["engine_prompt"])
            return result

    class MicroSession(stock.SimulationSession):
        def __init__(self, backend, context):
            native.__init__(self, backend, context)
            p = backend.policy
            require(p.protocol.done_token_id == old.DONE, "Unexpected Ora checkpoint protocol")
            self.session = OpeningHF(backend.engine, backend.session_cfg, p.protocol, None,
                                     (p.terminal_id, p.terminal_b_id), self.session.session_id, context.seed or 0)
            self.job = j = json.loads(active.read_text())
            self.arm, self.task, self.out = j["arm"], j["task"], Path(j["path"])
            require(self.arm in ARMS and self.arm == os.environ["ORA_PROBE_ARM"], "Unexpected arm")
            require(self.out.is_dir() and self.out.resolve() == self.out and self.out.is_relative_to(root),
                    "Invalid micro output path")
            if self.task.startswith("reasoning_pnp_"):
                require(context.seed == 10000 + j["seed"], "Unexpected policy seed")
            self.actions = self.rejects = 0
            self.checked = True
            self.spatial = self.plan = None
            if self.arm.endswith("_spatial") or self.arm == "prefill":
                guide = old.canonical_groundings(j["grounding"])
                require(guide == j["grounding"] and '"point_2d"' in guide, "Expected canonical Stage 3 guide")
                if self.arm == "prefill":
                    require(j["geometry"]["prompt"] == guide, "Guide and initial geometry disagree")
                    self.plan = authored_plan(guide)
                else:
                    self.spatial = guide
                    self.prompt += "\n" + self.spatial
            else:
                require(not j.get("grounding"), "Unexpected grounding in zero-information arm")

        def note(self, obs, event, **row):
            if event == "intervention":
                row.update(generated=False, source="external", input_log="opening_input.json")
            super().note(obs, event, **row)

        def check_observation(self, obs):
            require(obs.observation_seq == self.actions == self.turns == self.session.turn == 0,
                    "First model turn is not c0")
            with (self.out / "captures.jsonl").open() as f:
                initial = json.loads(next(f))
            require(initial["chunk"] == 0 and not obs.proprioception_noise, "Wrong opening observation")
            jpeg, rgb = [], []
            for side, image in zip(("top", "left", "right"), obs.images, strict=True):
                buf = (self.out / "frames" / f"0000-initial-{side}.jpg").read_bytes()
                jpeg.append(sha256(buf).hexdigest())
                require(np.array_equal(image, decode_jpeg_rgb(buf, (450, 600, 3))), "Opening RGB mismatch")
                rgb.append(sha256(image.tobytes()).hexdigest())
            require(jpeg == initial["rgb_sha256"], "Opening JPEG mismatch")
            return dict(observation_seq=obs.observation_seq, capture_time_ns=obs.capture_time_ns,
                        jpeg_sha256=jpeg, decoded_rgb_sha256=rgb, state20=obs.state.tolist(),
                        state_sha256=sha256(obs.state.tobytes()).hexdigest())

        def verify_input(self, sample, suffix=()):
            hf = self.session.opening
            ids = hf["input_ids"]
            require(hf["prefill"] == bool(suffix) and len(ids) == hf["engine_prompt_tokens"],
                    "Unexpected opening prefill or consumed token count")
            require(hf["force_id"] == self.backend.policy.protocol.think_token_id, "Wrong opening route")
            decode = self.backend.policy.tokenizer.decode
            prefix = decode(ids[:len(ids)-len(suffix)], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False)
            require(self.prompt in prefix, "Task instruction absent from HF input")
            if suffix:
                require(ids[-len(suffix):] == list(suffix) and self.session.resident_tokens == len(ids),
                        "Native prefill suffix not committed")
                require(self.plan in decode(list(suffix), skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False), "Assistant text changed")
                require(self.job["grounding"] not in prefix, "Guide also injected into user instruction")
            record = dict(task=self.task, seed=self.job["seed"], arm=self.arm, **sample, **hf,
                          original_prompt=self.context.prompt, effective_prompt=self.prompt,
                          assistant_prefill=self.plan, assistant_token_ids=list(suffix),
                          verified=True, generated=False)
            with (self.out / "opening_input.json").open("x") as f:
                json.dump(record, f, ensure_ascii=False, allow_nan=False)

        async def infer(self, observation):
            sample = self.check_observation(observation) if not self.turns else None
            if sample and self.plan:
                start = time.monotonic_ns()
                self.backend.tick()
                suffix = await self.prefill_assistant(old.StreamingAssistantPrefill(
                    request_id="opening-plan", reasoning=self.plan, author="external-spatial-plan",
                    observation=observation))
                require(self.turns == self.session.turn == 1 and self.actions == 0,
                        "Prefill was not one assistant turn")
                self.verify_input(sample, suffix)
                self.note(observation, "intervention", trigger="opening", channel="assistant_prefill",
                          metrics=self.capture(), token_id=None, text=self.plan, token_ids=suffix,
                          privileged=True, start_ns=start, duration_ms=(time.monotonic_ns() - start) / 1e6)
                sample = None
            async with aclosing(super().infer(observation)) as stream:
                async for event in stream:
                    if sample is not None:
                        self.verify_input(sample)
                        sample = None
                    yield event

    stock.SimulationSession = MicroSession


if __name__ == "__main__":
    # Only this private child runs the Stage 3 launcher. Its deferred
    # 'from policy import install' invokes our adapter after stock imports.
    sys.path.insert(0, str(PROBES))
    import serve as launcher
    require(Path(launcher.__file__).resolve() == PROBES / "serve.py" and "policy" not in sys.modules,
            "Ambiguous policy launcher")
    sys.modules["policy"] = sys.modules[__name__]
    launcher.main()
