# Ora BF16 research baseline

This directory contains a Transformers / SDPA adaptation of the [Ora evaluation workflows](../docs/workflows/evaluations.md) for a Linux Ampere machine. Keep scores separate from SGLang and TensorRT-LLM. The reference checkout is `a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da`. The scripts use one model per GPU and keep inference local.

## Runtime inputs

Set `ORA_REPO` to the absolute checkout path and `ORA_RUNTIME` to a separate writable runtime directory. Run commands from the runtime. Keep the following directories outside Git.

- `envs/ora-bf16` holds an isolated Python 3.12 environment with PyTorch 2.14.1+cu126, torchvision 0.29.1+cu126, Transformers 5.19.0, NumPy 2.3.5, Pillow 13.0.0, PyArrow 26.0.1 and PyYAML. Use compatible pinned dependencies. The inference scripts expect an existing environment.
- `models/bf16-88b95839` holds the unquantized [policy](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713). The model manifest includes official LFS SHA-256 and Git blob identities.
- `bin/mcq_extract.py` is the [fixed LMMS utility](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/a6f96fe9069e1054e27ebfc2863d6589987220a6/lmms_eval/tasks/_task_utils/mcq_extract.py). Its SHA-256 is checked before use.
- `home` and `tmp` hold process-specific caches and temporary files.

## Image benchmarks

```bash
cd "$ORA_RUNTIME" || exit 1
umask 077
mkdir -p home tmp data results
PY="$ORA_RUNTIME/envs/ora-bf16/bin/python"
IV="$ORA_REPO/research/ora_baseline"
"$PY" -IB "$IV/verify.py"
HF_ENDPOINT=https://hf-mirror.com "$PY" -IBu "$IV/fetch.py"
CUDA_VISIBLE_DEVICES="" "$PY" -IBu "$IV/check_data.py"
```

The endpoint defaults to the public Hugging Face Hub. The mirror is optional. The manifest pins all 26 evaluation shards, including the 400 ERQA examples. Downloads are anonymous and checked against Hub sizes and SHA-256 digests. Input validation also exercises prompt construction, image decoding and the scoring functions without loading a model.

Give each worker distinct tasks and a permitted GPU. For example, on a node with five available devices, run the following lines in separate shells with the same variables. The launcher samples free memory and utilization before loading. `--shared` enables a smaller allocator on low-utilization devices and can skip the 16-image regression if headroom is insufficient. A memory limit cannot reserve capacity for other jobs.

```bash
"$PY" -IBu "$IV/launch.py" --gpus 1 erqa emb cv
"$PY" -IBu "$IV/launch.py" --gpus 3 mmbench
"$PY" -IBu "$IV/launch.py" --gpus 4 blink
"$PY" -IBu "$IV/launch.py" --gpus 5 ocr mmmu
"$PY" -IBu "$IV/launch.py" --gpus 6 robo
```

Each task has a file lock, protocol metadata, ordered JSONL predictions, timing and memory measurements. An interrupted task can resume with the same code and dataset identities. A truncated line requires inspection. Completed tasks are skipped. Set `ORA_RESULTS` to a fresh directory for a different configuration. The report recognizes a previously verified ERQA run in `results/erqa400-bf16-v1` if `ORA_RESULTS` is unset.

```bash
"$PY" -IB "$IV/report.py"
"$PY" -IB "$IV/report.py" --out results/report-01
```

The report checks prediction hashes, row counts and score aggregation. It computes the nine-task macro average only after all 15,923 rows are verified. CV-Bench uses source weighting, BLINK uses sample weighting and MMBench requires every rotation of an item to be correct. MMMU records its seeded fallback and the score with guesses omitted. Raw predictions allow later rescoring. The flex tasks use Ora's checked-out utilities. The other task adapters follow the [pinned LMMS implementation](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/a6f96fe9069e1054e27ebfc2863d6589987220a6/lmms_eval/tasks). This is an independent evaluation runner. Numerical and parsing differences remain possible.

To verify answers against the original images and annotations, run a CPU-only replay. Each new run needs an unused output path. This also applies the pinned LMMS whitespace rule before grading, reports changed predictions, checks the prompts where available, and groups MMBench choices by their contents. Input and output directories remain separate.

```bash
CUDA_VISIBLE_DEVICES="" "$PY" -IBu "$IV/rescore.py" --out results/replay-01
ORA_RESULTS=results/replay-01 "$PY" -IB "$IV/report.py" --out results/audit-01
```

## Headless ABC bottle trial

Use the same runtime and `PY` as above. Stage the [pinned abc-rigor source archive](https://codeload.github.com/Tonghe-Zhang/abc-rigor/tar.gz/254140d84269579b9fda112be17b36b846449931) as `sim-v1/abc.tar.gz`. The setup verifies the extracted Git tree. The two virtual environments under `sim-v1` use hashes from the upstream ABC lock. The policy environment can import the existing BF16 packages through a local .pth file. Installation uses the Tsinghua PyPI mirror with official PyPI as fallback. Provide uv on PATH or via `UV_BIN`.

```bash
SIM="$ORA_REPO/research/ora_sim"
"$PY" -IBu "$SIM/setup.py" source station policy
ST="$ORA_RUNTIME/sim-v1/station/bin/python"
POL="$ORA_RUNTIME/sim-v1/policy/bin/python"
"$ST" -IBu "$SIM/assets.py"
"$ST" -IBu "$SIM/assets.py" --check
"$POL" -IBu "$SIM/serve.py" --check-imports
```

Choose an available physical GPU and ensure the EGL index maps to it. The commands below use one device, two unused loopback ports, the original ABC camera preset, lockstep simulation and environment seed 0. Use a fresh port pair if needed.

```bash
export CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
"$POL" -IBu "$SIM/serve.py" --check-policy
"$ST" -IBu "$SIM/trial.py" --num-chunks 3
"$ST" -IBu "$SIM/trial.py" --model-port 18395 --station-port 8895
```

The short trial only checks the pipeline. The full trial uses the official 768-chunk limit. Both write to new directories under `results`. The HF session retains recurrent state across actions and rolls back full-attention KV for transient action turns. RNG and kernel choices can differ from official serving. Each trial has one client and no physical robot interface. The other simulation tasks require additional assets and validation.

## All four simulation suites

Keep the station and model on the same GPU. The XML files for tabletop reasoning resolve assets relative to the station package, so stage a verified layout outside the checkout. The queue imports the upstream manifests, including the 2,304-chunk overrides for four ABC tasks and the 1,152-chunk reasoning budget.

```bash
"$ST" -IBu "$SIM/assets.py" --suite all --plan
"$ST" -IBu "$SIM/assets.py" --suite all
"$ST" -IBu "$SIM/assets.py" --suite all --check
"$ST" -IBu "$SIM/layout.py"
Q="$SIM/suite_queue.py"
OUT=results/abc-bf16-01
"$ST" -IBu "$Q" init --out "$OUT"
"$ST" -IBu "$Q" status --out "$OUT"
```

Use `init --adopt PATH_TO_FULL_BOTTLE_SEED_000_JSON` to reuse a verified full bottle trial. Each worker shares the queue and exclusively locks one GPU in it. Start one per available GPU, replacing the index below. Seed 0 covers the 104 tasks before subsequent seeds. The default port pair is 9180 and 19480 plus the device index. Only loopback is used.

```bash
GPU=1
CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_EGL_DEVICE_ID="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID \
  "$ST" -IBu "$Q" worker --out "$OUT" --gpu "$GPU"
```

The queue preserves trial attempts, reuses completed outcomes and retries infrastructure failures separately. The status command reports unfinished work and errors by suite. End-of-episode success is the primary metric. First and last observed success are auxiliary diagnostics, with missing observations reported separately. Restart a worker against the same plan after a host interruption.
