# Research Task: Tiered Experience-Augmented ICL on Ora Native ABC Benchmark

## 0. Critical Empirical Alert from `lifelong-exp-roma` T1-collect (Just Observed 14:39 CST)
- On identical 80 paired episodes of `load_plates_into_dish_rack` under frozen `Ora-BF16`:
  - `A2` (no prefix, native User Prompt): **`46 / 80` (57.5%)**
  - `A4` (200-token experience prefix prepended to **User Prompt**): **`30 / 80` (37.5%, −20.0 pp drop!)**
- Combined with `followup-02` (user-channel hint `2/20 → 1/20`) vs `followup-03` (Assistant `<think>` prefill `d_knapsack 3/10 → 10/10`, `a_rotate_90 7/15 → 14/15`), **do NOT blindly stuff a bloated experience block into the User Prompt for `B3`!**
- Instead, implement **Assistant `<think>` opening continuation prefill** as the primary `cot_injector.py` mechanism (pre-filling concise retrieved experiences inside `t=0` `<think>` *without* closing `</think>`, letting Ora continue and finish its own scene-grounded CoT before emitting native 30 Hz actions), and verify in the brief 3-task sanity check (`1` task per tier, `3` seeds) that `<think>` continuation preserves healthy behavior and does not trigger the User-Prompt crash (compare `cot` vs `user` briefly on the sanity check and lock the cleaner channel for the full 9-task matrix).
- `lifelong-exp-roma` has already exited cleanly and GPUs `1, 3, 4, 5, 6` are all idle and reserved at `79,872 MiB`.

## 1. Objective & Hard Scope
Implement and evaluate a simple, completely training-free Experience-driven Lifelong Memory system for frozen `Ora-BF16` (`/data1/workspace/gaoyuxuan2/ora-runtime/models/bf16-88b95839`) on the unmodified official `abc_crank` suite (`/data1/workspace/gaoyuxuan2/ora-runtime/sim-v1/abc-rigor`).

The method consists ONLY of 4 clean modules under `research/lifelong_memory/icl/`:
1. `experience_bank.py` — Persistent JSONL Experience Bank.
2. `experience_writer.py` — Episode-end Experience Card generator.
3. `experience_retriever.py` — Task-filtered frozen Top-3 Retriever.
4. `cot_injector.py` — Initial CoT context injector (plus `lifelong_runner.py` & reporting).

**Strictly DO NOT implement**: Outcome Predictor, Memory Encoder/Adapter, CTE, GRU, FSQ Candidate Reranking, GRPO, DPO, LoRA, RSI Improver, new simulator tasks, or any physical randomization.

**Compute & Infra**:
- Use ONLY authorized GPUs `1, 3, 4, 5, 6` via `/data1/workspace/gaoyuxuan2/ora-runtime/followup-01/run_card.py` (15-lane lockstep concurrency).
- NEVER modify or stop `reserve_v2.py`.
- Runtime output directory: `/data1/workspace/gaoyuxuan2/ora-runtime/lifelong-icl-v1/`.
- Reset Ora's 24L GDN and 8L Full-Attention KV cleanly at every episode boundary (verified via `policy.py` style check).

## 2. Fixed 9-Task Three-Regime Matrix (Native `abc_crank`, Zero Modifications)

- **Tier 1 (Regime A — Learning from Failure, Failure-only Bank)**
  - `set_up_chess_pieces_on_board` (0%)
  - `hang_mug_on_mug_rack` (5%)
  - `multi_drawer_search` (15%)
  - Policy: ONLY failed support episodes enter the bank. Summarize observed attempted behavior and observed failure; NEVER fabricate unverified successful solutions.

- **Tier 2 (Regime B — Learning from Success & Failure, Mixed Bank)**
  - `sweep_away_paper_scraps_from_table` (35%)
  - `load_plates_into_dish_rack` (40%)
  - `sort_nuts_and_bolts` (75%)
  - Policy: Retain both successful and failed experiences.

- **Tier 3 (Regime C — Learning from Success, Success-only Bank)**
  - `turn_mug_right_side_up` (90%)
  - `inhand_transfer_item_to_other_side` (95%)
  - `put_plastic_bottles_in_bin` (100%)
  - Policy: ONLY successful support episodes enter the bank, focusing on efficient procedures without degrading success rate.

Do not swap tasks or modify simulator physics, budgets, or official success criteria.

## 3. Experience Bank & Anti-Hallucination Writer
- Persist per-task JSONL banks (independent per task; no cross-task retrieval in this first study).
- Each Experience Card contains:
  - `experience_id`, `task_id`, `source_episode`, `situation`, `attempted_action`, `observed_outcome`, `lesson`, `applicability`, `outcome_type`, plus frozen retrieval key (task text + initial 3-view RGB pooled ViT feature).
- Extract 1–2 concise cards per episode (~60–100 tokens each, keeping Top-3 total injected prefix compact ≤ 260 tokens).
- **Anti-hallucination rule**: Use ONLY observable episode evidence (task instruction, Ora's real opening/key/final `<think>` text, binary task success, `first_success_chunk`, total chunks, observable arm/gripper motion summary, and sampled initial/final keyframes). Generate cards with frozen `Ora-BF16` using **`enable_thinking=False`** (preventing robot `<think>` hijacking). Strictly separate observed facts (`observed_outcome`) from inferred advice (`lesson`). Never access hidden simulator states, oracle poses, or privileged physics.

## 4. Retrieval & CoT Injection
- Retrieve ONCE at episode start (`t=0`), filtered by `task_id` and ranked by frozen visual/context cosine similarity (Top-3, no trained retriever).
- Primary mechanism: inject retrieved Top-3 compact experiences inside the `t=0` Assistant `<think>` opening prefix (without closing `</think>`, letting Ora continue and complete its own scene-grounded CoT before emitting native 30 Hz actions).
- In the brief 3-task sanity check (1 task per tier, 3 seeds each), verify clean card quality, confirm `<think>` continuation vs User-Prompt injection behavior, and lock the cleaner/stronger channel before launching the full 9-task study.

## 5. Four Experimental Arms & Matched Controls
Run all 4 arms live under the exact same runtime, Ora checkpoint, action codec, seeds, and budget (do NOT reuse old historical logs as B0 so latency/timing is strictly apples-to-apples):
- **`B0`: Fresh Ora** (no memory; untouched native behavior).
- **`B1`: Generic Advice** (fixed task-agnostic manipulation advice with matched token budget & injection slot).
- **`B2`: Random Experience** (random cards from the same task's Support Bank, matching B3's card count, approximate token length, and outcome composition).
- **`B3`: Retrieved Experience** (Top-3 retrieved cards from the same task's Support Bank).

## 6. Two-Stage Evaluation Protocol (Zero Seed Leakage)
1. **Primary Study — Frozen Support → Query (Run First & Report)**:
   - Support split: 20 independent seeds per task (`seed 1000..1019`, 180 eps total) run by Frozen Ora to populate the 9 task-specific Support Banks according to Tier 1/2/3 rules.
   - Query split: 20 strictly disjoint unseen seeds per task (`seed 2000..2019`, 180 eps/arm × 4 arms = 720 eps) evaluating `B0, B1, B2, B3` in paired fashion on the frozen banks.
2. **Follow-up — Online Continual Stream (Proceed Automatically After Primary Report)**:
   - Separate unseen seeds (`seed 3000..3019`, 20-ep online stream per task) starting from an empty bank, updating after each episode, comparing `B0` vs `B3` (Performance vs. Episode Index), reported strictly separately from Frozen Support → Query.

## 7. Tier-Specific Metrics (Critical `abc_crank` Efficiency Fix)
Because `abc_crank` episodes typically run to the full 768-chunk budget without `<done>`, log **per-chunk live success** inside `lifelong_runner.py` to compute true completion efficiency:
- **All Tiers**: `final_success`, `ever_success`, `first_success_chunk` (chunk index when task first reaches official success), `sustained_success_chunk` (first chunk from which success holds until episode end), `time_to_first_success_s` (physical execution time + end-to-end time including retrieval & CoT prefill), `total_chunks`, `reasoning_turns`, `reasoning_tokens`, `regrasp_count` (observable gripper open→close cycles), `wall_s`.
- **Tier 1**: Success Rate (`ΔS = S_ICL - S_Fresh`), Failure-to-Success Recovery count on paired seeds, repeated failure behavior rate, subtask/progress metric if exposed by native evaluator.
- **Tier 2**: Success Rate, Paired Seed `ΔS` with 95% bootstrap CI, `first_success_chunk` on paired wins.
- **Tier 3**: `ΔT` (`first_success_chunk`, `time_to_first_success_s`, end-to-end time including retrieval/prefill, `regrasp_count`, `reasoning_turns`) AND **pre-registered 5 percentage point non-inferiority check** on `final_success` (`S_ICL >= S_Fresh - 5 pp`, tested via paired 95% CI lower bound, not merely non-significance).

## 8. Execution & Deliverables
Do not pause for ceremonial doc approval: write clean code + concise protocol/schema/manifest records (`SEED_SPLIT_MANIFEST.json`, bank JSONLs, configs), run the 3-task sanity check (verifying 0 bugs, grounded cards, valid `<think>` continuation without User-Prompt degradation), and immediately launch the full 9-task Frozen Support → Query run, followed by Online Continual Stream.
Deliver `research/lifelong_memory/ICL_V1_RESULTS.md` (with sampled real Experience Cards, before/after opening CoT transcripts, per-task & per-tier paired tables, and learning curves) and all CSVs under `research/lifelong_memory/evidence/icl_v1/`, commit & push to `research/ora-bf16-baseline`, and verify all 5 GPUs cleanly return to 78 GiB reservation upon exit. Report all negative or mixed results honestly.
