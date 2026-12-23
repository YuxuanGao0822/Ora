# Research Execution Plan

# Experience-driven Self-Improvement for Omni-Action Models

**Project:** Lifelong Physical Experience Memory for ROMA
**Backbone:** Ora / Ora-BF16
**Environment:** Simulation only
**Compute:** 5 × NVIDIA A100
**Initial Training Strategy:** Frozen Backbone + Learnable External Memory
**Long-term Goal:** Recursive Self-Improvement (RSI)

# 0. Project Charter

## 0.1 Research Objective

We aim to develop an experience-driven lifelong memory system for Real-time Omni-Action Models (ROMA).

The central research question is:

> Can a continuously operating Omni-Action Model accumulate physical interaction experience across independent episodes, transfer this experience to new situations, and revise outdated knowledge based on subsequent physical outcomes?

The model should learn from its own physical interactions, rather than relying exclusively on static demonstrations or historical observation replay.

The research focuses on the complete experience lifecycle:

1. Experience Acquisition
2. Experience Representation
3. Experience Consolidation
4. Context-conditioned Retrieval
5. Memory-conditioned Motor Generation
6. Outcome-driven Memory Revision

The longer-term research objective is to extend this system toward recursive self-improvement:

- First, accumulated experience improves future behavior.
- Then, accumulated experience improves the memory management process itself.
- Eventually, the improved memory manager learns to improve its own improvement process.

However, RSI is NOT the initial implementation target.

## 0.2 Research Scope

Strict constraints:

- Use Ora as the pretrained Omni-Action Backbone.
- Initially freeze all Ora Backbone parameters.
- Freeze the original FSQ Action Codec and Decoder.
- Conduct all experiments in simulation.
- Do not consider real-robot deployment at this stage.
- Reset Ora's transient GDN and Full-Attention KV states at every episode boundary.
- Preserve only the explicitly designed Persistent Memory across episodes.
- Do not expose privileged simulator physics parameters to the inference-time memory system.
- Use simulator ground-truth information only for evaluation and explicitly designated auxiliary supervision.
- Do not introduce unnecessary new perception backbones.
- Do not modify unrelated Ora functionality.
- Do not start full GRPO or online policy fine-tuning before the memory mechanism has demonstrated reliable benefits.

## 0.3 Research Philosophy

Do not build a large memory system before establishing that physical experience has cross-episode transfer value.

Every implementation phase must answer a scientific question.

The codebase should support controlled experiments, not merely demonstrate that a memory API works.

# 1. Research Questions and Hypotheses

Establish the following research questions.

## RQ1: Experience Acquisition

What information from physical interaction should be retained for future decision-making?

Compare:

- Raw visual history;
- Language summaries;
- Action history;
- Action-outcome transitions;
- Structured physical interaction experience.

### H1

Action-outcome experience provides more useful information for future manipulation than raw historical observations or action-only memory.

## RQ2: Experience Transfer

Can experience learned in one episode improve performance in a different episode?

Test transfer across:

- Object appearance;
- Initial object pose;
- Target position;
- Scene layout;
- Physical parameters;
- Task configurations.

### H2

A memory representation based on physical interaction context and outcome can transfer beyond visual similarity and object identity.

## RQ3: Experience Revision

Can the system recognize when previously useful experience becomes invalid?

Test:

- Changes in mass;
- Changes in center of mass;
- Changes in friction;
- Changes in insertion clearance;
- Changes in contact resistance.

### H3

Applicability-aware retrieval and outcome-driven memory revision reduce negative transfer after physical dynamics changes.

## RQ4: Memory-conditioned Motor Generation

Can persistent experience directly improve native autoregressive Motor Token generation?

Compare:

- No memory;
- Textual memory prompt;
- Retrieved action examples;
- Latent memory conditioning;
- Consolidated experience-conditioned motor generation.

### H4

Directly conditioning native Motor Generation on transferable physical experience provides benefits beyond simply appending historical descriptions to the context.

## RQ5: Lifelong Learning

Can the system accumulate useful experience over many independent episodes without updating the pretrained Backbone?

### H5

A frozen Omni-Action Backbone equipped with an evolving external experience memory can exhibit sustained behavioral improvement across episode sequences.

## RQ6: Recursive Self-Improvement (Future)

Can accumulated experience improve the memory management process itself?

This is a future research stage, not a requirement for the initial implementation.

# 2. Phase 0: Existing Codebase and Experiment Audit

**Priority: P0**

Before writing new code, inspect the existing Ora repository and all relevant experiment infrastructure.

Do not assume repository paths, API names, model interfaces, or simulator capabilities.

## 2.1 Ora Architecture Audit

Identify and document:

1. Model loading and inference entry points.
2. Multimodal observation preprocessing.
3. Camera input representation.
4. Proprioception representation.
5. Language/task instruction encoding.
6. GDN recurrent state initialization and reset.
7. Full-Attention KV cache management.
8. Native Think/Motor token routing.
9. FSQ action token generation.
10. Action Codec and Decoder.
11. Continuous action execution interface.
12. Environment observation and reset interface.
13. Episode termination detection.
14. Hidden-state extraction APIs.
15. Model checkpoint and configuration management.

Verify the actual action representation from the source code rather than relying on assumptions.

Specifically determine whether the implementation uses:

- Five FSQ tokens per action chunk;
- A fixed number of continuous action targets;
- A specific action execution frequency;
- A separate low-level controller.

Do not change these components.

## 2.2 Simulator Audit

Inspect all existing manipulation tasks and identify candidates suitable for physical experience learning.

For every candidate, document:

| Property          | Required information              |
| ----------------- | --------------------------------- |
| Task name         | Existing environment identifier   |
| Initial state     | Reset mechanism                   |
| Randomization     | Available parameters              |
| Object properties | Mass, friction, geometry, etc.    |
| Dynamics          | Contact, collision, force, motion |
| Observations      | RGB and proprioception            |
| Ground truth      | Object pose and physical state    |
| Success condition | Existing evaluator                |
| Episode duration  | Typical rollout length            |
| Determinism       | Seed reproducibility              |
| Parallelization   | Supported environment instances   |

## 2.3 Select One Initial Task Family

Do not implement three task families immediately.

Select one task family according to the following criteria:

- Ora has nonzero but non-saturated baseline performance.
- The task contains meaningful physical interaction.
- Physical parameters can be systematically varied.
- The action outcome can be measured.
- Success and failure can be reproduced.
- The task does not depend primarily on difficult high-level symbolic reasoning.

Preferred candidates:

1. Grasp Stability and Object Transfer.
2. Precision Insertion.
3. Rotational Manipulation.

Choose the best-supported existing task. Do not create an entirely new simulator unless existing tasks cannot support controlled physical variation.

## 2.4 Required Deliverable

Create:

```
research/lifelong_memory/REPOSITORY_AUDIT.md
```

Include:

- Ora architecture map;
- Inference interfaces;
- State reset interfaces;
- Simulator capabilities;
- Candidate task comparison;
- Action representation;
- Logging capabilities;
- GPU memory requirements;
- Potential implementation risks.

Do not modify the production model during this audit.

# 3. Phase 1: Establish a Reproducible Lifelong Episode Benchmark

**Priority: P0 — First implementation milestone**

The benchmark is as important as the memory architecture.

We need an evaluation protocol that distinguishes ordinary historical recall from genuine physical experience transfer.

## 3.1 Episode Stream

An experiment should consist of a sequence of independent episodes.

Example:

- Episode 1: Initial physical interaction.
- Episode 2: Different object appearance, similar physical mechanism.
- Episode 3: Different initial pose.
- Episode 4: Different physical condition.
- Episode 5: Unrelated task.
- Episode 6: Return to a previously encountered condition.

The sequence continues for 20–30 episodes in the initial pilot.

Each independent stream has its own:

- Stream ID;
- Random seed;
- Initial memory;
- Task sequence;
- Physical parameter sequence;
- Episode metadata.

Do not reuse the same deterministic episode order for every seed.

Randomize the order while preserving the intended experimental conditions.

## 3.2 Four Transfer Conditions

Implement a factorial test protocol.

| Condition | Appearance | Physical properties | Purpose                      |
| --------- | ---------- | ------------------- | ---------------------------- |
| C1        | Same       | Same                | Experience retention         |
| C2        | Different  | Same                | Cross-appearance transfer    |
| C3        | Same       | Different           | Dynamics adaptation          |
| C4        | Different  | Different           | Compositional generalization |

The model must not receive hidden physics parameters as input.

For example, object mass, center of mass, friction, and insertion clearance can be randomized in the simulator.

These variables can be used to construct evaluation splits, but must not be passed directly into the inference-time Retriever or Motor Policy.

## 3.3 Episode Sequence Protocol

Implement the following initial protocol:

| Episode range | Experiment phase        |
| ------------- | ----------------------- |
| E1–E5         | Experience acquisition  |
| E6–E10        | Cross-object transfer   |
| E11–E15       | Physical dynamics shift |
| E16–E20       | Distractor episodes     |
| E21–E25       | Experience reactivation |
| E26–E30       | Compositional transfer  |

This is a starting protocol, not a fixed benchmark requirement.

The implementation should support configurable episode streams.

## 3.4 Reset Semantics

This is a critical requirement.

At every episode boundary:

RESET:

- Ora GDN states;
- Full-Attention KV;
- Current task state;
- Current episode context;
- Temporary working memory.

PERSIST:

- Raw experience database;
- Consolidated experience prototypes;
- Memory statistics;
- Validated historical experience.

Implement explicit tests to verify that no transient Ora state accidentally leaks across episodes.

A memory-disabled baseline must receive exactly the same transient-state reset.

## 3.5 Initial Scale

Pilot:

- 3 independent episode streams;
- 20–30 episodes per stream;
- At least 3 experimental methods.

Confirmatory evaluation:

- At least 10 independent streams;
- Multiple task seeds;
- Paired environment conditions.

Do not start the confirmatory experiment before the pilot is stable.

# 4. Phase 2: Build the Physical Experience Recorder

**Priority: P0**

Create a standardized interaction record.

The fundamental unit should be an interaction segment, not necessarily an entire episode.

Keep low-level motor chunk records for traceability, then consolidate related chunks into higher-level physical interaction events.

## 4.1 Experience Schema

Implement a versioned schema.

Suggested fields:

```
ExperienceRecord = {
    "experience_id": str,
    "episode_id": str,
    "stream_id": str,

    "task_id": str,
    "seed": int,

    "pre_observation": object,
    "pre_proprioception": object,
    "pre_hidden_state": object,

    "motor_tokens": object,
    "commanded_action": object,
    "executed_action": object,

    "post_observation": object,
    "post_proprioception": object,

    "observed_physical_effect": object,
    "oracle_physical_effect": object,

    "task_outcome": object,
    "task_progress": object,

    "applicability_metadata": object,
    "confidence": float
}
```

The schema can be adapted to existing data structures.

Do not duplicate large image tensors unnecessarily.

Use references to existing trajectory storage when possible.

## 4.2 Separate Three Information Channels

This separation is essential for preventing simulator leakage.

### Channel A: Policy-available information

Allowed during inference:

- RGB observations;
- Robot proprioception;
- Language instructions;
- Actual executed actions;
- Observable post-action outcomes;
- Retrieved persistent experience.

### Channel B: Training supervision

May be used for auxiliary supervision:

- Ground-truth object pose;
- Contact state;
- Actual displacement;
- Simulator-derived task progress.

These labels must be explicitly separated from inference inputs.

### Channel C: Oracle evaluation

Evaluation only:

- Hidden mass;
- Center of mass;
- Friction coefficients;
- Contact parameters;
- Exact physical conditions.

Do not allow Channel C to leak into the primary inference-time memory system.

Provide an optional Oracle Upper Bound experiment, clearly separated from the main method.

## 4.3 Commanded vs. Executed Action

Record both:

- Model-generated action;
- Actual action executed by the simulator/controller.

These are not necessarily identical.

Memory should be grounded in the actual physical consequence of execution.

## 4.4 Canonical Action Representation

Do not assume raw FSQ token sequences are directly transferable between episodes.

Preserve:

1. Original Motor Tokens;
2. Decoded action targets;
3. Actual executed trajectory;
4. Object-relative or target-relative action representation.

For cross-episode transfer, use normalized relative geometry wherever possible.

Examples:

- Object-relative translation;
- Target-relative position;
- Relative orientation;
- Contact-frame motion;
- Gripper state transition.

Raw Motor Tokens should be retained as provenance, not blindly replayed as universal actions.

## 4.5 Validation Tests

Implement tests verifying:

- Correct pre/post observation alignment;
- Correct action-to-outcome association;
- No episode state leakage;
- No hidden physics parameter leakage;
- Deterministic replay with fixed seeds;
- Correct separation of commanded and executed actions.

Deliverable:

```
research/lifelong_memory/data/
```

and

```
research/lifelong_memory/tests/test_experience_recorder.py
```

# 5. Phase 3: Implement Baseline Memory Systems

**Priority: P0**

Before building the full method, implement several increasingly capable baselines.

All baselines must use the same Ora Backbone, episode stream, reset protocol, and memory budget.

## B0: Original Ora

- No persistent external memory.
- Reset GDN and KV between episodes.
- Standard inference.

## B1: GDN Carry-over

Optional diagnostic baseline.

Retain recurrent state across episode boundaries while resetting other episode state.

This is not the primary Lifelong Memory method. It is used to quantify the contribution of implicit recurrent-state carry-over.

## B2: Raw History Replay

Retrieve historical observations and action segments.

No abstraction or applicability filtering.

## B3: Textual Experience Memory

Use structured natural-language lessons:

- Previous action;
- Observed result;
- Success/failure;
- Suggested lesson;
- Applicable context.

This represents LEXP / PhysMem-style context adaptation.

## B4: Nearest Action-Outcome Retrieval

Store structured interaction records.

Retrieve the most similar historical experiences using a simple embedding similarity or nearest-neighbor method.

No learned consolidation or memory revision.

## B5: Success-only Action Memory

Store only successful action-outcome experiences.

This tests whether retaining failure experiences is necessary.

## B6: Full Experience-driven Memory

The proposed method:

- Experience consolidation;
- Applicability estimation;
- Context-conditioned retrieval;
- Outcome prediction;
- Memory revision;
- Memory-conditioned Motor Generation.

## B7: Oracle Experience Upper Bound

Use simulator ground-truth physical outcomes to construct an upper-bound memory representation.

Do not mix this with the primary method.

# 6. Phase 4: Implement Experience-driven Memory (OGMEM)

**Priority: P1 — Main method development**

Implement the following architecture.

## 6.1 Two-level Memory

### Level 1: Raw Episodic Experience Store

Stores detailed physical interaction evidence.

Responsibilities:

- Preserve original interaction records;
- Preserve action provenance;
- Preserve observed consequences;
- Support future re-analysis;
- Avoid irreversible information loss.

### Level 2: Consolidated Experience Prototypes

Stores reusable physical interaction knowledge.

Each prototype should include:

```
ExperiencePrototype = {
    "prototype_id": str,

    "context_embedding": object,
    "interaction_type": str,

    "canonical_action": object,
    "expected_effect": object,
    "effect_covariance": object,

    "applicability_embedding": object,
    "applicability_score": float,

    "support_count": int,
    "contradiction_count": int,

    "success_statistics": object,
    "failure_statistics": object,

    "source_experience_ids": list
}
```

Do not simply average all similar experiences.

Experiences with different physical conditions or different outcome distributions may need separate prototypes.

Implement clustering and prototype splitting when conflicting evidence appears.

## 6.2 Experience Encoder

Input:

- Pre-action Ora hidden states;
- Current observable context;
- Action representation;
- Physical outcome representation.

Output:

A compact representation suitable for retrieval and consolidation.

Initially, use a small encoder.

Do not introduce a new large vision backbone.

## 6.3 Context-conditioned Retriever

The Retriever should consider:

- Current task;
- Interaction phase;
- Relative object geometry;
- Robot state;
- Current observable physical condition;
- Previous experience outcomes.

Implement:

1. Nearest-neighbor retrieval;
2. Top-K retrieval;
3. Applicability filtering;
4. Confidence-weighted retrieval.

Do not use hidden simulator parameters.

## 6.4 Outcome Predictor

Given the current interaction context, a candidate action, and retrieved experience, predict the expected physical effect.

```
predicted_effect = outcome_predictor(
    current_context,
    candidate_action,
    retrieved_experiences
)
```

The predictor should initially remain lightweight.

Do not train a large video generation model.

## 6.5 Applicability Estimator

Predict whether a historical experience is valid in the current context.

It should distinguish:

- Similar appearance, same physical mechanism;
- Different appearance, same physical mechanism;
- Similar appearance, changed physical mechanism;
- Unfamiliar physical condition.

The output should include uncertainty.

## 6.6 Memory Revision

After execution, compare predicted and observed outcomes.

```
residual = observed_effect - predicted_effect
```

Implement the following operations:

- Confirm existing prototype;
- Update prototype statistics;
- Lower confidence;
- Narrow applicability;
- Split conflicting prototypes;
- Create new prototype;
- Retire persistently invalid prototypes.

Do not overwrite a previously successful prototype after a single failed episode.

Use repeated evidence and uncertainty-aware updates.

# 7. Phase 5: Integrate Memory into Native Ora Motor Generation

**Priority: P1 — Important ROMA-specific contribution**

The main objective is not merely to provide historical text to Ora.

We need to investigate how persistent physical experience can directly influence native autoregressive Motor Token generation.

## 7.1 Inspect Ora's Actual Inference Architecture

Find the smallest practical integration point.

Evaluate the following possibilities:

### Option A: Structured Memory Prefix

Convert retrieved experiences into a compact sequence of structured memory representations.

This provides an easy-to-implement baseline.

### Option B: Learnable Memory Tokens

Encode retrieved prototypes into a small set of trainable latent memory tokens.

Inject them into the Ora input stream through an architecture-compatible mechanism.

### Option C: Memory-conditioned Adapter

Use a lightweight adapter to condition the hidden states used for native Motor Token prediction.

Prefer an implementation that:

- Leaves the original FSQ vocabulary unchanged;
- Leaves the Action Decoder unchanged;
- Keeps the Ora Backbone frozen;
- Can be independently enabled or disabled;
- Does not alter normal motor generation when memory is empty.

Inspect the actual model implementation before selecting the injection mechanism.

Do not assume that arbitrary prefix insertion is safe for GDN state or RoPE positions.

## 7.2 Training

Train only the new Memory components and necessary adapter parameters.

Candidate losses:

### Motor Token Prediction

```
L_motor = cross_entropy(
    predicted_motor_logits,
    target_motor_tokens
)
```

### Physical Outcome Prediction

```
L_effect = huber_loss(
    predicted_effect,
    observed_effect
)
```

### Experience Transfer

Use contrastive learning to align experiences with similar physical interaction mechanisms.

Positive pairs:

- Different object appearance;
- Different initial position;
- Similar physical interaction;
- Similar action-effect relationship.

Negative pairs:

- Similar appearance but different physical conditions;
- Similar scene but different physical outcomes.

Use simulator physical labels for supervision only where explicitly permitted. Do not expose them to inference-time retrieval.

### Applicability Prediction

Train the system to predict whether retrieved experience is appropriate for the current interaction.

Total objective:

```
L_total = (
    L_motor
    + lambda_effect * L_effect
    + lambda_transfer * L_transfer
    + lambda_valid * L_valid
)
```

Tune the weights through controlled ablations.

Do not start GRPO in this phase.

# 8. Phase 6: Full Lifelong Evaluation

**Priority: P1**

Once the complete memory pipeline works, run the full benchmark.

## 8.1 Main Evaluation Conditions

### Condition A: Stable Physical Dynamics

Experience accumulates under consistent physical conditions.

Measure whether performance improves across episodes.

### Condition B: Appearance Shift

Change object textures, colors, and visual identity while keeping the physical mechanism similar.

Measure cross-appearance transfer.

### Condition C: Physical Dynamics Shift

Change physical parameters.

Measure:

- Negative transfer;
- Detection delay;
- Memory revision;
- Recovery speed.

### Condition D: Distractor Episodes

Insert unrelated manipulation tasks.

Measure whether relevant experience remains retrievable.

### Condition E: Reactivation

Return to previously encountered physical conditions.

Measure whether old experience can be reused.

### Condition F: Compositional Transfer

Combine previously encountered physical interaction mechanisms into a new task configuration.

Measure whether memory supports compositional generalization.

## 8.2 Main Metrics

Primary metrics:

1. Episode Success Rate;
2. Cross-Episode Transfer Gain;
3. Learning Curve AUC;
4. Episodes-to-Target-Performance;
5. Negative Transfer Rate;
6. Adaptation Speed after Dynamics Shift;
7. Old Experience Reactivation;
8. Memory-conditioned Motor Improvement.

Secondary metrics:

- Retrieval Precision;
- Applicability Calibration;
- Prototype Purity;
- Memory Footprint;
- Retrieval Latency;
- Memory Update Latency;
- Additional Inference Cost;
- Motor Token Distribution Shift.

## 8.3 Important Experimental Controls

All methods must have:

- Identical initial Ora checkpoint;
- Identical simulator seeds;
- Identical episode sequences;
- Identical task instructions;
- Identical action interface;
- Identical episode reset semantics.

For fair memory comparisons, control:

- Maximum number of retrieved memories;
- Memory token budget;
- Raw experience storage budget;
- Context length;
- Inference overhead.

Report paired results over independent episode streams.

Do not treat every episode within one stream as an independent statistical sample.

Use stream-level bootstrap confidence intervals.

# 9. Phase 7: Ablation Studies

Run these ablations after the full method works.

| Ablation | Removed mechanism         | Question                                                     |
| -------- | ------------------------- | ------------------------------------------------------------ |
| A1       | Physical Outcome          | Are action consequences necessary?                           |
| A2       | Experience Consolidation  | Does abstraction help beyond raw retrieval?                  |
| A3       | Applicability Estimation  | Does context validity prevent negative transfer?             |
| A4       | Memory Revision           | Can the model adapt to changed physics?                      |
| A5       | Confidence Estimation     | Does uncertainty-aware retrieval help?                       |
| A6       | Learned Memory Encoder    | Does learned representation outperform hand-designed features? |
| A7       | Motor Adapter             | Does latent memory conditioning improve native action generation? |
| A8       | Failure Experience        | Are failed interactions useful?                              |
| A9       | Cross-Episode Persistence | Does persistence improve performance beyond single-episode memory? |

Particularly important:

Compare textual memory against latent memory conditioning.

We need evidence that the benefit is not merely due to supplying additional information through a longer prompt.

# 10. Phase 8: RSI Extension (Future Work)

Do not implement this before Phase 1 has established reliable lifelong memory improvement.

## 10.1 Adaptive Memory Improver

Introduce a separate Memory Improver that controls:

- Experience selection;
- Experience abstraction;
- Retrieval strategy;
- Prototype consolidation;
- Memory revision;
- Memory retention.

Initially, it may be a small learned policy or a constrained controller.

## 10.2 RSI R1 Evaluation

Compare:

- Initial Improver;
- Improver updated through accumulated experience.

Give both:

- Identical new failure sequences;
- Identical initial memory;
- Identical compute budget;
- Identical interaction budget.

Evaluate whether the improved Improver produces more useful memory updates and better downstream Ora performance on unseen conditions.

This tests whether accumulated experience improves the experience-improvement procedure itself.

## 10.3 RSI R2

Deferred.

Only consider this after R1 is demonstrated.

The long-term goal is to test whether an improved Improver can use its own improvement experience to improve its subsequent improvement process.

Do not claim RSI merely because task success increases over episodes.

# 11. Implementation Structure

Adapt to the existing Ora repository rather than creating a duplicate model implementation.

Suggested organization:

```
research/
    lifelong_memory/
        configs/
            task.yaml
            episode_stream.yaml
            memory.yaml
            training.yaml
            evaluation.yaml

        data/
            schemas/
            manifests/

        memory/
            experience_store.py
            experience_encoder.py
            prototype_store.py
            consolidator.py
            retriever.py
            applicability.py
            outcome_predictor.py
            revision.py

        integration/
            ora_memory_adapter.py
            memory_prefix.py
            motor_generation.py
            episode_reset.py

        environments/
            task_wrapper.py
            physics_randomization.py
            episode_stream.py

        training/
            train_memory_encoder.py
            train_outcome_predictor.py
            train_memory_adapter.py

        evaluation/
            evaluate_baselines.py
            evaluate_transfer.py
            evaluate_revision.py
            evaluate_lifelong.py

        analysis/
            learning_curves.py
            transfer_analysis.py
            negative_transfer.py
            memory_statistics.py

        tests/
            test_episode_reset.py
            test_memory_persistence.py
            test_no_privileged_leakage.py
            test_experience_alignment.py
            test_memory_revision.py
            test_determinism.py

        reports/
            repository_audit.md
            pilot_results.md
            final_results.md
```

This is a suggested logical structure. Reuse existing project conventions wherever possible.

## 11.1 Configuration-driven Experiments

Do not hard-code:

- Episode count;
- Physics parameter ranges;
- Memory capacity;
- Top-K;
- Random seeds;
- Task sequence;
- Training loss weights;
- Memory update thresholds.

All should be configurable.

## 11.2 Reproducibility

Every experiment must save:

- Full configuration;
- Git commit hash;
- Ora checkpoint identifier;
- Random seeds;
- Simulator version;
- Episode manifest;
- Memory initialization;
- Memory snapshots;
- Per-episode metrics;
- Final aggregate results.

Use structured JSONL / Parquet logs.

Every result must be traceable to its exact episode stream.

# 12. Execution Milestones and Acceptance Criteria

## M0 — Repository Audit

Deliver:

- Ora architecture report;
- Simulator capability report;
- Initial task recommendation;
- Action and reset API documentation.

Acceptance:

- All critical interfaces identified;
- No guessed APIs;
- No production model modifications.

## M1 — Reproducible Episode Stream

Deliver:

- Deterministic episode runner;
- Independent episode reset;
- Stream configuration;
- Baseline evaluator.

Acceptance:

- Same seed reproduces the same initial conditions;
- GDN/KV reset correctly;
- Memory can persist independently.

## M2 — Experience Recorder

Deliver:

- Versioned experience schema;
- Action-outcome records;
- Raw trajectory storage;
- Outcome extraction;
- Leakage tests.

Acceptance:

- Every stored experience has correctly aligned pre-action state, actual action, and post-action result.

## M3 — Baseline Memory Systems

Deliver:

- Raw History;
- Textual Experience;
- Nearest Action-Outcome Retrieval;
- Success-only Retrieval.

Acceptance:

- All methods run through the same episode stream;
- All results are reproducible.

## M4 — OGMEM Core

Deliver:

- Experience prototypes;
- Consolidation;
- Applicability;
- Retrieval;
- Outcome prediction;
- Memory revision.

Acceptance:

- Memory can transfer experience;
- Memory can detect conflicting outcomes;
- Memory updates persist across episode boundaries.

## M5 — Native Motor Integration

Deliver:

- Memory Prefix baseline;
- Latent Memory Adapter;
- Motor Token generation integration.

Acceptance:

- Original FSQ Codec unchanged;
- Original Ora Backbone frozen;
- Memory can be independently enabled/disabled;
- Motor generation actually responds to retrieved experience.

## M6 — Full Evaluation

Deliver:

- Main baseline comparison;
- Dynamics shift experiments;
- Transfer experiments;
- Memory revision experiments;
- Ablations;
- Statistical analysis;
- Reproducible result tables.

Acceptance:

- Improvements demonstrated across independent episode streams;
- Negative transfer explicitly measured;
- No privileged-state leakage.

## M7 — RSI R1 Exploration

Only begin after M6.

Deliver:

- Adaptive Memory Improver;
- Matched-budget R1 evaluation;
- Unseen failure condition tests.

# 13. Compute and Resource Management

Available hardware: 5 × A100.

Initial strategy:

- Keep Ora Backbone frozen;
- Avoid full 9B training;
- Train memory modules separately;
- Store only necessary hidden states;
- Avoid repeatedly recomputing expensive visual features when possible;
- Profile inference before increasing environment parallelism.

Suggested allocation:

| Workload                       | GPU allocation       |
| ------------------------------ | -------------------- |
| Ora rollout                    | 2–3 GPUs             |
| Memory module training         | 1 GPU                |
| Evaluation / analysis          | CPU or remaining GPU |
| Checkpoint and data processing | CPU / storage        |

Adjust according to measured throughput and GPU memory.

Do not assume all five cards must be occupied.

Prioritize reliable rollout throughput and reproducibility over maximum GPU utilization.

Before large experiments, run a small pilot and estimate:

- Episode runtime;
- GPU utilization;
- Memory storage per episode;
- Inference latency;
- Training throughput;
- Total expected experiment time.

# 14. Codex Execution Instructions

Follow these instructions strictly.

### Rule 1: Inspect before implementing

Read the existing Ora codebase and current experiment scripts.

Never assume APIs or invent model interfaces.

### Rule 2: Preserve the original baseline

Do not modify original Ora behavior by default.

All memory functionality must be optional and independently switchable.

### Rule 3: Do not implement everything at once

Proceed in milestone order.

Do not start with a complete OGMEM architecture.

First establish deterministic episode streams and correct action-outcome logging.

### Rule 4: Prioritize scientific validity

Explicitly separate:

- Inference-time observations;
- Training supervision;
- Oracle evaluation information.

Do not allow hidden simulator physics parameters to leak into the main memory system.

### Rule 5: Do not silently change experimental conditions

Every change to seeds, task configuration, physics randomization, memory budget, or model checkpoint must be recorded.

### Rule 6: Preserve failure experiences

Do not discard all unsuccessful interactions.

Failures may contain important information about physical conditions and applicability boundaries.

### Rule 7: Avoid unnecessary external dependencies

Inspect existing environments and dependencies before installing new packages.

Check the licenses of external repositories before adapting their code.

### Rule 8: Do not run expensive experiments prematurely

Every new module must pass unit tests and a small pilot before large-scale rollout.

### Rule 9: Report scientific findings, not only engineering progress

After every milestone, report:

1. What was implemented?
2. What was experimentally tested?
3. What was learned?
4. What failed?
5. Which hypothesis is supported or rejected?
6. What is the next most informative experiment?

### Rule 10: Do not assume the final research story

If the experiments show that simple retrieval is sufficient, report that.

If explicit memory is redundant with GDN, report that.

If memory revision does not help, report that.

Do not add complexity merely to justify the proposed architecture.

# 15. Immediate Task: Start with M0 and M1

Do not begin with the complete memory architecture.

Your immediate task is:

**Step 1:** Audit the Ora repository and existing simulation infrastructure.

**Step 2:** Identify one suitable physical interaction task.

**Step 3:** Build a deterministic multi-episode stream.

**Step 4:** Verify independent GDN/KV reset and persistent external storage.

**Step 5:** Implement the Action-Outcome Experience Recorder.

**Step 6:** Run a small pilot comparing Fresh Ora, Raw History Replay, and Nearest Action-Outcome Retrieval.

**Step 7:** Produce an experimental report before proceeding to learnable memory.

The first scientific question to answer is:

> Does retaining and retrieving the physical consequences of previous actions improve the native action decisions of a frozen Omni-Action Model in subsequent independent episodes?

Everything else should be built based on the answer.

**Long-term objective: Experience-driven Self-Improvement for Omni-Action Models.**

**Immediate objective: Establish reliable cross-episode physical experience transfer in simulation.**