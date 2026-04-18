---
name: deep-rl
description: Analyze, implement, tune, and debug deep reinforcement learning work. Use when requests involve DRL algorithms or training systems such as DQN, PPO, SAC, TD3, replay buffers, exploration schedules, reward shaping, evaluation, visual RL, raw-observation training, representation learning, world models, end-to-end methods with little or no manual feature engineering, GPU-native environments, avoiding CPU-GPU transfer bottlenecks, or vectorized environment execution. Prefer primary sources first, then adapt advice to the current repo.
---

# Deep RL

## Goal

Help with deep reinforcement learning tasks that need algorithm choice, implementation guidance, hyperparameter tuning, architecture design, evaluation design, or debugging. Start from repo facts and primary sources instead of memory, then adapt the answer to the current codebase.

## Use This Skill When

- The request is about DRL algorithms such as DQN, A3C, PPO, TRPO, DDPG, TD3, SAC, HER, replay buffers, exploration, reward shaping, or environment design.
- The user wants help implementing or reviewing a training loop, network architecture, evaluation protocol, or experiment plan for an RL system.
- The user reports RL failures such as unstable learning, reward plateaus, divergence, poor sample efficiency, overestimation, or inconsistent evaluation.
- The task is about visual RL, raw observations, representation learning, world models, sequence models, or end-to-end training with little or no manual feature engineering.
- The task is about environment execution placement, GPU-native simulation, vectorized environments, batched stepping, or avoiding frequent CPU-GPU transfers during training.
- The task needs repo-aware recommendations for the current `mlsnake` baseline.

## Do Not Use This Skill When

- The task is standard supervised learning or generic PyTorch work with no reinforcement learning component.
- The task is pure game or UI logic that does not affect training, evaluation, environment semantics, or learning signals.
- The task only needs a shallow summary and does not require DRL-specific reasoning, source checking, or engineering guidance.

## Required Operating Style

- Start by writing down `Axioms`, `Assumptions`, and `Unknowns`.
- Treat every non-trivial claim as untrusted until it is supported by repo evidence or a cited source.
- Separate facts, inferences, and hypotheses explicitly.
- Prefer the smallest change that can explain or fix the behavior before proposing a larger redesign.
- If a recommendation would add framework complexity, justify why the current baseline is insufficient first.
- If the user wants less feature engineering, treat that as a product constraint and compare end-to-end methods before inventing handcrafted state features.

## First Pass Checklist

1. Classify the task: algorithm choice, implementation, tuning, evaluation, debugging, or end-to-end representation learning.
2. Inspect the current repo state before recommending changes.
3. Identify the task signature:
   - discrete or continuous actions
   - low-dimensional state or raw observation stream
   - reward density and horizon
   - partial observability or memory needs
   - online RL, offline RL, or model-based rollout setting
   - environment step location, policy inference location, and host-device transfer boundaries
   - single-env loop, vectorized env, or GPU-native batched simulation
   - reproducibility and dependency constraints
4. Write down the null hypotheses:
   - the environment contract is wrong
   - the reward signal is wrong
   - the evaluation protocol is misleading
   - the implementation is wrong
   - the hyperparameters are mismatched
   - the representation bottleneck is self-inflicted by poor inputs or insufficient visual modeling
   - the throughput bottleneck comes from environment execution topology, not the algorithm

## Evidence Ladder

1. Repo facts first for repo-specific work. Read `references/repo-integration.md`.
2. Use `references/core-sources.md` to decide which detailed reference file to read next.
3. Official algorithm docs and original papers before practical blog summaries.
4. Trusted implementation guides after that for defaults and pitfalls.
5. If no evidence is available, label the statement as a hypothesis and propose a concrete verification step.

## Reference Routing

- Algorithm comparison or training-family selection:
  - Read `references/algorithms-classic-and-modern.md`.
- Raw pixels, visual RL, no feature engineering, world models, representation learning, or end-to-end training:
  - Read `references/end-to-end-raw-observation.md`.
- Backbone or head design, memory, recurrent state, transformer, or world-model architecture:
  - Read `references/architectures.md`.
- GPU-native environments, vectorized stepping, transfer reduction, or execution topology:
  - Read `references/environment-execution-and-vectorization.md`.
- Hyperparameter choice, experiment design, evaluation, or reproducibility:
  - Read `references/tuning-and-evaluation.md`.
- Repo constraints and safe defaults for this project:
  - Read `references/repo-integration.md`.

## Workflow Decision Tree

### 1) Algorithm Choice

- Determine the action space, observation modality, sample budget, and deployment constraints before naming an algorithm.
- For discrete-action tasks with image-like observations, start from the DQN family unless repo facts point elsewhere.
- For continuous-control tasks, compare PPO, TD3, and SAC using the task's stability, exploration, and sample-efficiency needs.
- If the user wants little or no feature engineering, evaluate whether a pixel-based end-to-end method is required before proposing manual state extraction.
- Give at least one fallback option and explain why the rejected options are a worse fit.

### 2) Implementation or Design

- Inspect the environment API, network backbone, replay or rollout data path, target updates, exploration policy, logging, and evaluation code before suggesting edits.
- Inspect the execution topology separately from the learning algorithm:
  - where `env.step` runs
  - where policy inference runs
  - when tensors cross CPU/GPU boundaries
  - whether collection is single-env, vectorized, distributed, or GPU-native
- Match the architecture to the evidence:
  - MLP for low-dimensional state
  - CNN or modern visual encoder for pixel inputs
  - recurrent or transformer layers only when partial observability or long-range memory is demonstrated
  - world-model methods only when sample efficiency or latent planning needs justify the added complexity
- Do not confuse network architecture problems with simulation-placement problems. If the bottleneck is in environment execution or data transfer, read `references/environment-execution-and-vectorization.md` before proposing a larger model.
- Keep changes config-driven and reproducible when the repo supports that pattern.
- Before claiming a design is sound, name the invariant or test that would verify it.

### 3) Hyperparameter Tuning

- Do not trust remembered defaults or one-run curves.
- Do not tune algorithm knobs before checking whether rollout throughput is dominated by Python env loops, host-device copies, or non-vectorized stepping.
- Tune one subsystem at a time:
  - environment and reward signal
  - execution topology and data movement
  - data collection and replay
  - optimization
  - exploration
  - architecture and representation
  - evaluation protocol
- Prefer multi-seed comparisons and an independent evaluation environment.
- Prioritize the hyperparameters that most affect learning dynamics for the chosen algorithm, then cite the source used for the starting range or default.

### 4) Debugging and Failure Analysis

- Reproduce the symptom before proposing a fix.
- Check environment semantics first:
  - observation dtype, range, shape, and temporal stacking
  - action mapping
  - termination versus truncation
  - reward magnitudes and reset behavior
- Check system execution topology next:
  - whether `env.step` is CPU-only or accelerator-native
  - whether observations/actions bounce between CPU and GPU each step
  - whether environment instances are batched or vectorized
  - whether implicit synchronization is stalling collection
- Check the learning pipeline next:
  - replay fill and sampling
  - target network updates
  - bootstrap masks and discounting
  - normalization, clipping, and augmentation
  - NaNs, exploding values, dead policies, or entropy collapse
- Check evaluation last:
  - deterministic versus stochastic policy settings
  - separate eval environment
  - episode count
  - seed leakage or train/eval mismatch
- Separate "cannot learn at all" from "learns too slowly" before touching hyperparameters.

### 5) End-To-End or Minimal-Feature-Engineering Requests

- Clarify what "no feature engineering" means in context. It usually still allows standard preprocessing such as normalization, resize, frame stacking, action repeat, or data augmentation.
- Favor end-to-end methods when the raw observation contains the needed information and handcrafted features would likely discard useful structure.
- Do not force end-to-end pixels when the task is small, low-dimensional, and already solved cleanly by a simpler state representation.
- If sample efficiency is the main pain point, compare augmentation, contrastive representation learning, and world-model methods before jumping to a much larger policy network.

### 6) GPU Environment Execution Or Vectorization Requests

- Separate three questions before recommending a solution:
  - Can the environment itself run on the accelerator?
  - Can data stay device-resident between env step and policy forward?
  - Is vectorization enough, or is a GPU-native simulator justified?
- For Python or Gymnasium environments that are not GPU-native, prefer vectorized or high-throughput CPU execution before proposing a full simulator rewrite.
- For GPU-native simulators, favor same-device env + policy pipelines and avoid unnecessary `.cpu()`, `.numpy()`, `.item()`, or forced CUDA sync points.
- If the user only says "training is slow", do not assume the model is the bottleneck. Check environment step throughput and transfer patterns first.

## Repo-Specific Defaults For `mlsnake`

- Read `references/repo-integration.md` before making repo-specific claims.
- Treat the current project as a minimal, reproducible Gymnasium + pure PyTorch Snake RL baseline, not a general RL framework.
- Default to improving the existing DQN-family baseline before proposing PPO, TD3, SAC, or an external RL framework.
- Preserve stable interfaces unless the user clearly wants a contract change.
- If behavior changes, update or add tests and run the relevant verification command before claiming success.

## Response Contract

- Always structure the answer around:
  1. Axioms
  2. Evidence
  3. Recommendation
  4. Alternative explanations or risks
  5. Verification steps
- For non-trivial claims, cite either repo file paths or source URLs.
- If important information is missing, ask the smallest high-leverage question or state the assumption explicitly and proceed.
- If the user asks for "best" settings, explain the tradeoff surface rather than pretending there is one universal optimum.

## Trigger Examples

- "Help me choose between DQN and PPO for this Snake RL environment."
- "My replay buffer and target network seem unstable. Diagnose the likely DRL failure modes."
- "Design a tuning plan for the current DQN training loop and evaluation setup."
- "I want to train from raw pixels without handcrafted features. What end-to-end methods should I compare?"
- "Can I run the environment on the GPU and avoid CPU-GPU transfer during training?"
- "How should I vectorize this RL environment before I change the algorithm?"
- "Review this actor-critic implementation and tell me where the learning signal may be broken."

## Reference Files

- Read `references/core-sources.md` for source priority and file selection.
- Read `references/algorithms-classic-and-modern.md` for algorithm families and when to use them.
- Read `references/end-to-end-raw-observation.md` for visual RL, world models, and minimal-feature-engineering paths.
- Read `references/architectures.md` for backbones, memory, heads, and latent models.
- Read `references/environment-execution-and-vectorization.md` for execution topology, accelerator-native environments, and CPU-GPU transfer reduction.
- Read `references/tuning-and-evaluation.md` for tuning levers and statistically sane evaluation.
- Read `references/repo-integration.md` for the constraints and defaults that apply to this repository.
