# GPU Replay Buffer & Training Loop Optimization Plan

> **Status**: Pending
> **Author**: Claude (analysis) + Codex (implementation)
> **Date**: 2026-03-29
> **Prerequisite**: GPU Environment Vectorization (completed, 134 tests passing)

---

## 1. Background & Motivation

### 1.1 Problem Statement

GPU-vectorized training (`vector_backend: "gpu"`, 256 parallel envs) runs at
~1874 ms per outer loop. Profiling reveals the GPU environment step takes only
**~6 ms (3.7%)** while the remaining **~96%** is CPU-bound:

| Component | Time/loop | Share | Root Cause |
|-----------|-----------|-------|------------|
| GPU env + action | ~6 ms | 3.7% | (not a bottleneck) |
| 8x `_learn_step()` | ~103 ms | 64.9% | CPU buffer.sample + CPU-GPU transfer + GPU fwd/bwd |
| CPU replay overhead | ~50 ms | 31.4% | per-env Python loop, SumTree, numpy fancy-index |

The single-core CPU bottleneck is confirmed by `htop` showing one core at 100%.

### 1.2 Root Causes (code-level evidence)

1. **CPU-Resident Replay Buffer** (`mlsnake/replay/per_buffer.py`):
   - `obs` + `next_obs` arrays = **1,152 MB CPU memory** (262144 x 16 x 12 x 12 uint8 x 2)
   - Every `_learn_step()` calls `buffer.sample(2048)` (CPU SumTree traversal + numpy fancy indexing) then `torch.from_numpy().to(device)` (CPU-GPU PCIe transfer of ~9 MB)
   - Every `_learn_step()` ends with `td.cpu().numpy()` forcing **CUDA synchronize**

2. **Per-Env Python Loop** (`gpu_vector.py:161-179`):
   - 256 iterations of `_NStepAdder.push()` + `buffer.add()` per outer loop
   - Each `add()` does numpy array copy + SumTree O(log N) update

3. **High Learn-to-Step Ratio** (`gpu_vector.py:183-186`):
   - `training_frequency=32` with `num_envs=256` triggers 8 learn steps per outer loop
   - Each learn step is a full CPU-GPU round trip with sync point

### 1.3 Goal

Eliminate CPU from the training hot loop by:
1. Moving the replay buffer to GPU tensors (zero PCIe transfer in steady state)
2. Replacing per-env Python loops with batched tensor operations
3. Reducing CPU-GPU synchronization points to near zero

**Target**: **5-10x throughput improvement** (from ~1874 ms/loop to ~200-400 ms/loop).

### 1.4 Industry Reference

- Benjamin Warner: PyTorch GPU replay buffer + EnvPool achieved **4,440 FPS** (20x over baseline)
- LeanRL (Meta): `torch.compile` + CUDA graphs yielded **3-7x** speedup on existing PyTorch RL code
- PureJaxRL: End-to-end GPU achieves **20M+ FPS** on simple envs (our theoretical ceiling)

---

## 2. Constraints & Non-Goals

### Hard Constraints
- `mlsnake/core/` stays untouched (pure game logic, no side effects)
- CPU training paths (`vector_backend: "async"/"sync"`, `num_envs: 1`) must continue to work unchanged
- The existing `PrioritizedReplayBuffer` in `mlsnake/replay/per_buffer.py` must NOT be modified (backward compat)
- All existing tests (134) must continue to pass
- GPU memory budget: <=4 GB for replay buffer on RTX 4070 Ti (12 GB total)
- Single-file length <= 500 lines (per CLAUDE.md)
- Comment density >= 15% (per CLAUDE.md)

### Non-Goals
- Rewriting the agent network architecture
- Implementing full PER (Prioritized Experience Replay) on GPU (SumTree is SIMD-hostile)
- JAX migration or torch.compile integration (future phase)
- Distributed multi-GPU training

---

## 3. Architecture Overview

```
BEFORE (current):
  GPU env.step() --> PCIe --> CPU buffer.add() x256 --> CPU buffer.sample()
  --> PCIe --> GPU _learn_step() --> PCIe --> CPU update_priorities()

AFTER (target):
  GPU env.step() --> GPU buffer.add_batch(256) --> GPU buffer.sample(2048)
  --> GPU _learn_step_gpu() --> GPU buffer.update_priorities_batch()
  (zero PCIe transfer in the hot loop)
```

### New Module: `mlsnake/replay/gpu_buffer.py`

A new `GPUReplayBuffer` class that stores all data as CUDA tensors and uses
`torch.randint` for uniform sampling. This lives alongside the existing
`PrioritizedReplayBuffer` (which remains the default for CPU backends).

### Modified Files

| File | Change Type | Description |
|------|-------------|-------------|
| `mlsnake/replay/gpu_buffer.py` | **NEW** | GPU-resident uniform replay buffer |
| `mlsnake/replay/__init__.py` | MODIFY | Export `GPUReplayBuffer` |
| `mlsnake/training/runners/gpu_vector.py` | MODIFY | Use GPU buffer, batched add/sample, remove per-env loop |
| `mlsnake/agents/dqn_agent.py` | MODIFY | Conditional buffer creation (GPU vs CPU) |
| `mlsnake/agents/qrdqn_agent.py` | MODIFY | GPU-path `_learn_step()` reads from GPU tensors directly |
| `mlsnake/training/runners/nstep.py` | MODIFY | Add `batched_nstep_return()` tensor function |
| `configs/snake_env_gpu.yaml` | MODIFY | Tune `training_frequency` for GPU |

### New Test Files

| File | Description |
|------|-------------|
| `tests/replay/test_gpu_buffer.py` | Unit tests for GPUReplayBuffer |
| `tests/training/test_gpu_buffer_integration.py` | Integration: GPU buffer + learn step |
| `benchmarks/bench_gpu_buffer.py` | Throughput comparison: CPU PER vs GPU uniform |

---

## 4. Implementation Phases

---

### Phase 1: GPU Replay Buffer Core

**Goal**: Implement `GPUReplayBuffer` with the same logical interface as
`PrioritizedReplayBuffer` but backed by CUDA tensors and uniform sampling.

**File**: `mlsnake/replay/gpu_buffer.py` (NEW, <=300 lines)

#### Interface Specification

```python
class GPUReplayBuffer:
    """GPU-resident replay buffer with uniform sampling.

    All storage tensors live on `device` (typically cuda:0).
    Eliminates CPU-GPU transfer in the training hot loop.
    """

    def __init__(
        self,
        capacity: int,
        obs_shape: tuple[int, ...],   # e.g. (16, 12, 12)
        device: torch.device,
        dtype: torch.dtype = torch.uint8,
    ) -> None: ...

    def add_batch(
        self,
        obs: torch.Tensor,       # (B, C, H, W) uint8 on device
        actions: torch.Tensor,    # (B,) int64 on device
        rewards: torch.Tensor,    # (B,) float32 on device
        next_obs: torch.Tensor,   # (B,) uint8 on device
        dones: torch.Tensor,      # (B,) bool on device
        discounts: torch.Tensor,  # (B,) float32 on device
    ) -> None: ...

    def sample(self, batch_size: int) -> dict[str, torch.Tensor]:
        """Return dict with keys: obs, obs_next, actions, rewards,
        terminals, discounts, weights (all ones), indices.
        All tensors on self.device. Same key names as PrioritizedReplayBuffer.
        """
        ...

    @property
    def size(self) -> int: ...

    def update_priorities(
        self,
        indices: torch.Tensor,
        td_errors: torch.Tensor,
    ) -> None:
        """No-op for uniform buffer. Keeps interface compatible."""
        pass
```

**Key design decisions**:
- **Uniform sampling** via `torch.randint` (no SumTree) -- GPU-friendly, O(1) per sample
- **Circular buffer** with `self.pos` pointer, same as CPU buffer
- `add_batch()` accepts full batched tensors (no per-element Python loop)
- `sample()` returns dict with **same key names** as existing buffer for drop-in compatibility
- `weights` always returns `torch.ones()` (uniform = equal importance weights)
- `update_priorities()` is a no-op stub to maintain interface parity

**GPU Memory Budget** (at capacity=200,000, obs_shape=(16,12,12)):
- obs: 200,000 x 16 x 12 x 12 x 1 byte = 442 MB
- next_obs: 442 MB
- actions + rewards + dones + discounts: ~3 MB
- **Total: ~887 MB** (well within 4 GB budget)

#### Phase 1 Acceptance Criteria

- [ ] `GPUReplayBuffer` can be instantiated on `cuda:0`
- [ ] `add_batch()` correctly writes to circular buffer (wraps at capacity)
- [ ] `sample()` returns tensors on same device with correct shapes and dtypes
- [ ] `sample()` only returns valid indices (< self.size)
- [ ] `update_priorities()` is callable without error (no-op)
- [ ] All tensors stay on GPU (no `.cpu()` calls in any method)
- [ ] Memory usage <= 1 GB for capacity=200,000

#### Phase 1 Verification

```bash
pytest tests/replay/test_gpu_buffer.py -v
```

Test cases to write in `tests/replay/test_gpu_buffer.py`:
1. `test_add_and_sample_basic` -- add 100 items, sample 32, verify shapes/device
2. `test_circular_wrap` -- add more than capacity, verify oldest overwritten
3. `test_sample_respects_size` -- with 50 items, sample(32) returns indices < 50
4. `test_batch_add_shapes` -- add_batch with B=256, verify all stored correctly
5. `test_sample_dict_keys` -- verify output dict has same keys as PER buffer
6. `test_all_tensors_on_device` -- verify no tensor is on CPU
7. `test_update_priorities_noop` -- call update_priorities, verify no error

---

### Phase 2: Batched N-Step Returns on GPU

**Goal**: Replace the per-env `_NStepAdder` Python loop with a batched tensor
operation that computes n-step returns for all environments simultaneously.

**File**: `mlsnake/training/runners/nstep.py` (MODIFY, add function)

#### Interface Specification

```python
def batched_nstep_return(
    rewards: torch.Tensor,     # (n_step, B) float32 on device
    dones: torch.Tensor,       # (n_step, B) bool on device
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute n-step discounted returns for a batch of environments.

    Args:
        rewards: Reward at each of the n steps, shape (n_step, B).
        dones: Terminal flag at each step, shape (n_step, B).
        gamma: Discount factor.

    Returns:
        returns: (B,) float32 -- n-step discounted return.
        effective_n: (B,) int64 -- actual horizon (may be < n_step if done early).
        discounts: (B,) float32 -- gamma ** effective_n for bootstrapping.
    """
    ...
```

**Implementation strategy** (for the common case n_step=1):
- When `n_step == 1`: simply return `(rewards[0], ones, gamma * ones)` -- trivial
- When `n_step > 1`: use `torch.cumprod` on `(1 - dones.float())` to compute
  effective horizons, then vectorized `gamma ** i` weighted sum

**Note**: The current config uses `n_step: 1`, so the n_step=1 fast path is the
critical path. The general case must still be correct for future use.

#### Phase 2 Acceptance Criteria

- [ ] `batched_nstep_return()` with n_step=1 returns correct values
- [ ] `batched_nstep_return()` with n_step=3 matches per-env `_NStepAdder` output
- [ ] All computation stays on GPU (no `.cpu()` calls)
- [ ] Existing `_NStepAdder` class is NOT removed (used by CPU runners)

#### Phase 2 Verification

```bash
pytest tests/training/test_batched_nstep.py -v
```

Test cases for `tests/training/test_batched_nstep.py`:
1. `test_nstep_1_trivial` -- n=1, verify returns == rewards, discount == gamma
2. `test_nstep_3_no_done` -- n=3 with no terminals, verify cumulative discount
3. `test_nstep_3_early_done` -- done at step 2, verify truncated horizon
4. `test_matches_cpu_adder` -- compare against `_NStepAdder` output for 100 random sequences
5. `test_all_tensors_on_device` -- verify no CPU tensors

---

### Phase 3: GPU-Resident Training Loop

**Goal**: Rewrite `gpu_vector.py` to use `GPUReplayBuffer` and
`batched_nstep_return()`, eliminating all CPU-GPU transfers in the hot loop.

**File**: `mlsnake/training/runners/gpu_vector.py` (MODIFY)

#### Key Changes

1. **Replace CPU buffer with GPU buffer**:
   ```python
   # BEFORE (line 118): 256 _NStepAdder objects
   nstep_adders = [_NStepAdder(...) for _ in range(n_envs)]

   # AFTER: single GPUReplayBuffer
   from mlsnake.replay.gpu_buffer import GPUReplayBuffer
   gpu_buffer = GPUReplayBuffer(
       capacity=int(agent.config.agent.buffer_size),
       obs_shape=agent.obs_shape,
       device=agent.device,
   )
   ```

2. **Replace per-env Python loop with batched add**:
   ```python
   # BEFORE (lines 161-179): for i in range(n_envs): ...
   # AFTER: single batched call
   gpu_buffer.add_batch(obs, actions, shaped_rewards, next_obs_for_buffer, terminals, discounts)
   ```

3. **Replace CPU `_learn_step()` with GPU-native learning**:
   - `buffer.sample()` returns CUDA tensors directly (no `torch.from_numpy().to(device)`)
   - `update_priorities()` is a no-op (no `td.cpu().numpy()` -- eliminates CUDA sync!)
   - This requires a new method or modification to `_learn_step()` in the agent

4. **Batch the learning cadence**:
   ```python
   # BEFORE (lines 183-186): for k in range(n_envs): if step_i % freq == 0: ...
   # AFTER: compute number of learn steps directly
   n_learns = max(0, (base + n_envs) // freq - base // freq)
   for _ in range(n_learns):
       agent._learn_step_gpu(gpu_buffer)  # or reuse _learn_step with GPU dict
   ```

5. **Remove all `_tensor_to_numpy_batch()` calls** (lines 151-158):
   - No GPU-to-CPU transfer needed since buffer is on GPU
   - Only exception: episode-end logging (infrequent, amortized)

#### Agent-Side Changes

**File**: `mlsnake/agents/dqn_agent.py` (MODIFY)

Add method `_learn_step_from_gpu_batch(self, batch: dict[str, torch.Tensor])`:
- Same logic as `_learn_step()` but skips `torch.from_numpy().to(device)` conversion
- Skips `td.cpu().numpy()` and `buffer.update_priorities()` (uniform buffer)
- Or: modify existing `_learn_step()` to accept an optional pre-built batch dict

**File**: `mlsnake/agents/qrdqn_agent.py` (MODIFY)
- Same pattern: add `_learn_step_from_gpu_batch()` override

**Simplest approach**: Add a `_prepare_batch(self)` method that returns a dict of
GPU tensors. For CPU path: `buffer.sample()` + `from_numpy().to(device)`.
For GPU path: `gpu_buffer.sample()` directly. Then `_learn_step()` calls
`_prepare_batch()` internally, detecting whether the buffer returns numpy or torch.

#### Phase 3 Acceptance Criteria

- [ ] `gpu_vector.py` no longer imports or uses `_tensor_to_numpy_batch`
- [ ] `gpu_vector.py` no longer contains `for i in range(n_envs)` per-step loop
- [ ] No `.cpu()` or `.numpy()` calls in the hot loop (except for episode-end logging)
- [ ] CPU training paths (`vector_backend: "async"/"sync"`) still work unchanged
- [ ] All 134+ existing tests pass
- [ ] GPU buffer is used only when `vector_backend == "gpu"`

#### Phase 3 Verification

```bash
# All existing tests still pass
pytest -q

# GPU-specific integration test
pytest tests/training/test_gpu_buffer_integration.py -v

# Short training smoke test (100 episodes)
python3 -c "
from mlsnake.config import load_config
from mlsnake.training.pipeline import run_training
cfg_path = 'configs/snake_env_gpu.yaml'
# Will be verified via training output
" 2>&1 | head -20
```

Test cases for `tests/training/test_gpu_buffer_integration.py`:
1. `test_gpu_buffer_learn_step` -- create agent + GPU buffer, fill buffer, call learn, verify no error
2. `test_gpu_loop_no_cpu_transfer` -- mock `torch.Tensor.cpu` and verify it's never called in hot loop
3. `test_gpu_loop_episode_logging` -- verify episode stats are still emitted correctly

---

### Phase 4: Config Tuning & Batch Learning Optimization

**Goal**: Tune `training_frequency` and other hyperparameters for optimal
GPU throughput, reducing learn-step-per-outer-loop from 8 to 1.

**File**: `configs/snake_env_gpu.yaml` (MODIFY)

#### Config Changes

```yaml
# Change training_frequency to match num_envs for 1 learn step per outer loop
training_frequency: 256   # was 32 -> 8 learns/loop; now 256 -> 1 learn/loop

# Increase batch_size to compensate for fewer learn steps
batch_size: 4096          # was 2048; doubled to maintain gradient quality

# Adjust start_training to be >= batch_size
start_training: 5000      # was 3000; must be >= batch_size (4096)

# Buffer size stays 200000 (sufficient for uniform sampling)
```

**Rationale**: With 256 envs doing 1 env step each, and `training_frequency=256`,
we get exactly 1 learn step per outer loop. This reduces CPU-GPU sync from ~8
to ~1 per loop. The larger `batch_size=4096` compensates by including more
experience per gradient update.

#### Phase 4 Acceptance Criteria

- [ ] Config loads without validation errors
- [ ] Training starts and completes without crashes
- [ ] `training_frequency=256` results in exactly 1 `_learn_step` per outer loop
- [ ] No regression in learning quality over 500K steps (foods/episode >= baseline)

#### Phase 4 Verification

```bash
# Config validation
python3 -c "from mlsnake.config import load_config; load_config('configs/snake_env_gpu.yaml')"

# Short training run (verify loop count)
python3 -m mlsnake train configs/snake_env_gpu.yaml 2>&1 | head -30
```

---

### Phase 5: Throughput Benchmark & Regression Test

**Goal**: Measure and document the throughput improvement. Create a benchmark
script that compares CPU-PER vs GPU-uniform buffer performance.

**File**: `benchmarks/bench_gpu_buffer.py` (NEW, <=200 lines)

#### Benchmark Design

```python
def bench_buffer_throughput():
    """Compare:
    1. CPU PER buffer: add x256 + sample(2048) + update_priorities
    2. GPU uniform buffer: add_batch(256) + sample(2048)

    Report: operations/second, speedup ratio
    """
    ...

def bench_training_loop():
    """Compare wall-clock time for 10,000 env steps:
    1. Current gpu_vector.py with CPU buffer (if still accessible)
    2. New gpu_vector.py with GPU buffer

    Report: steps/second, ms/outer_loop, speedup ratio
    """
    ...
```

#### Phase 5 Acceptance Criteria

- [ ] Benchmark script runs without errors
- [ ] GPU buffer `add_batch + sample` is >= 5x faster than CPU PER `add x256 + sample`
- [ ] Full training loop is >= 3x faster than baseline (measured end-to-end)
- [ ] All 134+ existing tests pass (final regression check)
- [ ] `pytest -q` exits with 0

#### Phase 5 Verification

```bash
python3 benchmarks/bench_gpu_buffer.py
pytest -q
```

---

## 5. Overall Acceptance Criteria

| # | Criterion | Verification |
|---|-----------|--------------|
| 1 | All existing tests pass | `pytest -q` exits 0, >= 134 tests |
| 2 | GPU buffer unit tests pass | `pytest tests/replay/test_gpu_buffer.py -v` |
| 3 | Batched n-step tests pass | `pytest tests/training/test_batched_nstep.py -v` |
| 4 | Integration tests pass | `pytest tests/training/test_gpu_buffer_integration.py -v` |
| 5 | CPU backends unaffected | `pytest tests/training/test_gpu_vector.py -v` (existing) |
| 6 | No CPU tensor in GPU hot loop | grep for `.cpu()` / `.numpy()` in modified gpu_vector.py returns 0 hits in hot loop |
| 7 | GPU memory <= 4 GB | `nvidia-smi` during training shows <= 4 GB used |
| 8 | Throughput >= 3x improvement | `benchmarks/bench_gpu_buffer.py` reports >= 3x |
| 9 | Training produces valid model | 500K step run completes, `snake_dqn.pth` is saved |
| 10 | Code quality | Comment rate >= 15%, no file > 500 lines |

---

## 6. Risk Register

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| GPU OOM with 200K buffer | Low | High | Capacity fallback to 100K; uint8 storage saves 4x vs float32 |
| Uniform sampling hurts convergence | Medium | Medium | Increase batch_size to 4096; monitor foods/episode curve |
| Agent `_learn_step` tightly coupled to numpy | Medium | Medium | Add `_prepare_batch()` abstraction, not modify existing path |
| n_step > 1 batched logic edge cases | Low | Low | Current config uses n_step=1; general case tested separately |
| Existing CPU tests break | Low | High | GPU buffer is opt-in via `vector_backend: "gpu"` only |

---

## 7. File Inventory

### New Files (4)
- `mlsnake/replay/gpu_buffer.py` -- GPU-resident uniform replay buffer
- `tests/replay/test_gpu_buffer.py` -- GPU buffer unit tests
- `tests/training/test_batched_nstep.py` -- Batched n-step return tests
- `tests/training/test_gpu_buffer_integration.py` -- GPU training integration tests
- `benchmarks/bench_gpu_buffer.py` -- Throughput benchmark

### Modified Files (6)
- `mlsnake/replay/__init__.py` -- Export GPUReplayBuffer
- `mlsnake/training/runners/gpu_vector.py` -- Use GPU buffer, remove per-env loop
- `mlsnake/training/runners/nstep.py` -- Add `batched_nstep_return()` function
- `mlsnake/agents/dqn_agent.py` -- Add `_prepare_batch()` / GPU-aware learning
- `mlsnake/agents/qrdqn_agent.py` -- Override for QR-DQN GPU learning path
- `configs/snake_env_gpu.yaml` -- Tune training_frequency, batch_size

### Untouched (must not modify)
- `mlsnake/core/*` -- Pure game logic
- `mlsnake/replay/per_buffer.py` -- Existing CPU PER buffer
- `mlsnake/replay/sumtree.py` -- Existing SumTree
- `mlsnake/replay/transition.py` -- Transition dataclass
- `mlsnake/env/tensor_snake_env.py` -- GPU environment (already working)
- `mlsnake/training/runners/single.py` -- Single-env CPU runner
- `mlsnake/training/runners/vector.py` -- CPU vector runner
- `configs/snake_env_default.yaml` -- Default CPU config

---

## 8. Implementation Order & Dependencies

```
Phase 1 (GPU Buffer)
    |
    v
Phase 2 (Batched N-Step) ----+
    |                         |
    v                         v
Phase 3 (GPU Training Loop) -- depends on both Phase 1 and Phase 2
    |
    v
Phase 4 (Config Tuning)
    |
    v
Phase 5 (Benchmark & Verify)
```

Phase 1 and Phase 2 are independent and can be implemented in parallel.
Phase 3 depends on both. Phases 4 and 5 are sequential.

---

## 9. Codex Startup Prompt

Below is the startup prompt to feed to OpenAI Codex for executing this plan.

---

```
You are implementing GPU Replay Buffer optimization for a Snake RL training pipeline.

## Context
- This is a PyTorch-based Snake DQN project (QR-DQN + PER + Dueling heads)
- GPU environment vectorization is already implemented and working (TensorSnakeEnv)
- Current bottleneck: CPU-resident replay buffer forces GPU<->CPU transfers every step
- Your task: implement a GPU-resident replay buffer and integrate it into the training loop

## Key Files to Read First
1. `PLAN.md` -- Complete task specification (READ THIS ENTIRELY FIRST)
2. `CLAUDE.md` -- Repository conventions and constraints
3. `mlsnake/replay/per_buffer.py` -- Existing CPU PER buffer (reference interface)
4. `mlsnake/replay/gpu_buffer.py` -- You will CREATE this
5. `mlsnake/training/runners/gpu_vector.py` -- Current GPU training loop (you will MODIFY)
6. `mlsnake/agents/dqn_agent.py` -- Agent with buffer creation (you will MODIFY)
7. `mlsnake/agents/qrdqn_agent.py` -- QR-DQN agent (you will MODIFY)
8. `mlsnake/training/runners/nstep.py` -- N-step adder (you will ADD batched function)
9. `configs/snake_env_gpu.yaml` -- GPU training config (you will TUNE)

## Critical Constraints
- DO NOT modify `mlsnake/core/*`, `mlsnake/replay/per_buffer.py`, `mlsnake/replay/sumtree.py`
- DO NOT modify `mlsnake/replay/transition.py`, `configs/snake_env_default.yaml`
- DO NOT modify CPU training paths (single.py, vector.py) -- they must keep working
- All existing 134+ tests must continue to pass
- Single file <= 500 lines, comment rate >= 15%
- GPU memory for replay buffer must be <= 4 GB

## Implementation Order
1. Phase 1: Create `mlsnake/replay/gpu_buffer.py` + `tests/replay/test_gpu_buffer.py`
2. Phase 2: Add `batched_nstep_return()` to `nstep.py` + `tests/training/test_batched_nstep.py`
3. Phase 3: Rewrite `gpu_vector.py` to use GPU buffer + modify agent learn path
4. Phase 4: Tune `configs/snake_env_gpu.yaml` (training_frequency=256, batch_size=4096)
5. Phase 5: Create `benchmarks/bench_gpu_buffer.py`, run final `pytest -q`

## Key Interface: GPUReplayBuffer.sample() must return dict with these exact keys:
  obs, obs_next, actions, rewards, terminals, discounts, weights, indices
  (same keys as PrioritizedReplayBuffer.sample() for drop-in compatibility)

## Testing
After EACH phase, run `pytest -q` to verify no regressions.
After ALL phases, run `pytest -q` and confirm >= 134 tests pass with 0 failures.
```
