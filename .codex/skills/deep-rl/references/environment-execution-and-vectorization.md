# Environment Execution And Vectorization

Use this file when the user asks about running environments on GPU, keeping simulation and policy on the same device, reducing CPU-GPU transfers, or vectorizing environment execution for throughput.

## Execution Topologies

| Topology | What it means | Good fit | Main tradeoff |
| --- | --- | --- | --- |
| CPU env + GPU policy | Environment steps on CPU, policy forward runs on GPU | Standard Gymnasium baselines and custom Python envs | Frequent host-device copies can dominate throughput |
| CPU vectorized env + batched GPU inference | Many CPU env replicas stepped together, policy sees batched tensors | Existing Gymnasium envs that are not GPU-native | Better than single-env loops, but still limited by CPU stepping and copies |
| GPU-native env + GPU policy | Simulation and policy remain on the accelerator | Isaac Gym/Lab, Brax, CuLE, Pgx, WarpDrive-style systems | Requires environment support and often a different stack |
| Distributed actors + centralized inference | Many actors collect experience while inference is batched centrally on accelerators | Large-scale collection systems | Communication design becomes a first-class concern |

## CPU-Side Vectorization And Batching

| Method | Core value | Evidence | Source |
| --- | --- | --- | --- |
| Gymnasium vector envs | Standard batched env API for multiple sub-envs | `VectorEnv` exposes batched action and observation spaces and `gymnasium.make_vec()` creates vector environments | https://gymnasium.farama.org/main/api/vector/ |
| TorchRL `ParallelEnv` | One env per process with shared-memory or memmap TensorDict transfer | `ParallelEnv` creates one environment per process and passes TensorDicts via shared memory or memory map | https://docs.pytorch.org/rl/main/reference/generated/torchrl.envs.ParallelEnv.html |
| EnvPool | High-throughput environment execution engine | Reports one million Atari FPS and three million MuJoCo FPS on high-end hardware | https://arxiv.org/abs/2206.10558 |

## GPU-Native Or Accelerator-Native Environment Execution

| System | Core value | Evidence | Source |
| --- | --- | --- | --- |
| Isaac Gym / Isaac Lab | GPU-accelerated robotics simulation for end-to-end RL | NVIDIA positions Isaac Gym as end-to-end RL for robotics, and Isaac Lab continues the GPU-native vectorized training paradigm | https://developer.nvidia.com/blog/introducing-isaac-gym-rl-for-robotics/ |
| TorchRL + IsaacLab | Practical same-stack guidance for CUDA envs | IsaacLab envs are described as pre-vectorized on GPU, and TorchRL recommends a single collector with `no_cuda_sync=True` | https://docs.pytorch.org/rl/main/reference/isaaclab.html |
| Brax | Accelerator-oriented rigid-body simulation in JAX | Brax focuses on performance and parallelism on accelerators | https://arxiv.org/abs/2106.13281 |
| CuLE | CUDA port of the Atari Learning Environment | Provides an Atari environment stack that lives in CUDA space | https://github.com/NVlabs/cule |
| Pgx | Hardware-accelerated parallel game simulators | Provides fast RL benchmark game simulators such as chess, shogi, and Go | https://arxiv.org/abs/2303.17503 |
| WarpDrive | End-to-end RL on GPU with CUDA or Numba env layer | The project reports higher speed on a single A100 and emphasizes keeping simulation + learning on GPU | https://jmlr.org/papers/v23/22-0185.html |

## Reducing CPU-GPU Interaction

| Pattern | Why it helps | Evidence | Source |
| --- | --- | --- | --- |
| Same-device env + policy | Avoids copying observations/actions every step | IsaacLab guidance assumes CUDA-native envs and highlights `no_cuda_sync=True` for GPU envs | https://docs.pytorch.org/rl/main/reference/isaaclab.html |
| Centralized batched inference | Reduces redundant inference overhead and communication inefficiency | SEED RL attributes scalability to centralized inference and an optimized communication layer | https://arxiv.org/abs/1910.06591 |
| Batched TensorDict or vector env interfaces | Replaces per-env Python stepping with batched transport | TorchRL and Gymnasium both provide batched env abstractions | https://docs.pytorch.org/rl/main/reference/generated/torchrl.envs.ParallelEnv.html |

## Selection Rules

- If the current environment is a standard Python or Gymnasium env, try vectorization and batched stepping before redesigning around a GPU-native simulator.
- If the simulator already supports accelerator-native stepping, keep observations, actions, rewards, and done flags on-device whenever practical.
- If the user reports poor throughput, ask whether the hot path is:
  - `env.step`
  - host-device transfer
  - policy inference
  - replay/storage
  - distributed communication
- If the task is robotics or physics-heavy and collection dominates training time, GPU-native simulators may justify their extra complexity.
- If the task is a lightweight custom game or Python-only env, CPU vectorization may provide most of the value without a major stack change.

## Anti-Patterns

- Calling `.cpu()`, `.numpy()`, or `.item()` in the inner rollout loop unless strictly required.
- Stepping one environment at a time in Python when the interface can be batched.
- Assuming the model is the bottleneck without measuring environment throughput.
- Forcing synchronization points in CUDA-native pipelines unless debugging requires them.
- Recommending a full simulator migration before testing a vectorized baseline.

## Default Advice For A Gymnasium + PyTorch Baseline

For a repo like `mlsnake`, prefer this order:

1. Batch or vectorize the environment API.
2. Reduce Python loops and avoid unnecessary host-device copies.
3. Batch policy inference cleanly.
4. Only then evaluate whether a GPU-native simulator or accelerator-native env stack is worth the migration cost.
