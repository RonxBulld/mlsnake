# MLSnake v2.0 迁移指南

## 架构变更

v2.0 将项目从顶层分散的 facade+_impl 结构重构为单一主包 `mlsnake/`，按领域分层组织。

## 路径映射

| 旧路径 | 新路径 |
|-------|--------|
| `snake_core.py` / `snake_core_impl/` | `mlsnake/core/` |
| `xuancesnakeenv.py` / `snake_env_impl/` | `mlsnake/env/` |
| `dqn_models.py` / `dqn_models_impl/` | `mlsnake/models/` |
| `replay_buffer.py` / `replay_buffer_impl/` | `mlsnake/replay/` |
| `snake_agents.py` / `snake_agents_impl/` | `mlsnake/agents/` + `mlsnake/training/` |
| `snake_visualizer.py` / `snake_visualizer_impl/` | `mlsnake/visualization/` |
| `analyze_results_impl/` | `mlsnake/analysis/` |
| `snake_env_config.yaml` | `configs/snake_env_default.yaml`（根目录 `snake_env_config.yaml` 仍作回退） |

## 入口点

- **训练**：`python train_snake_dqn.py` 或 `python -m mlsnake train`
- **评估**：`python eval_snake_dqn.py` 或 `python -m mlsnake eval`
- **分析**：`python analyze_training_results.py [log_dir]` 或 `python -m mlsnake analyze [log_dir]`

## Import 更新

```python
# 旧
from snake_core import Point, GameStateTuple
from xuancesnakeenv import XuanceSnakeEnv
from dqn_models import DuelingDQN
from replay_buffer import PrioritizedReplayBuffer
from snake_agents import SnakePerDuelingDDQNAgent

# 新
from mlsnake.core import Point, GameStateTuple
from mlsnake.env import XuanceSnakeEnv
from mlsnake.models import DuelingDQN
from mlsnake.replay import PrioritizedReplayBuffer
from mlsnake.agents import SnakePerDuelingDDQNAgent
```

## Docker

```bash
docker build -t mlsnake .
docker run --rm -it mlsnake  # 默认执行 python -m mlsnake train
```

## 设计决策

| 决策点 | 选择 | 依据 |
|--------|------|------|
| 薄包装实现 | 直接 import 调用 `cli.main` | 无 subprocess 开销，逻辑清晰 |
| 入口点 | `python -m mlsnake` 为主，根目录保留薄包装 | 统一入口 + 兼容旧脚本/Docker |
| 配置路径 | `configs/snake_env_default.yaml`，`SNAKE_CONFIG` 覆盖，回退 `snake_env_config.yaml` | 集中配置 + 平滑迁移 |
| 环境类名 | `SnakeEnv` 主名，`XuanceSnakeEnv` 别名 | 语义清晰 + 向后兼容 |
| 过渡期兼容 | 不做 deprecated re-export | v2.0 明确 breaking，简化维护 |
| requirements.txt | 保留，与 pyproject.toml 同步 | Docker/CI 兼容 |
