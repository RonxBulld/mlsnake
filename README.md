# MLSnake 项目指南

## 简介

- 以 GPU-native `TensorSnakeEnv` + 纯 PyTorch 为主训练路径的贪吃蛇强化学习项目，并保留兼容用的 Gymnasium `SnakeEnv`。
- 特性：CHW uint8 观测、PER + Dueling Double DQN、软/硬目标网络、TensorBoard 日志、新近性加权采样、离线曲线。
- 目标：精简、可复现、易改造，不依赖外部 RL 框架。

## 目录结构

- `mlsnake/core/`：纯游戏逻辑（Point、GameStateTuple、步进辅助），无副作用。
- `mlsnake/env/`：环境实现与兼容层；主训练路径是 GPU-native `TensorSnakeEnv`，同时保留 Gymnasium 兼容的 `SnakeEnv`。
- `mlsnake/env/wrappers/`：精简版 `MultiChannelFrameStacker`。
- `mlsnake/agents/`：独立的 PER + Dueling Double DQN 智能体（仅 PyTorch）。
- `mlsnake/replay/`：基于 SumTree 的优先级回放，含重要性采样与新近性偏置。
- `mlsnake/models/`：适配 CHW uint8 输入的 Dueling DQN 主干。
- `mlsnake/utils/logging.py`：轻量 TensorBoard 日志封装（`SummaryWriter`）。
- `train_snake_dqn.py`：训练入口（薄包装），读取 `configs/snake_env_default.yaml`。
- `configs/snake_env_default.yaml`：环境/模型/训练/日志的统一配置。
- `analyze_training_results.py`：训练后分析工具（薄包装）。
- `tests/`：Pytest 单元测试（环境与回放池）。

## 架构

- **单一主包**：源码集中在 `mlsnake/`，根目录仅保留配置与入口薄包装
- **分层明确**：`core` 负责纯规则，`env` 负责环境实现与兼容层（主路径为 GPU-native `TensorSnakeEnv`，保留 Gymnasium 兼容 `SnakeEnv`），`models/replay/agents` 负责 RL 内核，`training/evaluation/analysis` 负责应用编排，`cli/visualization` 负责接口与观测
- **依赖方向清晰**：训练循环位于 `training/`，`agents/` 不再反向依赖 `training/`；环境奖励通过组合 `RewardShaper` 完成，`env/` 不再依赖 `config/` 中的行为函数

```mermaid
flowchart TD
    subgraph L7 [第7层 用户入口]
        cli[cli]
    end
    subgraph L6 [第6层 编排]
        training[training]
        evaluation[evaluation]
        analysis[analysis]
        viz[visualization]
    end
    subgraph L5 [第5层]
        agents[agents]
    end
    subgraph L4 [第4层]
        models[models]
        replay[replay]
    end
    subgraph L3 [第3层]
        env[env]
    end
    subgraph L2 [第2层]
        core[core]
    end
    subgraph L1 [第1层]
        config[config]
    end
    subgraph L0 [基础设施]
        utils[utils]
    end
    cli --> training
    cli --> evaluation
    cli --> analysis
    cli --> viz
    training --> agents
    training --> env
    training --> config
    evaluation --> agents
    evaluation --> env
    evaluation --> config
    analysis --> config
    analysis --> utils
    viz --> env
    agents --> models
    agents --> replay
    env --> core
    config --> utils
```

注：`utils` 仅承载技术性基础设施；新的业务切片应落到明确的应用层模块，而不是继续堆入 `utils/`。

## 快速上手

1) 安装依赖：`pip install -r requirements.txt`
2) 开始训练：`python3 train_snake_dqn.py` 或 `python3 -m mlsnake train`
   - 模型：`models/snake_dqn/snake_dqn.pth`
   - 曲线：`food_curve.png`、`snake_rewards_final.png`
3) 打开 TensorBoard：`tensorboard --logdir logs/snake_dqn`

可选：通过环境变量或参数指定自定义配置文件路径（如你在本地复制并修改了配置）：

- 使用环境变量：`SNAKE_CONFIG=path/to/your_config.yaml python3 train_snake_dqn.py`
- 或者：`python3 train_snake_dqn.py path/to/your_config.yaml`

训练入口默认仍读取 `configs/snake_env_default.yaml`（或根目录 `snake_env_config.yaml` 回退），以保持兼容性。

研究、调优与基准测试应统一使用 GPU-native 配置 `configs/snake_env_gpu.yaml`，或显式设置 `vector_backend: "gpu"`；`single-env`、`sync`、`async` 等 CPU/Gymnasium 训练路径仅保留给兼容与调试场景，视为 deprecated。

## 配置说明（`configs/snake_env_default.yaml`）

- 运行时加载会先校验，再转换为轻量 typed config：`mlsnake.config.SnakeConfig`。
- 应用编排层优先使用 `config.runtime`、`config.env`、`config.agent` 这类 section；`env/` 仍保持对 `config` 包无直接依赖，并通过 `SnakeEnvSettings` / `RewardSettings` 接收环境所需的局部配置。
- 当前仓库同时支持 GPU-native `vector_backend: "gpu"` 与兼容性 CPU/Gymnasium 后端；但在研究、调优、实验对比和性能结论中，应只将 GPU-native 路径视为受支持基线。

- 通用
  - `project_name`：运行名前缀。
  - `logger`：`tensorboard` 或 `none`。
  - `device`：`cpu` 或 `cuda:0`（若无 CUDA 自动回退 CPU）。
- 环境
  - `env_seed`：随机种子（同步到 Python/NumPy/Torch 与环境）。
  - `max_episode_steps`：单局最大步数。
  - `frame_stack`：帧堆叠数（C 为 `4 * frame_stack`）。
  - `render`：人类观察时可开启，训练时建议关闭。
  - `render_mode`：`human`（pygame）或 `rgb_array`。
  - `fps`：渲染帧率（仅 human 模式）。
  - 奖励、模型、训练、PER 等详见配置文件内注释。

## 环境接口

- 观测：CHW uint8，范围 [0,255]，形状 `(4 * frame_stack, H, W)`。
- 动作：`Discrete(3)` → 0=左转，1=直行，2=右转。
- 渲染：`human`（pygame 窗口）或 `rgb_array`（返回 numpy 图像）。
- 统计：`episode_scores_history` 记录“每局吃到食物数”。

## 训练细节

- Dueling DQN：卷积 → MLP 主干 → 价值/优势双头，合成 `Q = V + (A - mean(A))`。
- 输入缩放：网络内部将 uint8 观测归一化到 [0,1]。
- Double DQN：在线网选 `argmax_a Q(s', a)`，目标网评估该动作的 Q 值。
- PER：按比例优先级 + 重要性采样权重；Huber 损失。
- 目标更新：软更新（`tau`）或周期性硬拷贝（`sync_frequency`）。
- ε-贪心：`start_greedy` → `end_greedy` 线性衰减，步数由 `decay_step_greedy` 控制。
- 新近性采样：为每个叶子优先级乘以新旧度因子。

## 日志与可视化

- TensorBoard 标量：`loss/td_loss`、`q/means`、`episode/foods`、`charts/epsilon` 等。
- 离线 PNG：`food_curve.png`、`snake_rewards_final.png`。
- 训练后分析：`python3 analyze_training_results.py logs/snake_dqn` 或 `python3 -m mlsnake analyze logs/snake_dqn`。
- 结构化评估摘要：`python3 -m mlsnake eval --config <cfg> --model <pth> --summary-json /tmp/mlsnake/eval_summary.json`
  - 评估 JSON 现包含 `foods/returns` 的 `p10`、`p25`、`bottom_decile_mean` 以及 `reasons_ratio`
  - 可选 `--safe-greedy` 诊断模式：若 greedy 动作会立刻撞墙/撞身体，则退回到次优安全动作
- 多实验对比：`python3 compare_tuning_runs.py <exp1_analysis_dir> <exp2_analysis_dir> -o /tmp/mlsnake/experiment_comparison.md`
  - 对比报告默认优先满足稳定性门槛：`starvation_ratio <= 10%` 且 `eval_std_foods <= 4.50`

## 测试

- 运行：`pytest -q`
- 覆盖：环境观测、PER 基本行为、新近性偏置偏好等。

## 容器

- 构建：`docker build -t mlsnake .`
- 运行：`docker run --rm -it mlsnake`

## 开发者与 AI 协作

本项目使用 `AGENTS.md` 作为 Cursor 等 AI 助手的仓库规则文件，定义项目约束、测试约定与提交规范。修改代码时请参考 `AGENTS.md` 中的 Hard constraints 与 Definition of done。

## 故障排除

- 无 CUDA：自动回退 CPU；可在配置中显式设置 `device: cpu`。
- 服务器无图形：保持 `render: False`，通过 TensorBoard/PNG 观察训练。
- 未安装 TensorBoard：日志器自动降级为 NoOp；安装 `pip install tensorboard` 启用。
