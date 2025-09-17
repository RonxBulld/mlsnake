# Examples 目录

此目录包含贪吃蛇AI项目的示例脚本。

## 文件说明

### `demo_grid.py`
基础的网格演示脚本，展示游戏网格的基本功能。

### `terminal_launcher.py`
终端启动器，提供命令行界面来运行不同的训练配置。

### `train_examples.py`
**新增** - 高级训练算法使用示例

展示如何使用 `train.py` 调用不同的深度强化学习算法：

- **Rainbow DQN** - 包含PER、Noisy Nets等高级特性
- **PPO** - 策略梯度方法
- **基础DQN** - 传统Q学习算法

#### 使用方法

```bash
# 运行交互式示例
python examples/train_examples.py

# 或者直接运行训练
python train.py --config rainbow_quick
python train.py --algorithm ppo --max-episodes 500
```

#### 主要功能

- 🌈 Rainbow DQN快速训练示例
- 🤖 PPO算法训练示例
- ⚙️ 自定义配置示例
- 🏁 高性能训练示例
- 🔬 消融实验示例

## 快速开始

1. **选择算法**：
   ```bash
   python train.py --algorithm rainbow_dqn
   ```

2. **使用预定义配置**：
   ```bash
   python train.py --config rainbow_quick
   ```

3. **查看所有示例**：
   ```bash
   python examples/train_examples.py
   ```

## 可用配置

- `rainbow_quick` - Rainbow DQN快速训练
- `ppo_quick` - PPO快速训练
- `rainbow_full` - Rainbow DQN高性能训练
- `ppo_full` - PPO高性能训练
- `rainbow_no_channels` - Rainbow DQN消融实验
- `ppo_no_channels` - PPO消融实验
