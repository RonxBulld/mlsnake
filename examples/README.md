# Examples 目录

此目录包含贪吃蛇AI项目的示例脚本。

## 文件说明

### `demo_grid.py`
基础的网格演示脚本，展示游戏网格的基本功能。

### `terminal_launcher.py`
终端启动器，提供命令行界面来运行不同的训练配置。

### `train_examples.py`
**新增** - 训练配置使用示例

展示如何使用 `train.py` 进行不同配置的训练：

- **快速训练** - 基础配置，适合快速验证
- **高性能训练** - 完整配置，获得最佳性能
- **调试模式** - 简短训练，用于开发测试
- **消融实验** - 对比不同配置的效果

#### 使用方法

```bash
# 运行交互式示例
python examples/train_examples.py

# 或者直接运行训练
python train.py --config quick_train
python train.py --config high_performance --max-episodes 500
```

#### 主要功能

- 🚀 快速训练演示
- 🏆 高性能训练示例
- 🔧 调试模式示例
- 🧪 消融实验示例
- 📊 模型评估示例

## 快速开始

1. **快速训练测试**：
   ```bash
   python train.py --config quick_train --experiment-name first_test
   ```

2. **高性能训练**：
   ```bash
   python train.py --config high_performance --experiment-name full_training
   ```

3. **查看所有示例**：
   ```bash
   python examples/train_examples.py
   ```

## 可用配置

### 基础配置
- `quick_train` - 快速训练配置（5-15分钟）
- `high_performance` - 高性能训练配置（2-8小时）
- `debug` - 调试配置

### 消融实验配置
- `reward_basic` - 基础奖励函数
- `reward_distance` - 距离奖励函数
- `reward_advanced` - 高级奖励函数
- `network_basic` - 基础网络架构
- `network_dueling` - Dueling网络架构
- `preproc_basic` - 基础状态预处理
- `preproc_distance` - 距离状态预处理
- `size_small` - 小尺寸网格（10x10）
- `size_medium` - 中等尺寸网格（15x15）
- `size_large` - 大尺寸网格（30x30）
