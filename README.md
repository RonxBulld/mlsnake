mlsnake
=====

简洁的贪吃蛇强化学习项目（Xuance + PyTorch）。本版本：
- 移除了屏幕渲染 UI；
- 观测改为直接 CHW（通道优先）；
- 保留离线奖励曲线绘制能力。

安装
----

```bash
pip install -r requirements.txt
```

开发/调试依赖（可选）
-----------

```bash
pip install -r requirements-dev.txt
```

训练
----

```bash
python train_snake_dqn.py
```

- 从 `snake_env_config.yaml` 读取配置（含 `env_seed`）。
- 自定义 `SnakePerDuelingDDQNAgent` （见 `snake_agents.py`）组合了 PER、Double-DQN 目标与 Dueling Q 头，默认启用 soft target update 与梯度裁剪。
- 经验回放改为 20k 容量 + 256 batch，大幅提升样本多样性，学习率降至 3e-4 以抑制 Q 值振荡。
- 观测/奖励均启用 running mean/std 归一化，生存超过 100 步后会收到额外奖励以鼓励稳定策略。
- 训练结束在 `configs.model_dir` 下保存 `snake_dqn.pth`（若目录不存在会自动创建），日志则位于 `logs/snake_dqn/<seed_...>/`。

Docker 运行（可选）
-----------

```bash
docker build -t mlsnake .
docker run --rm -it mlsnake
```

观测/输入格式
---------

- 观测为 CHW：形状 `(4 * frame_stack, H, W)`，dtype `uint8`，范围 `0..255`。
- 每帧 4 通道：空地、蛇身、蛇头、食物 的 one-hot（墙体不单独编码）。

离线奖励曲线
--------

- 曲线说明：`XuanceSnakeEnv.plot_food_curve("food_curve.png")` 绘制每个 episode 吃到的食物数量；
  `XuanceSnakeEnv.plot_rewards_curve("snake_rewards.png")` 为兼容保留，但同样绘制的是 “每个 episode 食物数（非累积回报）”。

复现性
----

- 环境构造时读取 `env_seed`，设置 `random` 与 `numpy` 种子。

目录
--

- `snake_core.py`：核心纯函数
- `xuancesnakeenv.py`：环境封装（CHW 观测）
- `train_snake_dqn.py`：训练入口
- `snake_env_config.yaml`：配置
- `tests/`：核心单元测试（pytest）

测试
--

使用 pytest 运行单元测试：

```bash
pytest -q
```
