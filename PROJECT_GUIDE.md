MLSnake 项目指南
================

简介
----
- 以 Gymnasium + 纯 PyTorch 实现的贪吃蛇强化学习项目。
- 特性：CHW uint8 观测、PER + Dueling Double DQN、软/硬目标网络、TensorBoard 日志、新近性加权采样、离线曲线。
- 目标：精简、可复现、易改造，不依赖外部 RL 框架。

目录结构
--------
- `snake_core.py`：纯游戏逻辑（Point、GameStateTuple、步进辅助），无副作用。
- `xuancesnakeenv.py`：Gymnasium 环境；使用 `MultiChannelFrameStacker` 输出 CHW 堆叠。
- `frame_stacking.py`：精简版 `MultiChannelFrameStacker`。
- `snake_agents.py`：独立的 PER + Dueling Double DQN 智能体（仅 PyTorch）。
- `replay_buffer.py`：基于 SumTree 的优先级回放，含重要性采样与新近性偏置。
- `dqn_models.py`：适配 CHW uint8 输入的 Dueling DQN 主干。
- `logger.py`：轻量 TensorBoard 日志封装（`SummaryWriter`）。
- `train_snake_dqn.py`：训练入口，读取 `snake_env_config.yaml`。
- `snake_env_config.yaml`：环境/模型/训练/日志的统一配置。
- `analyze_training_results.py`：训练后分析工具。
- `tests/`：Pytest 单元测试（环境与回放池）。

快速上手
--------
1) 安装依赖：`pip install -r requirements.txt`
2) 开始训练：`python train_snake_dqn.py`
   - 模型：`models/snake_dqn/snake_dqn.pth`
   - 曲线：`food_curve.png`、`snake_rewards_final.png`
3) 打开 TensorBoard：`tensorboard --logdir logs/snake_dqn`

可选：通过环境变量或参数指定自定义配置文件路径（如你在本地复制并修改了配置）：

- 使用环境变量：`SNAKE_CONFIG=path/to/your_config.yaml python3 train_snake_dqn.py`
- 或者：`python3 train_snake_dqn.py path/to/your_config.yaml`

默认提供且建议使用的唯一配置为：`snake_env_config.yaml`（已合并最新调优项：更大回放、放缓的探索/β 退火、AMP、目标网 τ 预热、并行采样等）。

配置说明（`snake_env_config.yaml`）
-------------------------------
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
  - `auto_plot_food_curve`：按需自动保存“吃到食物数/局”曲线。
  - `food_curve_path`：曲线保存路径（脚本会覆盖为绝对路径）。
  - 奖励（新方案）：
    - `step_penalty`：每步时间成本（建议 -0.003）。
    - `base_food_reward`、`len_bonus_coef`（次线性长度加成）。
    - `use_potential_shaping`、`distance_coef`、`shape_gamma`（潜在函数塑形 φ(s)=-dist）。
    - `food_speed_bonus_c`、`food_speed_bonus_T`（越快吃到下一粒奖励越高）。
    - 退火：`shape_anneal_from_steps`、`shape_anneal_duration_steps`、`speed_anneal_from_steps`、`speed_anneal_duration_steps`。
    - 终止：`max_starvation_steps`（未进食超阈值视为饿死）。
- 模型（Dueling DQN）
  - `kernels`、`strides`、`filters`：卷积堆栈。
  - `fc_hidden_sizes`：卷积后 MLP 主干。
  - `activation`：主干激活函数（如 `relu`）。
- 训练
  - `seed`：全局种子。
  - `buffer_size`、`batch_size`。
  - `learning_rate`、`gamma`。
  - 探索：`start_greedy`、`end_greedy`、`decay_step_greedy`（线性衰减）。
  - 目标网络：`target_update_type`（`soft`/`hard`）、`target_tau`、`sync_frequency`。
  - 频率：`training_frequency`、`start_training`、`running_steps`。
  - 稳定性：`use_grad_clip`、`grad_clip_norm`。
- PER 与新近性采样
  - `PER_alpha`：优先级指数（0=均匀，1=完全按优先级）。
  - `PER_beta0`：重要性采样初值；按 `decay_step_greedy` 线性逼近 1.0。
  - `recency_bias`：0..1，按新旧度缩放优先级（0 关闭）。
  - `recency_power`：≥0，新近度幂指数（1=线性，>1 更强调最新）。
- 日志与保存
  - `log_dir`：TensorBoard 运行目录根。
  - `model_dir`：权重保存目录。

环境接口
--------
- 观测：CHW uint8，范围 [0,255]，形状 `(4 * frame_stack, H, W)`。
- 动作：`Discrete(3)` → 0=左转，1=直行，2=右转。
- 渲染：`human`（pygame 窗口）或 `rgb_array`（返回 numpy 图像）。
- 统计：`episode_scores_history` 记录“每局吃到食物数”；
  - 绘图辅助：`plot_food_curve(path)`、`plot_rewards_curve(path)`。

训练细节
--------
- Dueling DQN：卷积 → MLP 主干 → 价值/优势双头，合成 `Q = V + (A - mean(A))`。
- 输入缩放：网络内部将 uint8 观测归一化到 [0,1]。
- Double DQN：在线网选 `argmax_a Q(s', a)`，目标网评估该动作的 Q 值。
- PER：按比例优先级 + 重要性采样权重；Huber 损失。
- 目标更新：软更新（`tau`）或周期性硬拷贝（`sync_frequency`）。
- ε-贪心：`start_greedy` → `end_greedy` 线性衰减，步数由 `decay_step_greedy` 控制。
- 新近性采样：为每个叶子优先级乘以新旧度因子：
  - 归一化新近度 `r∈[0,1]`（1=最新），`factor = 1 + recency_bias * (2r - 1)`；
  - `recency_power` 可加剧对最新样本的偏好。

日志与可视化
------------
- TensorBoard 标量：
  - 更新步：`loss/td_loss`、`q/means`（predict/target）、`td/abs_stats`（mean/std）、`optim/lr`。
  - 回合：`episode/foods`、`episode/length`、`episode/return`。
  - 探索：`charts/epsilon`。
- 离线 PNG：`food_curve.png`、`snake_rewards_final.png`。
- 训练后分析：`python analyze_training_results.py logs/snake_dqn` 汇总曲线与趋势。

测试
----
- 运行：`pytest -q`
- 覆盖：
  - 环境观测形状与类型：`tests/test_env_gym.py`；
  - PER 基本行为：`tests/test_replay_buffer.py`；
  - 新近性偏置偏好：`tests/test_recency_bias.py`。

容器
----
- 构建：`docker build -t mlsnake .`
- 运行：`docker run --rm -it mlsnake`

迁移摘要
--------
- 移除 Xuance；环境改为纯 Gymnasium `Env`。
- 以仓内 PER + Dueling Double DQN 替代外部代理/学习器。
- 增加 `logger.py`（TensorBoard）与新近性采样。
- `requirements.txt` 不再依赖 Xuance。

故障排除
--------
- 无 CUDA：自动回退 CPU；可在配置中显式设置 `device: cpu`。
- 服务器无图形：保持 `render: False`，通过 TensorBoard/PNG 观察训练。
- 未安装 TensorBoard：日志器自动降级为 NoOp；安装 `pip install tensorboard` 启用。
