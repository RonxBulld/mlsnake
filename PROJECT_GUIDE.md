MLSnake 项目指南
================

简介
----
- 以 Gymnasium + 纯 PyTorch 实现的贪吃蛇强化学习项目。
- 特性：CHW uint8 观测、PER + Dueling Double DQN、软/硬目标网络、TensorBoard 日志、新近性加权采样、离线曲线。
- 目标：精简、可复现、易改造，不依赖外部 RL 框架。

目录结构
--------
- `mlsnake/core/`：纯游戏逻辑（Point、GameStateTuple、movement、step_result），无副作用。
- `mlsnake/env/`：Gymnasium 环境适配层；负责 reset/step、帧堆叠接入、奖励组合与渲染 mixin。
- `mlsnake/models/`：Dueling DQN / QR-DQN 网络主干。
- `mlsnake/replay/`：PER 与 SumTree 实现。
- `mlsnake/agents/`：算法内核；负责 act/learn/save，不再承载训练循环。
- `mlsnake/training/`：训练应用层；负责训练循环、进度汇报、observer 注入、模型保存。
- `mlsnake/evaluation/`：评估应用层；负责 checkpoint 加载、评估 loop 与统计。
- `mlsnake/analysis/`：训练结果分析与报告输出。
- `mlsnake/visualization/`：训练期 GIF 预览与终端 TUI。
- `mlsnake/cli/`：`train/eval/analyze` 命令入口。
- `configs/snake_env_default.yaml`：统一配置文件。
- `tests/`：Pytest 单元与集成测试，包含架构边界守卫。

架构
----
- 单仓模块化单体：保持最小、可复现、易改造的 baseline，不扩展为通用 RL 平台。
- 依赖方向：`core -> env -> models/replay/agents -> training/evaluation/analysis -> cli/visualization`。
- 关键边界：
  - `agents/` 不依赖 `training/` 或 `env/`
  - `env/` 不依赖 `config/` 行为函数
  - 训练副作用（曲线更新、可视化）由 `training` observer 负责，不放在 `env.step()` 里
  - 配置在入口边界校验，底层模块只消费已验证参数

快速上手
--------
1) 安装依赖：`pip install -r requirements.txt`
2) 开始训练：`python3 train_snake_dqn.py` 或 `python3 -m mlsnake train`
   - 模型：`models/snake_dqn/snake_dqn.pth`
   - 曲线：`food_curve.png`、`snake_rewards_final.png`
3) 打开 TensorBoard：`tensorboard --logdir logs/snake_dqn`

可选：通过环境变量或参数指定自定义配置文件路径（如你在本地复制并修改了配置）：

- 使用环境变量：`SNAKE_CONFIG=path/to/your_config.yaml python3 train_snake_dqn.py`
- 或者：`python3 train_snake_dqn.py path/to/your_config.yaml`

默认提供且建议使用的唯一配置为：`configs/snake_env_default.yaml`（根目录 `snake_env_config.yaml` 仅作回退）。

配置说明（`configs/snake_env_default.yaml`）
---------------------------------------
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
  - 校验：训练、评估、分析入口会自动调用 `mlsnake.config.validator.ensure_valid_config()`。
  - 类型化：入口加载后会得到 `mlsnake.config.SnakeConfig`；应用层优先使用 section 字段（如 `config.env`、`config.agent`），而 `env/` 保持对 `config` 包无直接依赖，改由 `SnakeEnvSettings` / `RewardSettings` 承接环境局部配置。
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
- 训练后分析：`python3 analyze_training_results.py logs/snake_dqn` 或 `python3 -m mlsnake analyze logs/snake_dqn`。
- 结构化评估摘要：`python3 -m mlsnake eval --config <cfg> --model <pth> --summary-json <path>.json`
  - 摘要包含 `foods/returns` 的 `p10`、`p25`、`bottom_decile_mean` 与 `reasons_ratio`
  - 评估支持 `--safe-greedy` 诊断模式，用于检测一步致死错误对左尾的影响
- 多实验对比：`python3 compare_tuning_runs.py <exp1_analysis_dir> <exp2_analysis_dir> -o <path>.md`
  - 对比报告优先满足稳定性门槛：`starvation_ratio <= 10%` 且 `eval_std_foods <= 4.50`
- 训练中自动更新曲线由 `training` observer 驱动，而不是 `env.step()` 内部直接写文件。

测试
----
- 运行：`pytest -q`
- 覆盖：
  - 环境观测形状与类型：`tests/env/test_env_gym.py`
  - PER 基本行为：`tests/replay/test_replay_buffer.py`
  - 新近性偏置偏好：`tests/integration/test_recency_bias.py`
  - 架构边界守卫：`tests/integration/test_architecture_boundaries.py`

容器
----
- 构建：`docker build -t mlsnake .`
- 运行：`docker run --rm -it mlsnake`

迁移摘要
--------
- 移除 Xuance；环境改为纯 Gymnasium `Env`。
- 以仓内 PER + Dueling Double DQN 替代外部代理/学习器。
- 增加 `logger.py`（TensorBoard）、新近性采样与架构边界测试。
- `requirements.txt` 不再依赖 Xuance。

故障排除
--------
- 无 CUDA：自动回退 CPU；可在配置中显式设置 `device: cpu`。
- 服务器无图形：保持 `render: False`，通过 TensorBoard/PNG 观察训练。
- 未安装 TensorBoard：日志器自动降级为 NoOp；安装 `pip install tensorboard` 启用。
