import os
import sys
import ast
import random
from argparse import Namespace

import numpy as np
import torch

from xuancesnakeenv import XuanceSnakeEnv
from snake_agents import SnakePerDuelingDDQNAgent, SnakePerQRDQNAgent
from snake_visualizer import SnakeTrainingVisualizer, SnakeTUIViewer
from logger import build_logger


def _setup_chinese_font(plt):
    """配置 matplotlib 支持中文字体"""
    # 中文字体列表（按优先级排序，matplotlib 会自动选择第一个可用的）
    chinese_fonts = [
        'Noto Sans CJK SC',      # Noto Sans CJK 简体中文
        'WenQuanYi Micro Hei',    # 文泉驿微米黑
        'WenQuanYi Zen Hei',      # 文泉驿正黑
        'SimHei',                 # 黑体
        'Microsoft YaHei',        # 微软雅黑
        'DejaVu Sans',            # 后备字体
    ]
    
    # 设置字体列表，matplotlib 会自动选择第一个可用的字体
    plt.rcParams['font.sans-serif'] = chinese_fonts
    # 解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False
def _read_simple_yaml(path: str) -> dict:
    """Minimal YAML reader for the flat config we use.

    支持：key: value（字符串/数字/布尔）、key: [list]。
    忽略：注释与空行。若存在复杂 YAML 结构请改用 PyYAML。
    """
    data = {}
    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if ':' not in line:
                continue
            key, val = line.split(':', 1)
            key = key.strip()
            val = val.strip()
            if val.startswith('#') or val == '':
                # allow lines like: key: # comment
                continue
            # strip trailing comments
            if '#' in val:
                val = val.split('#', 1)[0].strip()
            # parse
            if val.startswith('[') and val.endswith(']'):
                try:
                    data[key] = ast.literal_eval(val)
                    continue
                except Exception:
                    pass
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                data[key] = val[1:-1]
                continue
            if val.lower() in ('true', 'false'):
                data[key] = val.lower() == 'true'
                continue
            try:
                if '.' in val:
                    data[key] = float(val)
                else:
                    data[key] = int(val)
                continue
            except Exception:
                data[key] = val
    return data


def _set_global_seeds(seed: int):
    try:
        s = int(seed)
    except Exception:
        s = 1
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def train():
    # 读取配置（无需 Xuance）
    # 允许通过环境变量或命令行参数覆盖配置路径
    cfg_path = os.environ.get("SNAKE_CONFIG", "snake_env_config.yaml")
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        cfg_path = sys.argv[1]
    cfg_dict = _read_simple_yaml(cfg_path)
    configs = Namespace(**cfg_dict)

    # 仅支持离线保存图像：固定使用 Agg 后端，避免任何 GUI 依赖
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    _setup_chinese_font(plt)

    # 设置自动绘制配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, "food_curve.png")
    configs.auto_plot_food_curve = True
    configs.food_curve_path = plot_path

    # 设置种子
    _set_global_seeds(int(getattr(configs, 'seed', 1)))
    # 可选：限制/放大 PyTorch CPU 线程数（仅当配置提供时）
    try:
        import torch as _torch
        tnt = getattr(configs, 'torch_num_threads', None)
        if tnt is not None:
            _torch.set_num_threads(int(tnt))
            print(f"已设置 PyTorch CPU 线程数: {int(tnt)}")
    except Exception:
        pass

    # 创建设备友好的 Gym 环境（单环境实例，用于空间/可视化；
    # 多环境并行时，真正的采样在智能体内部创建的 VectorEnv 中进行）
    env = XuanceSnakeEnv(configs)
    print("环境创建成功！")
    print(f"已启用自动绘制食物曲线，曲线图将保存至: {plot_path}")

    # Logger（默认启用 TensorBoard；若未安装则降级为 NoOp）
    logger = build_logger(configs)
    if getattr(logger, 'log_dir', None):
        print(f"TensorBoard 日志目录: {logger.log_dir}")

    algo = str(getattr(configs, "algo", cfg_dict.get("algo", "dqn"))).lower()
    if algo == "qrdqn":
        agent = SnakePerQRDQNAgent(config=cfg_dict, env=env, logger=logger)
        print("SnakePerQRDQN (QR-DQN+CVaR) 智能体创建成功！")
    else:
        agent = SnakePerDuelingDDQNAgent(config=cfg_dict, env=env, logger=logger)
        print("SnakePerDuelingDDQN 智能体创建成功！")
    try:
        num_envs = int(getattr(configs, 'num_envs', 1))
    except Exception:
        num_envs = 1
    print(f"计算设备: {str(agent.device)} | AMP: {bool(getattr(agent,'use_amp', False))} | 并行环境数: {num_envs}")

    visualizer = SnakeTrainingVisualizer(configs, logger=logger)

    # Terminal UI viewer（仅在单环境训练时启用）
    tui_viewer: SnakeTUIViewer | None
    if num_envs <= 1:
        tui_viewer = SnakeTUIViewer(configs)
        if tui_viewer.enabled:
            print("已启用终端 TUI 观测器：训练过程中将在终端绘制棋盘 + 多通道张量。")
    else:
        tui_viewer = None

    print("开始训练...")
    if cfg_path != "snake_env_config.yaml":
        print(f"使用自定义配置文件: {cfg_path}")
    total_steps = int(getattr(configs, 'running_steps', 200000))

    # Console progress settings (no extra deps)
    use_console_progress = bool(getattr(configs, 'console_progress', True))
    progress_interval = int(getattr(configs, 'progress_interval_steps', max(1000, total_steps // 100)))

    def _fmt_time(sec: float) -> str:
        sec = int(max(0, sec))
        m, s = divmod(sec, 60)
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    # ---- Episode window aggregation for console output ----
    # 每 100 局输出一次统计信息（可通过 configs.episode_log_interval 自定义），
    # 并附带已用时间 / 预计剩余时间，便于在长时间训练时评估进度。
    episode_log_interval = int(getattr(configs, 'episode_log_interval', 100))
    window_count = 0
    window_start_ep = 1
    window_end_ep = 0
    window_sum_foods = 0
    window_sum_steps = 0
    window_max_foods = 0
    window_max_steps = 0
    all_time_max_foods = 0  # 历史最高单局吃到食物数（从训练开始累计）
    # 新增：区间内停止原因计数
    window_reason_counts = {
        'hit_wall': 0,
        'hit_self': 0,
        'starvation': 0,
        'time_limit': 0,
        'unknown': 0,
    }

    def _print_window_summary(elapsed_sec: float | None = None, eta_sec: float | None = None):
        # 打印当前窗口统计并重置窗口（内部工具函数）
        nonlocal window_count, window_start_ep, window_end_ep
        nonlocal window_sum_foods, window_sum_steps, window_max_foods, window_max_steps
        if window_count == 0:
            return
        avg_foods = window_sum_foods / float(max(1, window_count))
        avg_steps = window_sum_steps / float(max(1, window_count))

        # 时间信息（如果回调中提供了 elapsed_sec / eta_sec，则一并展示）
        time_suffix = ""
        if elapsed_sec is not None or eta_sec is not None:
            elapsed_str = _fmt_time(elapsed_sec or 0.0)
            eta_str = _fmt_time(eta_sec or 0.0)
            time_suffix = f" | 已用时间: {elapsed_str} | 预计剩余: {eta_str}"
        # 停止原因中文标签映射
        reason_labels = {
            'hit_wall': '撞墙',
            'hit_self': '撞身体',
            'starvation': '长时间未进食',
            'time_limit': '时间上限',
            'unknown': '其他',
        }
        # 仅展示出现过的原因
        reason_parts = []
        for k, v in window_reason_counts.items():
            if v > 0:
                reason_parts.append(f"{reason_labels.get(k, k)} {v}")
        reasons_text = " | ".join(reason_parts) if reason_parts else "无"

        print(
            f"[第 {window_start_ep}~{window_end_ep} 局] "
            f"区间内平均每局吃到食物: {avg_foods:.2f} | "
            f"区间内单局最高吃到食物: {window_max_foods} | "
            f"区间内平均每局步数: {avg_steps:.2f} | "
            f"区间内单局最高步数: {window_max_steps} | "
            f"历史最高单局吃到食物: {all_time_max_foods} | "
            f"停止原因统计: {reasons_text}"
            f"{time_suffix}"
        )
        # 将区间停止原因计数写入 TensorBoard（x 轴使用区间结束的 episode 序号）
        try:
            logger.add_scalars(
                "window/end_reasons",
                {
                    'hit_wall': int(window_reason_counts.get('hit_wall', 0)),
                    'hit_self': int(window_reason_counts.get('hit_self', 0)),
                    'starvation': int(window_reason_counts.get('starvation', 0)),
                    'time_limit': int(window_reason_counts.get('time_limit', 0)),
                    'unknown': int(window_reason_counts.get('unknown', 0)),
                },
                window_end_ep,
            )
        except Exception:
            pass
        # 重置下一窗口
        window_count = 0
        window_start_ep = window_end_ep + 1
        window_sum_foods = 0
        window_sum_steps = 0
        window_max_foods = 0
        window_max_steps = 0
        for k in list(window_reason_counts.keys()):
            window_reason_counts[k] = 0

    def _on_progress(stats: dict):
        event = stats.get('event')

        # TUI 观测器（独立于 console_progress 开关）
        if tui_viewer is not None and getattr(tui_viewer, 'enabled', False):
            try:
                tui_viewer.maybe_render(env, stats)
            except Exception:
                pass

        if not use_console_progress:
            return
        step = stats.get('global_step', 0)
        tot = max(1, stats.get('total_steps', 1))
        pct = 100.0 * float(step) / float(tot)
        eps = stats.get('epsilon', float('nan'))
        sps = stats.get('sps', float('nan'))
        loss = stats.get('last_td_loss', float('nan'))
        elapsed = _fmt_time(stats.get('elapsed_sec', 0.0) or 0.0)
        eta = _fmt_time(stats.get('eta_sec', 0.0) or 0.0)
        if event == 'episode_end':
            # 聚合窗口统计，只在达到间隔时输出一次
            nonlocal window_count, window_start_ep, window_end_ep
            nonlocal window_sum_foods, window_sum_steps, window_max_foods, window_max_steps
            nonlocal all_time_max_foods
            ep = int(stats.get('episode', 0))
            foods = int(stats.get('foods_this_ep', 0))
            ep_len = int(stats.get('ep_len', 0))
            all_time = int(stats.get('max_foods_ever', foods))

            # 初始化窗口起点
            if window_count == 0:
                window_start_ep = max(1, ep)

            window_end_ep = ep
            window_count += 1
            window_sum_foods += foods
            window_sum_steps += ep_len
            if foods > window_max_foods:
                window_max_foods = foods
            if ep_len > window_max_steps:
                window_max_steps = ep_len
            if all_time > all_time_max_foods:
                all_time_max_foods = all_time

            # 统计本局停止原因
            end_reason = stats.get('end_reason', None)
            key = str(end_reason) if (end_reason is not None and str(end_reason) != '') else 'unknown'
            if key not in window_reason_counts:
                window_reason_counts[key] = 0
            window_reason_counts[key] += 1

            if window_count >= max(1, episode_log_interval):
                _print_window_summary(
                    elapsed_sec=stats.get('elapsed_sec', None),
                    eta_sec=stats.get('eta_sec', None),
                )

            visualizer.maybe_visualize(agent, stats)
        else:
            line = (
                f"{pct:6.2f}% | step {step}/{tot} | eps {eps:.3f} | "
                f"upd {stats.get('updates', 0)} | loss {loss:.4f} | "
                f"sps {sps:.0f} | elapsed {elapsed} | eta {eta}"
            )
            # 实时步进显示（单行回车覆盖）
            print(line, end="\r", flush=True)

    agent.train(total_steps, progress_callback=_on_progress, progress_interval=progress_interval)

    # 若训练在窗口未满时结束，输出最后一段区间统计
    try:
        _print_window_summary()
    except Exception:
        pass

    # 保存模型至配置的 model_dir 目录（统一基于本脚本所在路径解析，避免 CWD 变化影响）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    raw_model_dir = getattr(configs, "model_dir", "./models/snake_dqn/")
    if os.path.isabs(raw_model_dir):
        model_dir = raw_model_dir
    else:
        model_dir = os.path.abspath(os.path.join(script_dir, raw_model_dir))
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "snake_dqn.pth")
    agent.save_model(model_path)
    
    # 训练结束后绘制最终图表（仅单环境模式；多环境模式下避免多进程并行写入冲突）
    try:
        num_envs = int(getattr(configs, 'num_envs', 1))
    except Exception:
        num_envs = 1
    if num_envs <= 1:
        env = env
        if hasattr(env, 'plot_food_curve'):
            if env.plot_food_curve(plot_path):
                print(f"最终食物曲线图已保存至: {plot_path}")
        if hasattr(env, 'plot_rewards_curve'):
            final_plot_path = os.path.join(script_dir, "snake_rewards_final.png")
            env.plot_rewards_curve(final_plot_path)
            print(f"最终食物/奖励(foods per episode)曲线图已保存至: {final_plot_path}")
    else:
        print("并行环境训练完成：为避免竞争写入，已跳过自动曲线绘制。可运行 'python analyze_training_results.py logs/snake_dqn' 生成汇总图表。")
    
    visualizer.close()

    print("训练完成！")
    try:
        logger.flush(); logger.close()
    except Exception:
        pass
if __name__ == "__main__":
    train()
