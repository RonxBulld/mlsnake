import os
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，确保在服务器环境中也能正确保存图片
import matplotlib.pyplot as plt
import numpy as np

from xuance.environment import REGISTRY_ENV, make_envs
from xuance.common import get_configs
from xuancesnakeenv import XuanceSnakeEnv
from snake_agents import SnakePerDuelingDDQNAgent
from argparse import Namespace


def _setup_chinese_font():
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


# 初始化中文字体配置
_setup_chinese_font()


def _get_env_from_envs(envs):
    """从环境对象中提取实际的环境实例"""
    if hasattr(envs, 'envs') and len(envs.envs) > 0:
        # 如果是向量化环境，取第一个环境
        return envs.envs[0] if hasattr(envs.envs[0], 'episode_scores_history') else None
    elif hasattr(envs, 'episode_scores_history'):
        return envs
    return None


def train():
    # 现在配置文件与脚本同目录
    configs = get_configs("snake_env_config.yaml")
    configs = Namespace(**configs)

    # 设置自动绘制配置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, "food_curve.png")
    configs.auto_plot_food_curve = True
    configs.food_curve_path = plot_path

    envs = make_envs(configs)
    print("环境创建成功！")
    print(f"已启用自动绘制食物曲线，曲线图将保存至: {plot_path}")

    agent = SnakePerDuelingDDQNAgent(config=configs, envs=envs)
    print("SnakePerDuelingDDQN 智能体创建成功！")

    print("开始训练...")
    agent.train(configs.running_steps // configs.parallels)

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
    
    # 训练结束后绘制最终图表
    env = _get_env_from_envs(envs)
    
    # 确保最终的食物曲线图被保存（如果回调没有执行或失败）
    if env and hasattr(env, 'plot_food_curve'):
        if env.plot_food_curve(plot_path):
            print(f"最终食物曲线图已保存至: {plot_path}")
    
    if env and hasattr(env, 'plot_rewards_curve'):
        final_plot_path = os.path.join(script_dir, "snake_rewards_final.png")
        env.plot_rewards_curve(final_plot_path)
        print(f"最终食物/奖励(foods per episode)曲线图已保存至: {final_plot_path}")
    
    print("训练完成！")


if __name__ == "__main__":
    REGISTRY_ENV["SnakeEnv"] = XuanceSnakeEnv
    train()
