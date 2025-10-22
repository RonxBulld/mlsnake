import os

from xuance.environment import REGISTRY_ENV, make_envs
from xuance.common import get_configs
from xuance.torch.agents import DQN_Agent
from xuancesnakeenv import XuanceSnakeEnv
from argparse import Namespace


def train():
    # 现在配置文件与脚本同目录
    configs = get_configs("snake_env_config.yaml")
    configs = Namespace(**configs)

    envs = make_envs(configs)
    print("环境创建成功！")

    agent = DQN_Agent(config=configs, envs=envs)
    print("智能体创建成功！")

    print("开始训练...")
    agent.train(configs.running_steps // configs.parallels)

    # 保存模型到配置的 model_dir/seed_时间戳 目录下
    agent.save_model("snake_dqn.pth")
    print("训练完成！")


if __name__ == "__main__":
    REGISTRY_ENV["SnakeEnv"] = XuanceSnakeEnv
    train()


