"""
训练配置文件

定义训练配置参数
"""

from typing import Dict, Any


# 训练配置
TRAINING_CONFIG = {
    # 环境设置
    'env': {
        'width': 10,   # 课程学习：先在10x10上学习
        'height': 10,
        'max_steps': 1000,
    },

    # 网络架构配置（已优化为Dueling DQN）
    'network': {
        'architecture': 'dueling',  # 采用Dueling DQN架构
    },

    # 训练参数
    'training': {
        'max_episodes': 10000,
        'max_steps_per_episode': 1000,
        'train_freq': 4,
        'update_target_freq': 1000,
        'eval_freq': 100,
        'eval_episodes': 20,
    },

    # DQN参数（优化配置：Dueling + Double DQN + 改进探索）
    'dqn': {
        'memory_size': 100000,  # 更大的经验回放缓冲区
        'batch_size': 4096,      # 降低批次大小，加快预热与更新
        'gamma': 0.99,
        'learning_rate': 2e-4,  # 降低学习率，稳定训练
        'epsilon_start': 1.0,
        'epsilon_end': 0.05,    # 更低的最终探索率
        'epsilon_decay': 0.9995, # 更慢的衰减
        'exploration_strategy': 'epsilon_greedy',  # 前期使用 ε-greedy
        'boltzmann_temperature': 0.6,  # 为后期切换预留
        'target_update_freq': 500,  # 更频繁的目标网络更新
        'update_target_per_episode': True,  # 初期每局更新更稳
        'use_double_dqn': True,
        'min_replay_size': 512,   # 降低预热门槛，尽快启动训练
        # 调试日志
        'debug': True,
        'debug_log_freq': 200,
        # PER（优先经验回放）参数
        'use_per': True,
        'per_alpha': 0.6,
        'per_beta': 0.4,
        'per_beta_increment': 1e-6,
    },

    # 奖励函数
    'reward': {
        'type': 'improved',  # 使用改进奖励函数
        'config': {
            'food_reward': 100.0,        # 吃食物奖励
            'death_penalty': -100.0,     # 死亡惩罚
            'closer_reward': 2.0,        # 靠近奖励
            'farther_penalty': -0.3,     # 降低远离惩罚
            'survival_reward': 0.1,      # 降低生存奖励
            'action_repeat_penalty': -0.3, # 减轻重复惩罚幅度
            'max_repeat_window': 5,      # 扩大重复检测窗口
            'max_starvation_steps': 250,  # 收紧饥饿步数，加速反馈
            # 奖励函数调试日志
            'debug': False,
        },
    },

    # 状态预处理
    'preprocessor': {
        'type': 'onehot_coord',  # 端到端：One-Hot + 坐标通道预处理器
    },

    # 目录设置
    'dirs': {
        'log_dir': './logs',
        'eval_dir': './evaluation',
    },

    # 设备设置
    'device': 'auto',

    # 算法选择
    'algorithm': 'dqn',  # 目前只支持DQN算法
}




def get_config() -> Dict[str, Any]:
    """
    获取训练配置

    Returns:
        配置字典
    """
    return TRAINING_CONFIG.copy()


def save_config(config: Dict[str, Any], filepath: str):
    """
    保存配置到文件

    Args:
        config: 配置字典
        filepath: 保存路径
    """
    import json
    import os

    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"配置已保存到: {filepath}")


def load_config(filepath: str) -> Dict[str, Any]:
    """
    从文件加载配置

    Args:
        filepath: 配置文件路径

    Returns:
        配置字典
    """
    import json

    with open(filepath, 'r', encoding='utf-8') as f:
        config = json.load(f)

    return config


def print_config(config: Dict[str, Any], title: str = "训练配置"):
    """
    打印配置信息

    Args:
        config: 配置字典
        title: 标题
    """
    print(f"\n{title}")
    print("=" * 50)

    def print_dict(d: Dict[str, Any], indent: int = 0):
        """递归打印字典内容

        以树状结构打印嵌套字典，便于查看配置信息。
        使用缩进表示嵌套层级。

        Args:
            d: 要打印的字典
            indent: 当前缩进级别
        """
        for key, value in d.items():
            prefix = "  " * indent
            if isinstance(value, dict):
                print(f"{prefix}{key}:")
                print_dict(value, indent + 1)
            else:
                print(f"{prefix}{key}: {value}")

    print_dict(config)


# 测试代码
if __name__ == "__main__":
    # 测试配置加载
    config = get_config()
    print_config(config, "训练配置")

    print("\n✅ 配置系统测试通过!")
