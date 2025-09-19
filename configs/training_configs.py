"""
训练配置文件

定义训练配置参数
"""

from typing import Dict, Any


# 训练配置
TRAINING_CONFIG = {
    # 环境设置
    'env': {
        'width': 20,
        'height': 20,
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
        'update_target_freq': 1000,
        'eval_freq': 100,
        'eval_episodes': 20,
    },

    # DQN参数（优化配置：Dueling + Double DQN）
    'dqn': {
        'memory_size': 100000,  # 更大的经验回放缓冲区
        'batch_size': 128,      # 优化批次大小
        'gamma': 0.99,
        'learning_rate': 5e-4,  # 优化学习率
        'epsilon_start': 1.0,
        'epsilon_end': 0.05,    # 优化最终探索率
        'epsilon_decay': 0.999, # 优化衰减率
        'target_update_freq': 500, # 更频繁更新目标网络
        'update_target_per_episode': True, # 每局更新目标网络
    },

    # 奖励函数
    'reward': {
        'type': 'simplified',
        'config': {},
    },

    # 状态预处理
    'preprocessor': {
        'type': 'simple',  # 简化的二维网格预处理器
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