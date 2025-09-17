"""
训练配置文件

定义不同训练场景的配置参数
"""

from typing import Dict, Any


# 基础配置模板
BASE_CONFIG = {
    # 环境设置
    'env': {
        'width': 20,
        'height': 20,
        'max_steps': 1000,
    },

    # 网络架构
    'network': {
        'use_dueling': False,
    },

    # 训练参数
    'training': {
        'max_episodes': 10000,
        'max_steps_per_episode': 1000,
        'update_target_freq': 1000,
        'save_freq': 500,
        'eval_freq': 100,
        'eval_episodes': 20,
        'resume_from': None,
    },

    # DQN参数
    'dqn': {
        'memory_size': 50000,
        'batch_size': 64,
        'gamma': 0.99,
        'learning_rate': 1e-4,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'use_double_dqn': True,
    },

    # Rainbow DQN参数
    'rainbow_dqn': {
        'memory_size': 50000,
        'batch_size': 64,
        'gamma': 0.99,
        'learning_rate': 1e-4,
        'target_update_freq': 1000,
        'use_prioritized_er': True,
        'use_noisy_nets': True,
        'multi_step_n': 3,
        'per_alpha': 0.6,
        'per_beta': 0.4,
        'noisy_sigma_init': 0.5,
        'hidden_size': 256,
        'use_shared_extractor': True,
        'use_distance_channel': True,
        'use_danger_channel': True,
        'use_attraction_channel': True,
        'use_direction_channel': True,
        'use_history_channel': True,
        'history_length': 3,
    },

    # PPO参数
    'ppo': {
        'memory_size': 2048,  # PPO使用较小的buffer
        'batch_size': 64,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'value_loss_coef': 0.5,
        'entropy_coef': 0.01,
        'max_grad_norm': 0.5,
        'ppo_epochs': 4,
        'learning_rate': 3e-4,
        'hidden_size': 256,
        'use_shared_extractor': True,
        'use_distance_channel': True,
        'use_danger_channel': True,
        'use_attraction_channel': True,
        'use_direction_channel': True,
        'use_history_channel': True,
        'history_length': 3,
    },

    # 奖励函数
    'reward': {
        'type': 'advanced',
        'config': {},
    },

    # 状态预处理
    'preprocessor': {
        'type': 'basic',
    },

    # 目录设置
    'dirs': {
        'save_dir': './checkpoints',
        'log_dir': './logs',
        'eval_dir': './evaluation',
    },

    # 设备设置
    'device': 'auto',

    # 算法选择
    'algorithm': 'dqn',  # 'dqn', 'rainbow_dqn', 'ppo'
}


# 快速训练配置（用于测试）
QUICK_TRAIN_CONFIG = BASE_CONFIG.copy()
QUICK_TRAIN_CONFIG.update({
    'env': {
        'width': 10,
        'height': 10,
        'max_steps': 200,
    },
    'training': {
        'max_episodes': 500,
        'max_steps_per_episode': 200,
        'update_target_freq': 100,
        'save_freq': 100,
        'eval_freq': 50,
        'eval_episodes': 5,
        'resume_from': None,
    },
    'dqn': {
        'memory_size': 5000,
        'batch_size': 32,
        'learning_rate': 5e-4,
        'epsilon_decay': 0.99,
    },
    'rainbow_dqn': {
        'memory_size': 5000,
        'batch_size': 32,
        'learning_rate': 5e-4,
        'target_update_freq': 100,
        'use_prioritized_er': True,
        'use_noisy_nets': True,
        'multi_step_n': 3,
        'per_alpha': 0.6,
        'per_beta': 0.4,
        'noisy_sigma_init': 0.5,
        'hidden_size': 128,
        'use_distance_channel': False,
        'use_danger_channel': False,
        'use_attraction_channel': False,
        'use_direction_channel': False,
        'use_history_channel': False,
    },
    'ppo': {
        'memory_size': 1024,
        'batch_size': 32,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'value_loss_coef': 0.5,
        'entropy_coef': 0.01,
        'max_grad_norm': 0.5,
        'ppo_epochs': 4,
        'learning_rate': 5e-4,
        'hidden_size': 128,
        'use_distance_channel': False,
        'use_danger_channel': False,
        'use_attraction_channel': False,
        'use_direction_channel': False,
        'use_history_channel': False,
    },
})


# 高性能训练配置
HIGH_PERFORMANCE_CONFIG = BASE_CONFIG.copy()
HIGH_PERFORMANCE_CONFIG.update({
    'env': {
        'width': 20,
        'height': 20,
        'max_steps': 2000,
    },
    'network': {
        'use_dueling': True,
    },
    'training': {
        'max_episodes': 50000,
        'max_steps_per_episode': 2000,
        'update_target_freq': 2000,
        'save_freq': 1000,
        'eval_freq': 200,
        'eval_episodes': 50,
        'resume_from': None,
    },
    'dqn': {
        'memory_size': 100000,
        'batch_size': 128,
        'gamma': 0.995,
        'learning_rate': 5e-5,
        'epsilon_start': 1.0,
        'epsilon_end': 0.02,
        'epsilon_decay': 0.999,
        'use_double_dqn': True,
    },
    'rainbow_dqn': {
        'memory_size': 100000,
        'batch_size': 128,
        'gamma': 0.995,
        'learning_rate': 5e-5,
        'target_update_freq': 2000,
        'use_prioritized_er': True,
        'use_noisy_nets': True,
        'multi_step_n': 3,
        'per_alpha': 0.6,
        'per_beta': 0.4,
        'noisy_sigma_init': 0.5,
        'hidden_size': 512,
        'use_shared_extractor': True,
        'use_distance_channel': True,
        'use_danger_channel': True,
        'use_attraction_channel': True,
        'use_direction_channel': True,
        'use_history_channel': True,
        'history_length': 5,
    },
    'ppo': {
        'memory_size': 4096,
        'batch_size': 128,
        'gamma': 0.995,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'value_loss_coef': 0.5,
        'entropy_coef': 0.01,
        'max_grad_norm': 0.5,
        'ppo_epochs': 8,
        'learning_rate': 5e-5,
        'hidden_size': 512,
        'use_shared_extractor': True,
        'use_distance_channel': True,
        'use_danger_channel': True,
        'use_attraction_channel': True,
        'use_direction_channel': True,
        'use_history_channel': True,
        'history_length': 5,
    },
    'reward': {
        'type': 'advanced',
        'config': {
            'base_food_reward': 25.0,
            'length_bonus_scale': 3.0,
            'distance_reward_scale': 0.5,
            'death_penalty': -30.0,
        },
    },
})


# 实验配置集合
EXPERIMENT_CONFIGS = {
    'quick_train': QUICK_TRAIN_CONFIG,
    'high_performance': HIGH_PERFORMANCE_CONFIG,

    # 消融实验：不同奖励函数
    'reward_basic': BASE_CONFIG.copy() | {'reward': {'type': 'basic'}},
    'reward_distance': BASE_CONFIG.copy() | {'reward': {'type': 'distance'}},
    'reward_advanced': BASE_CONFIG.copy() | {'reward': {'type': 'advanced'}},

    # 消融实验：不同网络架构
    'network_basic': BASE_CONFIG.copy() | {'network': {'use_dueling': False}},
    'network_dueling': BASE_CONFIG.copy() | {'network': {'use_dueling': True}},

    # 消融实验：不同预处理器
    'preproc_basic': BASE_CONFIG.copy() | {'preprocessor': {'type': 'basic'}},
    'preproc_multi': BASE_CONFIG.copy() | {'preprocessor': {'type': 'multi_channel'}},
    'preproc_distance': BASE_CONFIG.copy() | {'preprocessor': {'type': 'distance'}},

    # 消融实验：不同游戏尺寸
    'size_small': BASE_CONFIG.copy() | {
        'env': {'width': 10, 'height': 10, 'max_steps': 500}
    },
    'size_medium': BASE_CONFIG.copy() | {
        'env': {'width': 15, 'height': 15, 'max_steps': 1000}
    },
    'size_large': BASE_CONFIG.copy() | {
        'env': {'width': 30, 'height': 30, 'max_steps': 3000}
    },

    # 算法对比实验
    'rainbow_quick': QUICK_TRAIN_CONFIG.copy() | {
        'algorithm': 'rainbow_dqn',
        'reward': {'type': 'game_theory', 'config': {}}
    },
    'ppo_quick': QUICK_TRAIN_CONFIG.copy() | {
        'algorithm': 'ppo',
        'reward': {'type': 'game_theory', 'config': {}}
    },
    'rainbow_full': HIGH_PERFORMANCE_CONFIG.copy() | {
        'algorithm': 'rainbow_dqn',
        'reward': {'type': 'game_theory', 'config': {}}
    },
    'ppo_full': HIGH_PERFORMANCE_CONFIG.copy() | {
        'algorithm': 'ppo',
        'reward': {'type': 'game_theory', 'config': {}}
    },

    # 消融实验：不同状态表示
    'rainbow_no_channels': QUICK_TRAIN_CONFIG.copy() | {
        'algorithm': 'rainbow_dqn',
        'rainbow_dqn': QUICK_TRAIN_CONFIG['rainbow_dqn'].copy() | {
            'use_distance_channel': False,
            'use_danger_channel': False,
            'use_attraction_channel': False,
            'use_direction_channel': False,
            'use_history_channel': False,
        }
    },
    'ppo_no_channels': QUICK_TRAIN_CONFIG.copy() | {
        'algorithm': 'ppo',
        'ppo': QUICK_TRAIN_CONFIG['ppo'].copy() | {
            'use_distance_channel': False,
            'use_danger_channel': False,
            'use_attraction_channel': False,
            'use_direction_channel': False,
            'use_history_channel': False,
        }
    },

    # 调试配置
    'debug': {
        'env': {'width': 8, 'height': 8, 'max_steps': 50},
        'training': {
            'max_episodes': 10,
            'max_steps_per_episode': 50,
            'save_freq': 5,
            'eval_freq': 5,
            'eval_episodes': 2,
            'resume_from': None,
        },
        'dqn': {
            'memory_size': 100,
            'batch_size': 8,
            'learning_rate': 1e-3,
            'epsilon_decay': 0.95,
        },
        'network': {'use_dueling': False},
        'reward': {'type': 'basic', 'config': {}},
        'preprocessor': {'type': 'basic'},
        'dirs': {'save_dir': './debug_checkpoints', 'log_dir': './debug_logs'},
        'device': 'cpu',
        'algorithm': 'dqn',
    }
}


def get_config(config_name: str = 'quick_train') -> Dict[str, Any]:
    """
    获取指定名称的配置

    Args:
        config_name: 配置名称

    Returns:
        配置字典

    Raises:
        ValueError: 如果配置名称不存在
    """
    if config_name not in EXPERIMENT_CONFIGS:
        available_configs = list(EXPERIMENT_CONFIGS.keys())
        raise ValueError(f"未知配置 '{config_name}'，可用配置: {available_configs}")

    return EXPERIMENT_CONFIGS[config_name].copy()


def create_custom_config(**kwargs) -> Dict[str, Any]:
    """
    创建自定义配置

    Args:
        **kwargs: 配置参数

    Returns:
        自定义配置字典
    """
    config = BASE_CONFIG.copy()

    # 递归更新配置
    def update_dict_recursive(base: Dict[str, Any], updates: Dict[str, Any]):
        for key, value in updates.items():
            if isinstance(value, dict) and key in base:
                update_dict_recursive(base[key], value)
            else:
                base[key] = value

    update_dict_recursive(config, kwargs)
    return config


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
    config = get_config('quick_train')
    print_config(config, "快速训练配置")

    print("\n" + "="*50)
    print("可用配置列表:")
    for name in EXPERIMENT_CONFIGS.keys():
        print(f"  - {name}")

    # 测试自定义配置
    custom_config = create_custom_config(
        env={'width': 12, 'height': 12},
        training={'max_episodes': 1000},
        reward={'type': 'basic'}
    )
    print_config(custom_config, "自定义配置")

    print("\n✅ 配置系统测试通过!")
