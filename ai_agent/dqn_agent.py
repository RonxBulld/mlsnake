"""
DQN (Deep Q-Network) 代理实现

该模块实现了深度Q学习算法的核心组件：
- DQN代理类
- ε-greedy探索策略
- 目标网络和经验回放
- 训练逻辑
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque, namedtuple
from typing import Tuple, List, Optional, Dict, Any
import copy
import os


# 经验元组定义
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class DQNAgent:
    """
    DQN (Deep Q-Network) 代理

    支持的功能：
    - ε-greedy探索策略
    - 目标网络 (Target Network)
    - 经验回放 (Experience Replay)
    - 双重DQN (Double DQN)
    - 梯度裁剪
    - 学习率衰减
    """

    def __init__(
        self,
        network: nn.Module,
        state_shape: Tuple[int, int],
        num_actions: int = 3,
        memory_size: int = 10000,
        batch_size: int = 64,
        gamma: float = 0.99,
        learning_rate: float = 1e-4,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 1000,
        use_double_dqn: bool = True,
        device: str = 'auto'
    ):
        """
        初始化DQN代理

        Args:
            network: 神经网络模型
            state_shape: 状态形状 (height, width)
            num_actions: 动作数量
            memory_size: 经验回放缓冲区大小
            batch_size: 批次大小
            gamma: 折扣因子
            learning_rate: 学习率
            epsilon_start: 初始ε值
            epsilon_end: 最终ε值
            epsilon_decay: ε衰减率
            target_update_freq: 目标网络更新频率
            use_double_dqn: 是否使用双重DQN
            device: 计算设备 ('auto', 'cpu', 'cuda')
        """
        self.state_shape = state_shape
        self.num_actions = num_actions
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.use_double_dqn = use_double_dqn

        # 设备设置
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # 网络初始化
        self.policy_net = network.to(self.device)
        self.target_net = copy.deepcopy(network).to(self.device)
        self.target_net.eval()  # 目标网络不训练

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)

        # 学习率调度器
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=10000, gamma=0.9)

        # 经验回放缓冲区
        self.memory = deque(maxlen=memory_size)
        self.memory_size = memory_size

        # 训练统计
        self.steps = 0
        self.episodes = 0
        self.total_reward = 0

        # 动作映射
        self.action_mapping = {
            0: 'left',    # 左转
            1: 'right',   # 右转
            2: 'straight' # 直行
        }

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        根据当前状态选择动作

        Args:
            state: 当前状态 (height, width) numpy数组
            training: 是否为训练模式

        Returns:
            选择的动作索引 (0, 1, 2)
        """
        # ε-greedy策略
        if training and random.random() < self.epsilon:
            # 随机探索
            return random.randint(0, self.num_actions - 1)

        # 利用模式：选择Q值最大的动作
        with torch.no_grad():
            # 转换状态为张量
            state_tensor = self._preprocess_state(state).to(self.device)
            q_values = self.policy_net(state_tensor)

            # 选择最大Q值的动作
            action = q_values.argmax(dim=1).item()

        return action

    def _preprocess_state(self, state) -> torch.Tensor:
        """
        预处理状态为网络输入格式

        Args:
            state: 状态数组，可以是原始状态 (height, width) 或预处理状态 (1, 1, height, width)

        Returns:
            张量格式 (1, 1, height, width)
        """
        # 如果已经是torch张量，直接返回
        if isinstance(state, torch.Tensor):
            return state

        # 确保状态是numpy数组
        if not isinstance(state, np.ndarray):
            state = np.array(state)

        # 检查状态维度
        if state.ndim == 2:
            # 原始状态 (height, width) -> 添加批次和通道维度
            state_tensor = torch.FloatTensor(state).unsqueeze(0).unsqueeze(0)
        elif state.ndim == 4 and state.shape[0] == 1 and state.shape[1] == 1:
            # 已经预处理的状态 (1, 1, height, width)
            state_tensor = torch.FloatTensor(state)
        else:
            # 其他情况，尝试转换为张量
            state_tensor = torch.FloatTensor(state)
            # 确保有正确的形状
            while state_tensor.ndim < 4:
                state_tensor = state_tensor.unsqueeze(0)

        return state_tensor

    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """
        存储经验到回放缓冲区

        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
            done: 是否结束
        """
        experience = Experience(state, action, reward, next_state, done)
        self.memory.append(experience)

    def sample_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                   torch.Tensor, torch.Tensor]:
        """
        从经验回放缓冲区采样批次

        Returns:
            (states, actions, rewards, next_states, dones)
        """
        # 检查是否有足够的经验
        if len(self.memory) < self.batch_size:
            return None

        # 随机采样
        batch = random.sample(self.memory, self.batch_size)
        batch = Experience(*zip(*batch))

        # 转换为张量
        states = torch.stack([self._preprocess_state(s).squeeze(0) for s in batch.state])
        actions = torch.LongTensor(batch.action).unsqueeze(1)
        rewards = torch.FloatTensor(batch.reward).unsqueeze(1)
        next_states = torch.stack([self._preprocess_state(s).squeeze(0) for s in batch.next_state])
        dones = torch.FloatTensor(batch.done).unsqueeze(1)

        return states, actions, rewards, next_states, dones

    def train_step(self) -> Optional[float]:
        """
        执行一次训练步骤

        Returns:
            损失值，如果没有足够的经验则返回None
        """
        batch = self.sample_batch()
        if batch is None:
            return None

        states, actions, rewards, next_states, dones = batch
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # 计算当前Q值
        current_q_values = self.policy_net(states).gather(1, actions)

        # 计算目标Q值
        with torch.no_grad():
            if self.use_double_dqn:
                # 双重DQN：使用policy_net选择动作，target_net评估Q值
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
            else:
                # 标准DQN
                next_q_values = self.target_net(next_states).max(dim=1, keepdim=True)[0]

            # 计算目标Q值
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # 计算损失
        loss = F.mse_loss(current_q_values, target_q_values)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)

        self.optimizer.step()

        # 更新学习率
        self.scheduler.step()

        # 更新目标网络
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        # 更新ε
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()

    def update_epsilon(self):
        """手动更新ε值"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save_model(self, filepath: str):
        """
        保存模型

        Args:
            filepath: 保存路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
            'total_reward': self.total_reward,
            'config': {
                'state_shape': self.state_shape,
                'num_actions': self.num_actions,
                'batch_size': self.batch_size,
                'gamma': self.gamma,
                'epsilon_end': self.epsilon_end,
                'epsilon_decay': self.epsilon_decay,
                'target_update_freq': self.target_update_freq,
                'use_double_dqn': self.use_double_dqn,
            }
        }

        torch.save(checkpoint, filepath)
        print(f"模型已保存到: {filepath}")

    def load_model(self, filepath: str):
        """
        加载模型

        Args:
            filepath: 模型文件路径
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")

        checkpoint = torch.load(filepath, map_location=self.device)

        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epsilon = checkpoint.get('epsilon', self.epsilon)
        self.steps = checkpoint.get('steps', 0)
        self.episodes = checkpoint.get('episodes', 0)
        self.total_reward = checkpoint.get('total_reward', 0)

        print(f"模型已从 {filepath} 加载")

    def get_action_name(self, action_idx: int) -> str:
        """
        获取动作名称

        Args:
            action_idx: 动作索引

        Returns:
            动作名称
        """
        return self.action_mapping.get(action_idx, f"unknown_{action_idx}")

    def get_stats(self) -> Dict[str, Any]:
        """
        获取代理统计信息

        Returns:
            统计信息字典
        """
        return {
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon,
            'memory_size': len(self.memory),
            'total_reward': self.total_reward,
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'device': str(self.device)
        }


class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区 (Prioritized Experience Replay)

    为重要的经验分配更高的采样概率，提高学习效率
    """

    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 1e-6):
        """
        初始化优先经验回放缓冲区

        Args:
            capacity: 缓冲区容量
            alpha: 优先级权重
            beta: 重要性采样权重
            beta_increment: beta递增步长
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment

        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def push(self, experience: Experience):
        """添加经验"""
        if self.size < self.capacity:
            self.buffer.append(experience)
            self.size += 1
        else:
            self.buffer[self.position] = experience

        # 为新经验设置最大优先级
        self.priorities[self.position] = self.priorities.max() if self.size > 1 else 1.0
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[List[Experience], np.ndarray, np.ndarray]:
        """
        采样批次经验

        Returns:
            (experiences, weights, indices)
        """
        if self.size < batch_size:
            return [], np.array([]), np.array([])

        # 计算采样概率
        priorities = self.priorities[:self.size]
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()

        # 采样
        indices = np.random.choice(self.size, batch_size, p=probabilities)
        experiences = [self.buffer[idx] for idx in indices]

        # 计算重要性采样权重
        weights = (self.size * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # 归一化

        # 更新beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        return experiences, weights, indices

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        """更新优先级"""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority

    def __len__(self):
        return self.size


def load_agent_from_checkpoint(checkpoint_path: str, config: dict) -> DQNAgent:
    """
    从检查点文件加载DQN代理

    Args:
        checkpoint_path: 检查点文件路径
        config: 配置字典

    Returns:
        加载的DQN代理
    """
    import torch
    from .cnn_network import create_snake_cnn

    # 创建网络
    network = create_snake_cnn(
        input_height=config['env']['height'],
        input_width=config['env']['width'],
        num_actions=3,  # 3个动作：左转、右转、直行
        use_dueling=config['network'].get('use_dueling', False)
    )

    # 创建代理
    agent = DQNAgent(
        network=network,
        state_shape=(config['env']['height'], config['env']['width']),
        num_actions=3,
        memory_size=config['dqn']['memory_size'],
        batch_size=config['dqn']['batch_size'],
        gamma=config['dqn']['gamma'],
        learning_rate=config['dqn']['learning_rate'],
        epsilon_start=config['dqn']['epsilon_start'],
        epsilon_end=config['dqn']['epsilon_end'],
        epsilon_decay=config['dqn']['epsilon_decay'],
        use_double_dqn=config['dqn']['use_double_dqn'],
        device=config['device']
    )

    # 加载模型状态
    checkpoint = torch.load(checkpoint_path, map_location=config['device'])
    agent.policy_net.load_state_dict(checkpoint['model_state_dict'])
    agent.target_net.load_state_dict(checkpoint['model_state_dict'])

    # 设置为评估模式
    agent.policy_net.eval()
    agent.target_net.eval()

    print(f"✅ 已从 {checkpoint_path} 加载模型")
    return agent


# 测试代码
if __name__ == "__main__":
    from .cnn_network import create_snake_cnn

    # 创建网络
    network = create_snake_cnn(10, 10, num_actions=3)

    # 创建DQN代理
    agent = DQNAgent(
        network=network,
        state_shape=(10, 10),
        num_actions=3,
        memory_size=1000,
        batch_size=32
    )

    print("✅ DQN代理创建成功")
    print(f"设备: {agent.device}")
    print(f"动作映射: {agent.action_mapping}")

    # 测试动作选择
    test_state = np.random.randint(0, 4, (10, 10))  # 模拟游戏状态
    action = agent.select_action(test_state, training=True)
    print(f"选择的动作: {action} ({agent.get_action_name(action)})")

    # 测试经验存储
    agent.store_experience(test_state, action, 1.0, test_state, False)
    print(f"经验缓冲区大小: {len(agent.memory)}")

    print("✅ DQN代理基本功能测试通过!")
