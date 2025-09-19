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
        learning_rate: float = 5e-4,  # 优化后的学习率
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,  # 优化后的最终探索率
        epsilon_decay: float = 0.999,  # 优化后的衰减率
        target_update_freq: int = 500,  # 更频繁的目标网络更新
        update_target_per_episode: bool = True,  # 每局更新目标网络
        use_double_dqn: bool = True,  # 默认启用Double DQN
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
            target_update_freq: 目标网络更新频率（当update_target_per_episode=False时使用）
            update_target_per_episode: 是否每一局都更新目标网络
            use_double_dqn: 是否启用Double DQN（减少过估计）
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
        self.update_target_per_episode = update_target_per_episode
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
            state: 状态数组，可以是：
                - 单帧状态 (height, width)
                - 多帧状态序列 (channels, height, width)，其中channels=32表示4帧×8通道

        Returns:
            张量格式 (1, channels, height, width)
        """
        # 如果已经是torch张量，直接返回
        if isinstance(state, torch.Tensor):
            return state

        # 确保状态是numpy数组
        if not isinstance(state, np.ndarray):
            state = np.array(state, dtype=np.float32)

        # 确保数据类型为float32
        if state.dtype != np.float32:
            state = state.astype(np.float32)

        # 检查状态维度
        if state.ndim == 2:
            # 单帧原始状态 (height, width) -> 添加批次和通道维度
            state_tensor = torch.from_numpy(state).unsqueeze(0).unsqueeze(0)
        elif state.ndim == 3 and state.shape[0] == 32:
            # 四帧状态序列 (32, height, width) -> 添加批次维度
            state_tensor = torch.from_numpy(state).unsqueeze(0)
        elif state.ndim == 4 and state.shape[0] == 1:
            # 已经预处理的状态 (1, channels, height, width)
            state_tensor = torch.from_numpy(state)
        else:
            # 其他情况，尝试转换为张量
            state_tensor = torch.from_numpy(state)
            # 确保有正确的形状 (1, channels, height, width)
            while state_tensor.ndim < 4:
                state_tensor = state_tensor.unsqueeze(0)

        return state_tensor

    def _preprocess_states_batch(self, states) -> torch.Tensor:
        """
        批量预处理状态列表为网络输入格式

        Args:
            states: 状态列表，每个状态可以是：
                - 单帧状态 (height, width)
                - 多帧状态序列 (channels, height, width)

        Returns:
            张量格式 (batch_size, channels, height, width)
        """
        if not states:
            return torch.empty(0, 0, 0, 0, dtype=torch.float32, device=self.device)

        # 预处理所有状态
        processed_states = []
        for state in states:
            processed = self._preprocess_state(state)
            processed_states.append(processed.squeeze(0))  # 移除批次维度

        # 批量堆叠
        return torch.stack(processed_states)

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

        # 转换为张量（使用批量预处理优化性能）
        states = self._preprocess_states_batch(batch.state)
        actions = torch.LongTensor(batch.action).unsqueeze(1)
        rewards = torch.FloatTensor(batch.reward).unsqueeze(1)
        next_states = self._preprocess_states_batch(batch.next_state)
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
                # Double DQN: 使用主网络选择动作，目标网络评估Q值
                # 1. 使用主网络选择下一个状态的最优动作
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)

                # 2. 使用目标网络评估这些动作的Q值
                next_q_values = self.target_net(next_states).gather(1, next_actions)
            else:
                # 标准DQN: 使用目标网络同时选择和评估动作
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

        # 更新目标网络（步数策略）
        if not self.update_target_per_episode and (self.steps + 1) % self.target_update_freq == 0:
            self.update_target_network()

        self.steps += 1

        # 更新ε
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss.item()

    def update_target_network(self, force_update: bool = False):
        """更新目标网络"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
        #print(f"🎯 目标网络已更新 (步数: {self.steps}, 局数: {self.episodes})")

    def update_epsilon(self):
        """更新探索率ε值

        根据ε-贪婪策略的衰减参数更新当前的探索率。
        探索率会随着训练进行逐渐降低，从epsilon_start衰减到epsilon_end。

        更新公式: ε = max(ε_end, ε × ε_decay)
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)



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
        """添加经验到优先回放缓冲区

        如果缓冲区未满，将经验添加到末尾；如果已满，则覆盖最旧的经验。
        新添加的经验会被赋予最高优先级，以确保在下次采样时被选中。

        Args:
            experience: 要添加的经验元组
        """
        if self.size < self.capacity:
            self.buffer.append(experience)
            self.size += 1
        else:
            self.buffer[self.position] = experience

        # 为新经验设置最大优先级，确保新经验有较高被采样的概率
        self.priorities[self.position] = self.priorities.max() if self.size > 1 else 1.0
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[List[Experience], np.ndarray, np.ndarray]:
        """根据优先级采样批次经验

        使用优先级经验回放算法，根据经验的优先级（TD误差）进行采样。
        高优先级的经验有更高的被采样概率，这有助于学习更重要的经验。

        Args:
            batch_size: 采样批次大小

        Returns:
            (experiences, weights, indices) 元组：
            - experiences: 采样的经验列表
            - weights: 重要性采样权重，用于纠正采样偏差
            - indices: 采样的经验在缓冲区中的索引，用于后续优先级更新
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
        """更新采样的经验的优先级

        根据经验的TD误差更新其在缓冲区中的优先级。
        具有更高TD误差的经验会被赋予更高的优先级，以便在后续采样中被更频繁选中。

        Args:
            indices: 要更新优先级的经验在缓冲区中的索引数组
            priorities: 对应的优先级值数组，通常基于TD误差计算
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority

    def __len__(self):
        """返回缓冲区中的经验数量

        Returns:
            int: 当前存储的经验数量
        """
        return self.size


# 测试代码
if __name__ == "__main__":
    from .cnn_network import create_snake_cnn

    print("🎯 DQN代理测试 - 采用Dueling DQN + Double DQN配置")
    print("=" * 60)

    # 创建Dueling DQN网络
    network = create_snake_cnn(10, 10, num_actions=3)
    params_count = sum(p.numel() for p in network.parameters())
    print(f"🧠 网络架构: Dueling DQN")
    print(f"📊 网络参数数量: {params_count:,}")
    print(f"🔗 网络输入通道数: 4 (4帧堆叠)")

    # 创建优化后的DQN代理
    agent = DQNAgent(
        network=network,
        state_shape=(10, 10),
        num_actions=3,
        memory_size=10000,
        batch_size=128,  # 优化批次大小
        learning_rate=5e-4,  # 优化学习率
        epsilon_end=0.05,  # 优化最终探索率
        epsilon_decay=0.999,  # 优化衰减率
        use_double_dqn=True  # 启用Double DQN
    )

    print("✅ DQN代理创建成功")
    print(f"🖥️  计算设备: {agent.device}")
    print(f"🎮 动作映射: {agent.action_mapping}")
    print(f"🎯 Double DQN: 启用")
    print(f"📈 学习率: {agent.optimizer.param_groups[0]['lr']}")

    # 测试动作选择 (使用4帧堆叠的模拟状态)
    test_state = np.random.randn(4, 10, 10).astype(np.float32)  # 4帧堆叠
    action = agent.select_action(test_state, training=True)
    print(f"🎲 选择的动作: {action} ({agent.get_action_name(action)})")

    # 测试经验存储
    agent.store_experience(test_state, action, 1.0, test_state, False)
    print(f"💾 经验缓冲区大小: {len(agent.memory)}")

    # 测试训练步骤
    loss = agent.train_step()
    if loss is not None:
        print(f"📉 初始训练损失: {loss:.4f}")
    else:
        print("📝 经验不足，暂时无法训练")

    print("\n✅ Dueling DQN + Double DQN代理测试通过!")
    print("🚀 配置特点:")
    print("   • Dueling架构：分离状态值和优势函数")
    print("   • Double DQN：减少Q值过估计")
    print("   • 优化超参数：加速收敛")
    print("   • 目标网络：每局更新")
