"""
训练状态管理器 - 封装训练状态的保存和恢复逻辑

该模块提供了专门的训练状态管理类，用于：
- 封装训练状态信息的存储和读取
- 提供统一的保存和加载接口
- 管理训练进度和统计信息
"""

import json
import os
from typing import Dict, Optional, Any
from datetime import datetime


class TrainingStateManager:
    """
    训练状态管理器

    负责管理训练过程中的状态信息，包括：
    - 最佳得分记录
    - 训练进度
    - 其他需要持久化的状态信息
    """

    def __init__(self, log_dir: str):
        """
        初始化训练状态管理器

        Args:
            log_dir: 日志目录路径
        """
        self.log_dir = log_dir
        self.stats_file = os.path.join(log_dir, 'training_stats.json')

        # 训练状态数据
        self.best_score: int = 0
        self.best_score_episode: int = -1
        self.last_episode: int = 0
        self.total_steps: int = 0
        self.saved_at: Optional[str] = None

        # 自动创建目录
        os.makedirs(log_dir, exist_ok=True)

    def update_best_score(self, score: int, episode: int) -> bool:
        """
        更新最佳得分记录

        Args:
            score: 新的得分
            episode: 达到该得分的episode编号

        Returns:
            bool: 是否打破了记录
        """
        if score > self.best_score:
            self.best_score = score
            self.best_score_episode = episode
            return True
        return False

    def update_progress(self, current_episode: int, total_steps: int):
        """
        更新训练进度

        Args:
            current_episode: 当前episode编号
            total_steps: 总步数
        """
        self.last_episode = current_episode
        self.total_steps = total_steps

    def get_state_dict(self) -> Dict[str, Any]:
        """
        获取当前状态的字典表示

        Returns:
            Dict[str, Any]: 状态字典
        """
        return {
            'best_score': self.best_score,
            'best_score_episode': self.best_score_episode,
            'last_episode': self.last_episode,
            'total_steps': self.total_steps,
            'saved_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

    def load_state_dict(self, state_dict: Dict[str, Any]):
        """
        从状态字典加载状态

        Args:
            state_dict: 状态字典
        """
        self.best_score = state_dict.get('best_score', 0)
        self.best_score_episode = state_dict.get('best_score_episode', -1)
        self.last_episode = state_dict.get('last_episode', 0)
        self.total_steps = state_dict.get('total_steps', 0)
        self.saved_at = state_dict.get('saved_at')

    def save(self) -> bool:
        """
        保存训练状态到文件

        Returns:
            bool: 保存是否成功
        """
        try:
            state_dict = self.get_state_dict()
            with open(self.stats_file, 'w', encoding='utf-8') as f:
                json.dump(state_dict, f, indent=2, ensure_ascii=False)
            self.saved_at = state_dict['saved_at']
            return True
        except Exception as e:
            print(f"⚠️ 警告: 保存训练状态失败: {e}")
            return False

    def load(self) -> bool:
        """
        从文件加载训练状态

        Returns:
            bool: 加载是否成功
        """
        if not os.path.exists(self.stats_file):
            return False

        try:
            with open(self.stats_file, 'r', encoding='utf-8') as f:
                state_dict = json.load(f)
            self.load_state_dict(state_dict)
            return True
        except Exception as e:
            print(f"⚠️ 警告: 加载训练状态失败: {e}")
            return False

    def exists(self) -> bool:
        """
        检查训练状态文件是否存在

        Returns:
            bool: 文件是否存在
        """
        return os.path.exists(self.stats_file)

    def reset(self):
        """
        重置训练状态
        """
        self.best_score = 0
        self.best_score_episode = -1
        self.last_episode = 0
        self.total_steps = 0
        self.saved_at = None

    def get_summary(self) -> Dict[str, Any]:
        """
        获取状态摘要信息

        Returns:
            Dict[str, Any]: 状态摘要
        """
        return {
            'best_score': self.best_score,
            'best_score_episode': self.best_score_episode,
            'last_episode': self.last_episode,
            'total_steps': self.total_steps,
            'saved_at': self.saved_at,
            'stats_file_exists': self.exists()
        }

    def __str__(self) -> str:
        """
        字符串表示

        Returns:
            str: 状态的字符串描述
        """
        return (f"TrainingState(best_score={self.best_score}, "
                f"episode={self.best_score_episode}, "
                f"last_episode={self.last_episode}, "
                f"total_steps={self.total_steps})")

    def __repr__(self) -> str:
        """
        详细字符串表示

        Returns:
            str: 详细的状态描述
        """
        return (f"TrainingStateManager(log_dir='{self.log_dir}', "
                f"best_score={self.best_score}, "
                f"best_score_episode={self.best_score_episode}, "
                f"last_episode={self.last_episode}, "
                f"total_steps={self.total_steps})")
