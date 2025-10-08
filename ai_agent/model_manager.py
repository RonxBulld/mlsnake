"""
模型管理器 - 统一处理DQN模型的保存和加载

该模块提供了专门的模型管理类，用于：
- 标准化的checkpoint格式
- 模型的保存和加载
- 文件管理
- 最佳模型管理
"""

import torch
import os
import json
from typing import Optional, Dict, Any, List
from datetime import datetime


class ModelManager:
    """
    模型管理器

    负责DQN模型的保存、加载和管理，提供统一的接口。
    使用标准化的checkpoint格式，提高代码可维护性。
    """

    def __init__(self, log_dir: str, max_checkpoints: int = 5):
        """
        初始化模型管理器

        Args:
            log_dir: 日志目录
            max_checkpoints: 保留的最大checkpoint数量
        """
        self.log_dir = log_dir
        self.max_checkpoints = max_checkpoints

        # 创建目录
        self.ckpt_dir = os.path.join(log_dir, 'checkpoints')
        self.best_models_dir = os.path.join(log_dir, 'best_models')
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.best_models_dir, exist_ok=True)

        # 文件路径
        self.best_model_path = os.path.join(self.best_models_dir, 'best_model.pt')

    def save_checkpoint(self, agent, episode: int, score: float) -> bool:
        """
        保存训练检查点

        Args:
            agent: 要保存的agent
            episode: 当前episode编号
            score: 当前得分

        Returns:
            bool: 保存是否成功
        """
        try:
            # 生成文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"ckpt_ep{episode:06d}_{timestamp}.pt"
            filepath = os.path.join(self.ckpt_dir, filename)

            # 创建checkpoint数据
            checkpoint = self._create_checkpoint_data(agent, episode, score)

            # 保存到文件
            torch.save(checkpoint, filepath)
            print(f"💾 已保存检查点: {filename}")

            # 清理旧的checkpoint
            self._cleanup_old_checkpoints()

            return True

        except Exception as e:
            print(f"⚠️ 保存检查点失败: {e}")
            return False

    def save_best_model(self, agent, episode: int, score: int) -> bool:
        """
        保存最佳模型

        Args:
            agent: 要保存的agent
            episode: 达到最佳得分的episode
            score: 最佳得分

        Returns:
            bool: 保存是否成功
        """
        try:
            # 创建最佳模型checkpoint
            checkpoint = self._create_checkpoint_data(agent, episode, score)

            # 添加最佳模型标记
            checkpoint['is_best_model'] = True
            checkpoint['best_score'] = score
            checkpoint['best_episode'] = episode

            # 保存到文件
            torch.save(checkpoint, self.best_model_path)
            print(f"💾 已保存最佳模型: best_model.pt (分数: {score}, Episode: {episode})")

            return True

        except Exception as e:
            print(f"⚠️ 保存最佳模型失败: {e}")
            return False

    def load_checkpoint(self, agent, checkpoint_path: Optional[str] = None) -> bool:
        """
        加载checkpoint到agent

        Args:
            agent: 要加载到的agent
            checkpoint_path: checkpoint文件路径，如果为None则加载最佳模型

        Returns:
            bool: 加载是否成功
        """
        try:
            # 确定要加载的文件路径
            if checkpoint_path is None:
                checkpoint_path = self.best_model_path

            if not os.path.exists(checkpoint_path):
                print(f"⚠️ checkpoint文件不存在: {checkpoint_path}")
                return False

            # 加载checkpoint
            checkpoint = torch.load(checkpoint_path, map_location='cpu')

            # 恢复agent状态
            success = self._restore_agent_from_checkpoint(agent, checkpoint)
            if success:
                filename = os.path.basename(checkpoint_path)
                if checkpoint.get('is_best_model'):
                    score = checkpoint.get('best_score', 'unknown')
                    episode = checkpoint.get('best_episode', 'unknown')
                    print(f"✅ 已加载最佳模型: {filename} (分数: {score}, Episode: {episode})")
                else:
                    episode = checkpoint.get('episode', 'unknown')
                    score = checkpoint.get('score', 'unknown')
                    print(f"✅ 已加载检查点: {filename} (Episode: {episode}, 分数: {score})")

            return success

        except Exception as e:
            print(f"⚠️ 加载checkpoint失败: {e}")
            return False

    def get_latest_checkpoint_path(self) -> Optional[str]:
        """
        获取最新的checkpoint文件路径

        Returns:
            Optional[str]: 最新checkpoint的路径，如果不存在返回None
        """
        try:
            if not os.path.exists(self.ckpt_dir):
                return None

            # 获取所有checkpoint文件
            ckpt_files = [f for f in os.listdir(self.ckpt_dir) if f.endswith('.pt')]

            if not ckpt_files:
                return None

            # 按修改时间排序，获取最新的
            ckpt_files.sort(key=lambda x: os.path.getmtime(os.path.join(self.ckpt_dir, x)),
                          reverse=True)

            return os.path.join(self.ckpt_dir, ckpt_files[0])

        except Exception:
            return None

    def get_checkpoint_info(self) -> List[Dict[str, Any]]:
        """
        获取所有checkpoint的信息

        Returns:
            List[Dict[str, Any]]: checkpoint信息列表
        """
        try:
            if not os.path.exists(self.ckpt_dir):
                return []

            checkpoints = []
            for filename in os.listdir(self.ckpt_dir):
                if filename.endswith('.pt'):
                    filepath = os.path.join(self.ckpt_dir, filename)
                    try:
                        # 快速加载checkpoint元数据
                        checkpoint = torch.load(filepath, map_location='cpu')
                        info = {
                            'filename': filename,
                            'path': filepath,
                            'episode': checkpoint.get('episode', 0),
                            'score': checkpoint.get('score', 0),
                            'saved_at': checkpoint.get('timestamp'),
                            'size_mb': os.path.getsize(filepath) / (1024 * 1024)
                        }
                        checkpoints.append(info)
                    except Exception:
                        continue

            # 按episode排序
            checkpoints.sort(key=lambda x: x['episode'], reverse=True)
            return checkpoints

        except Exception:
            return []

    def has_best_model(self) -> bool:
        """
        检查是否存在最佳模型

        Returns:
            bool: 是否存在最佳模型
        """
        return os.path.exists(self.best_model_path)

    def _create_checkpoint_data(self, agent, episode: int, score: float) -> Dict[str, Any]:
        """
        创建checkpoint数据字典

        Args:
            agent: 要保存的agent
            episode: 当前episode
            score: 当前得分

        Returns:
            Dict[str, Any]: checkpoint数据
        """
        return {
            # 网络状态
            'policy_state_dict': agent.policy_net.state_dict(),
            'target_state_dict': agent.target_net.state_dict(),

            # 优化器状态
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'scheduler_state_dict': agent.scheduler.state_dict() if hasattr(agent, 'scheduler') and agent.scheduler else None,

            # 训练状态
            'steps': agent.steps,
            'episodes': agent.episodes,
            'epsilon': agent.epsilon,

            # 元数据
            'episode': episode,
            'score': score,
            'timestamp': datetime.now().isoformat(),

            # 配置信息（用于验证）
            'config': {
                'gamma': agent.gamma,
                'learning_rate': agent.learning_rate,
                'batch_size': agent.batch_size,
                'memory_size': len(agent.memory) if hasattr(agent, 'memory') else 0
            }
        }

    def _restore_agent_from_checkpoint(self, agent, checkpoint: Dict[str, Any]) -> bool:
        """
        从checkpoint恢复agent状态

        Args:
            agent: 要恢复的agent
            checkpoint: checkpoint数据

        Returns:
            bool: 恢复是否成功
        """
        try:
            # 恢复网络权重
            agent.policy_net.load_state_dict(checkpoint['policy_state_dict'])
            agent.target_net.load_state_dict(checkpoint['target_state_dict'])

            # 恢复优化器状态
            if 'optimizer_state_dict' in checkpoint:
                try:
                    agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except Exception as e:
                    print(f"⚠️ 优化器状态恢复失败，将使用默认状态: {e}")

            # 恢复scheduler状态
            if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
                if hasattr(agent, 'scheduler') and agent.scheduler:
                    try:
                        agent.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    except Exception as e:
                        print(f"⚠️ Scheduler状态恢复失败: {e}")

            # 恢复训练状态
            agent.steps = checkpoint.get('steps', 0)
            agent.episodes = checkpoint.get('episodes', 0)
            agent.epsilon = checkpoint.get('epsilon', agent.epsilon)

            return True

        except Exception as e:
            print(f"⚠️ 从checkpoint恢复agent失败: {e}")
            return False

    def _cleanup_old_checkpoints(self):
        """清理旧的checkpoint文件，保持最大数量限制"""
        try:
            if not os.path.exists(self.ckpt_dir):
                return

            # 获取所有checkpoint文件
            ckpt_files = [f for f in os.listdir(self.ckpt_dir) if f.endswith('.pt')]

            if len(ckpt_files) <= self.max_checkpoints:
                return

            # 按修改时间排序（最旧的在前）
            ckpt_files_with_time = []
            for filename in ckpt_files:
                filepath = os.path.join(self.ckpt_dir, filename)
                mtime = os.path.getmtime(filepath)
                ckpt_files_with_time.append((filename, mtime))

            ckpt_files_with_time.sort(key=lambda x: x[1])  # 按时间排序

            # 删除多余的文件
            files_to_delete = ckpt_files_with_time[:len(ckpt_files_with_time) - self.max_checkpoints]
            for filename, _ in files_to_delete:
                filepath = os.path.join(self.ckpt_dir, filename)
                try:
                    os.remove(filepath)
                    print(f"🗑️ 已删除旧检查点: {filename}")
                except Exception as e:
                    print(f"⚠️ 删除旧检查点失败 {filename}: {e}")

        except Exception as e:
            print(f"⚠️ 清理旧检查点时出错: {e}")
