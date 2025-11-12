"""
多通道图像帧堆叠工具模块
提供多种帧堆叠策略，适用于强化学习中的时序信息处理
"""

import numpy as np
from collections import deque
from typing import Optional, Union, List, Tuple


class FrameStacker:
    """
    基础帧堆叠器（单通道→多通道）
    适用于灰度图像帧堆叠
    """
    
    def __init__(self, stack_size: int = 4):
        """
        初始化帧堆叠器
        
        Args:
            stack_size: 堆叠的帧数量
        """
        self.stack_size = stack_size
        self.frames = deque(maxlen=stack_size)
    
    def reset(self, frame: np.ndarray) -> np.ndarray:
        """
        用第一帧初始化所有堆叠帧
        
        Args:
            frame: 初始帧，形状为 (H, W) 的灰度图
            
        Returns:
            堆叠后的帧，形状为 (stack_size, H, W)
        """
        self.frames.clear()
        for _ in range(self.stack_size):
            self.frames.append(frame.copy())
        return self.get_stacked_frames()
    
    def append(self, frame: np.ndarray) -> np.ndarray:
        """
        添加新帧，返回堆叠结果
        
        Args:
            frame: 新帧，形状为 (H, W) 的灰度图
            
        Returns:
            堆叠后的帧，形状为 (stack_size, H, W)
        """
        self.frames.append(frame.copy())
        return self.get_stacked_frames()
    
    def get_stacked_frames(self) -> np.ndarray:
        """
        沿通道维度堆叠
        
        Returns:
            堆叠后的帧，形状为 (stack_size, H, W)
        """
        if len(self.frames) == 0:
            raise ValueError("帧缓冲区为空")
        
        # 堆叠为 (stack_size, H, W) 格式
        return np.stack(self.frames, axis=0)


class RGBFrameStacker:
    """
    RGB图像帧堆叠器
    适用于多通道图像堆叠
    """
    
    def __init__(self, stack_size: int = 4):
        """
        初始化RGB帧堆叠器
        
        Args:
            stack_size: 堆叠的帧数量
        """
        self.stack_size = stack_size
        self.frames = deque(maxlen=stack_size)
    
    def append(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        添加RGB帧
        
        Args:
            rgb_frame: RGB帧，形状为 (3, H, W) 或 (H, W, 3)
            
        Returns:
            堆叠后的帧，形状为 (stack_size * 3, H, W)
        """
        # 确保为 (C, H, W) 格式
        if rgb_frame.shape[-1] == 3:  # 如果是 (H, W, 3)
            rgb_frame = np.transpose(rgb_frame, (2, 0, 1))
        
        self.frames.append(rgb_frame.copy())
        return self.get_stacked_frames()
    
    def reset(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        用第一帧初始化所有堆叠帧
        
        Args:
            rgb_frame: 初始RGB帧，形状为 (3, H, W) 或 (H, W, 3)
            
        Returns:
            堆叠后的帧，形状为 (stack_size * 3, H, W)
        """
        # 确保为 (C, H, W) 格式
        if rgb_frame.shape[-1] == 3:  # 如果是 (H, W, 3)
            rgb_frame = np.transpose(rgb_frame, (2, 0, 1))
        
        self.frames.clear()
        for _ in range(self.stack_size):
            self.frames.append(rgb_frame.copy())
        return self.get_stacked_frames()
    
    def get_stacked_frames(self) -> np.ndarray:
        """
        获取堆叠后的帧
        
        Returns:
            堆叠后的帧，形状为 (stack_size * 3, H, W)
        """
        if len(self.frames) < self.stack_size:
            # 如果帧数不足，用第一帧填充
            while len(self.frames) < self.stack_size:
                if len(self.frames) > 0:
                    self.frames.appendleft(self.frames[0].copy())
                else:
                    raise ValueError("帧缓冲区为空")
        
        # 堆叠后形状: (stack_size * 3, H, W)
        stacked = np.concatenate(self.frames, axis=0)
        return stacked


class MultiChannelFrameStacker:
    """
    通用多通道帧堆叠器
    适用于任意通道数的图像堆叠
    """
    
    def __init__(self, stack_size: int = 4, channels: int = 4):
        """
        初始化多通道帧堆叠器
        
        Args:
            stack_size: 堆叠的帧数量
            channels: 单帧的通道数
        """
        self.stack_size = stack_size
        self.channels = channels
        self.frames = deque(maxlen=stack_size)
    
    def reset(self, frame: np.ndarray) -> np.ndarray:
        """
        用第一帧初始化所有堆叠帧
        
        Args:
            frame: 初始帧，形状为 (channels, H, W) 的CHW格式
            
        Returns:
            堆叠后的帧，形状为 (stack_size * channels, H, W)
        """
        # 确保为 (C, H, W) 格式
        if frame.ndim == 3 and frame.shape[0] == self.channels:
            pass  # 已经是正确格式
        elif frame.ndim == 3 and frame.shape[-1] == self.channels:
            # 如果是 (H, W, C) 格式，转换为 (C, H, W)
            frame = np.transpose(frame, (2, 0, 1))
        else:
            raise ValueError(f"帧形状不正确: {frame.shape}, 期望通道数为 {self.channels}")
        
        self.frames.clear()
        for _ in range(self.stack_size):
            self.frames.append(frame.copy())
        return self.get_stacked_frames()
    
    def append(self, frame: np.ndarray) -> np.ndarray:
        """
        添加新帧，返回堆叠结果
        
        Args:
            frame: 新帧，形状为 (channels, H, W) 的CHW格式
            
        Returns:
            堆叠后的帧，形状为 (stack_size * channels, H, W)
        """
        # 确保为 (C, H, W) 格式
        if frame.ndim == 3 and frame.shape[0] == self.channels:
            pass  # 已经是正确格式
        elif frame.ndim == 3 and frame.shape[-1] == self.channels:
            # 如果是 (H, W, C) 格式，转换为 (C, H, W)
            frame = np.transpose(frame, (2, 0, 1))
        else:
            raise ValueError(f"帧形状不正确: {frame.shape}, 期望通道数为 {self.channels}")
        
        self.frames.append(frame.copy())
        return self.get_stacked_frames()
    
    def get_stacked_frames(self) -> np.ndarray:
        """
        获取堆叠后的帧
        
        Returns:
            堆叠后的帧，形状为 (stack_size * channels, H, W)
        """
        if len(self.frames) == 0:
            raise ValueError("帧缓冲区为空")
        
        if len(self.frames) < self.stack_size:
            # 如果帧数不足，用第一帧填充
            while len(self.frames) < self.stack_size:
                if len(self.frames) > 0:
                    self.frames.appendleft(self.frames[0].copy())
                else:
                    raise ValueError("帧缓冲区为空")
        
        # 在通道维拼接帧（CHW）
        stacked_frames = np.concatenate(list(self.frames), axis=0)
        return stacked_frames


class MultiModalStacker:
    """
    混合模态堆叠器
    同时堆叠多种模态的数据（如RGB和深度信息）
    """
    
    def __init__(self, stack_size: int = 4):
        """
        初始化多模态堆叠器
        
        Args:
            stack_size: 堆叠的帧数量
        """
        self.stack_size = stack_size
        self.rgb_frames = deque(maxlen=stack_size)
        self.depth_frames = deque(maxlen=stack_size)
    
    def append(self, rgb_frame: np.ndarray, depth_frame: np.ndarray) -> np.ndarray:
        """
        同时处理RGB和深度帧
        
        Args:
            rgb_frame: RGB帧，形状为 (3, H, W) 或 (H, W, 3)
            depth_frame: 深度帧，形状为 (H, W) 或 (1, H, W)
            
        Returns:
            堆叠后的多模态帧
        """
        # 预处理RGB帧
        if rgb_frame.shape[-1] == 3:
            rgb_frame = np.transpose(rgb_frame, (2, 0, 1))  # (3, H, W)
        
        # 预处理深度帧，添加通道维度
        if len(depth_frame.shape) == 2:
            depth_frame = np.expand_dims(depth_frame, axis=0)  # (1, H, W)
        
        self.rgb_frames.append(rgb_frame.copy())
        self.depth_frames.append(depth_frame.copy())
        
        return self.get_stacked_frames()
    
    def reset(self, rgb_frame: np.ndarray, depth_frame: np.ndarray) -> np.ndarray:
        """
        用第一帧初始化所有堆叠帧
        
        Args:
            rgb_frame: 初始RGB帧
            depth_frame: 初始深度帧
            
        Returns:
            堆叠后的多模态帧
        """
        # 预处理RGB帧
        if rgb_frame.shape[-1] == 3:
            rgb_frame = np.transpose(rgb_frame, (2, 0, 1))  # (3, H, W)
        
        # 预处理深度帧，添加通道维度
        if len(depth_frame.shape) == 2:
            depth_frame = np.expand_dims(depth_frame, axis=0)  # (1, H, W)
        
        self.rgb_frames.clear()
        self.depth_frames.clear()
        
        for _ in range(self.stack_size):
            self.rgb_frames.append(rgb_frame.copy())
            self.depth_frames.append(depth_frame.copy())
        
        return self.get_stacked_frames()
    
    def get_stacked_frames(self) -> np.ndarray:
        """
        获取堆叠后的多模态帧
        
        Returns:
            堆叠后的帧，形状为 (stack_size * (3 + 1), H, W) = (stack_size * 4, H, W)
        """
        if len(self.rgb_frames) == 0 or len(self.depth_frames) == 0:
            raise ValueError("帧缓冲区为空")
        
        # 分别堆叠RGB和深度
        stacked_rgb = np.concatenate(list(self.rgb_frames), axis=0)  # (stack_size*3, H, W)
        stacked_depth = np.concatenate(list(self.depth_frames), axis=0)  # (stack_size*1, H, W)
        
        # 合并所有模态
        stacked_all = np.concatenate([stacked_rgb, stacked_depth], axis=0)
        return stacked_all


class SkipFrameStacker:
    """
    带跳跃的帧堆叠器
    通过跳过某些帧来减少相邻帧之间的相关性
    """
    
    def __init__(self, stack_size: int = 4, skip_frames: int = 4):
        """
        初始化跳跃帧堆叠器
        
        Args:
            stack_size: 堆叠的帧数量
            skip_frames: 每隔多少帧取一帧
        """
        self.stack_size = stack_size
        self.skip_frames = skip_frames
        self.frame_buffer = deque(maxlen=stack_size * skip_frames)
    
    def append(self, frame: np.ndarray) -> np.ndarray:
        """
        添加新帧，返回堆叠结果
        
        Args:
            frame: 新帧
            
        Returns:
            堆叠后的帧
        """
        self.frame_buffer.append(frame.copy())
        
        if len(self.frame_buffer) < self.stack_size * self.skip_frames:
            # 缓冲区不足，用最新帧填充
            return self._pad_stacked_frames()
        
        # 每隔skip_frames取一帧
        stacked_frames = []
        for i in range(self.stack_size):
            frame_idx = len(self.frame_buffer) - 1 - (self.stack_size - 1 - i) * self.skip_frames
            frame_idx = max(0, frame_idx)
            stacked_frames.append(self.frame_buffer[frame_idx])
        
        return np.stack(stacked_frames, axis=0)
    
    def reset(self, frame: np.ndarray) -> np.ndarray:
        """
        用第一帧初始化所有堆叠帧
        
        Args:
            frame: 初始帧
            
        Returns:
            堆叠后的帧
        """
        self.frame_buffer.clear()
        for _ in range(self.stack_size):
            self.frame_buffer.append(frame.copy())
        return self._pad_stacked_frames()
    
    def _pad_stacked_frames(self) -> np.ndarray:
        """
        用最新帧填充不足的部分
        
        Returns:
            堆叠后的帧
        """
        if not self.frame_buffer:
            raise ValueError("帧缓冲区为空")
        
        latest_frame = self.frame_buffer[-1]
        stacked_frames = [latest_frame.copy()] * self.stack_size
        return np.stack(stacked_frames, axis=0)
    
    def get_stacked_frames(self) -> np.ndarray:
        """
        获取当前堆叠后的帧
        
        Returns:
            堆叠后的帧
        """
        return self._pad_stacked_frames()


# 便捷函数：根据配置创建合适的堆叠器
def create_frame_stacker(stack_size: int = 4, 
                         channels: int = 1,
                         skip_frames: Optional[int] = None) -> Union[FrameStacker, MultiChannelFrameStacker, SkipFrameStacker]:
    """
    根据配置创建合适的帧堆叠器
    
    Args:
        stack_size: 堆叠的帧数量
        channels: 单帧的通道数
        skip_frames: 如果指定，创建带跳跃的堆叠器
        
    Returns:
        帧堆叠器实例
    """
    if skip_frames is not None:
        return SkipFrameStacker(stack_size=stack_size, skip_frames=skip_frames)
    elif channels == 1:
        return FrameStacker(stack_size=stack_size)
    else:
        return MultiChannelFrameStacker(stack_size=stack_size, channels=channels)


# 使用示例（在模块中提供文档说明）
if __name__ == "__main__":
    # 示例1: 灰度帧堆叠
    print("=== 示例1: 灰度帧堆叠 ===")
    stacker = FrameStacker(stack_size=4)
    for i in range(5):
        frame = np.random.randint(0, 255, (84, 84), dtype=np.uint8)
        stacked = stacker.append(frame)
        print(f"帧 {i}: 堆叠形状 = {stacked.shape}")
    
    # 示例2: RGB帧堆叠
    print("\n=== 示例2: RGB帧堆叠 ===")
    rgb_stacker = RGBFrameStacker(stack_size=4)
    for i in range(5):
        rgb_frame = np.random.randint(0, 255, (3, 84, 84), dtype=np.uint8)
        stacked = rgb_stacker.append(rgb_frame)
        print(f"帧 {i}: 堆叠形状 = {stacked.shape}")
    
    # 示例3: 多通道帧堆叠（4通道，类似贪吃蛇环境）
    print("\n=== 示例3: 多通道帧堆叠（4通道）===")
    multi_stacker = MultiChannelFrameStacker(stack_size=8, channels=4)
    initial_frame = np.random.randint(0, 255, (4, 10, 10), dtype=np.uint8)
    stacked = multi_stacker.reset(initial_frame)
    print(f"初始堆叠形状 = {stacked.shape}")
    
    for i in range(3):
        frame = np.random.randint(0, 255, (4, 10, 10), dtype=np.uint8)
        stacked = multi_stacker.append(frame)
        print(f"帧 {i}: 堆叠形状 = {stacked.shape}")
    
    # 示例4: 带跳跃的帧堆叠
    print("\n=== 示例4: 带跳跃的帧堆叠 ===")
    skip_stacker = SkipFrameStacker(stack_size=4, skip_frames=4)
    for i in range(20):
        frame = np.random.randint(0, 255, (84, 84), dtype=np.uint8)
        stacked = skip_stacker.append(frame)
        if i % 5 == 0:
            print(f"帧 {i}: 堆叠形状 = {stacked.shape}")
    
    print("\n所有示例运行完成！")

