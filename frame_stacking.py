"""Frame stacking utilities (focused).

仅保留训练主线所需的 `MultiChannelFrameStacker`，其他未使用的
堆叠器已移除以保持代码清洁。
"""

import numpy as np
from collections import deque


class MultiChannelFrameStacker:
    """通用多通道帧堆叠器（CHW），用于将最近 `stack_size` 帧在通道维拼接。

    - 输入/输出均为 CHW（或自动从 HWC 转 CHW）。
    - 输出形状: (stack_size * channels, H, W)，dtype 与输入一致。
    """

    def __init__(self, stack_size: int = 4, channels: int = 4):
        self.stack_size = int(stack_size)
        self.channels = int(channels)
        self.frames = deque(maxlen=self.stack_size)

    def reset(self, frame: np.ndarray) -> np.ndarray:
        self.frames.clear()
        self.append(frame)
        while len(self.frames) < self.stack_size:
            self.frames.append(self.frames[0].copy())
        return self.get_stacked_frames()

    def append(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3 and frame.shape[0] == self.channels:
            chw = frame
        elif frame.ndim == 3 and frame.shape[-1] == self.channels:
            chw = np.transpose(frame, (2, 0, 1))
        else:
            raise ValueError(f"帧形状不正确: {frame.shape}, 期望通道数为 {self.channels}")
        self.frames.append(chw.copy())
        return self.get_stacked_frames()

    def get_stacked_frames(self) -> np.ndarray:
        if len(self.frames) == 0:
            raise ValueError("帧缓冲区为空")
        if len(self.frames) < self.stack_size:
            while len(self.frames) < self.stack_size:
                self.frames.appendleft(self.frames[0].copy())
        return np.concatenate(list(self.frames), axis=0)

