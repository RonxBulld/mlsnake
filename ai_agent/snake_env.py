"""
贪吃蛇游戏环境 - Gymnasium兼容接口

该模块实现了符合Gymnasium标准的贪吃蛇游戏环境，
支持标准的强化学习训练流程。
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, Union
import cv2

from snake_core import (
    create_initial_state, snake_game_step, generate_random_food,
    GameState, GameStateTuple, state_to_grid, grid_to_state
)
from .reward_function import create_reward_function
from .state_preprocessing import create_preprocessor


def _has_gui_support() -> bool:
    """
    检测OpenCV是否支持GUI功能

    Returns:
        bool: 如果支持GUI功能返回True，否则返回False
    """
    try:
        # 尝试调用一个需要GUI支持的函数
        cv2.namedWindow('test', cv2.WINDOW_NORMAL)
        cv2.destroyWindow('test')
        return True
    except cv2.error:
        return False


class SnakeEnv(gym.Env):
    """
    贪吃蛇游戏环境

    符合Gymnasium标准的强化学习环境接口。
    """

    metadata = {
        'render_modes': ['human', 'rgb_array', 'ansi'],
        'render_fps': 10
    }

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        max_steps: int = 1000,
        reward_type: str = 'simplified',
        preprocessor_type: str = 'simple',
        render_mode: Optional[str] = None,
        **kwargs
    ):
        """
        初始化贪吃蛇环境

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
            max_steps: 每局最大步数
            reward_type: 奖励函数类型
            preprocessor_type: 状态预处理器类型
            render_mode: 渲染模式 ('human', 'rgb_array', 'ansi')
            **kwargs: 传递给奖励函数的额外参数
        """
        super(SnakeEnv, self).__init__()

        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.current_step = 0

        # 创建奖励函数和预处理器
        self.reward_function = create_reward_function(reward_type, kwargs)
        self.preprocessor = create_preprocessor(preprocessor_type, width, height)

        # 定义动作空间：3个离散动作
        # 0: 左转, 1: 右转, 2: 直行
        self.action_space = spaces.Discrete(3)

        # 定义观察空间：根据预处理器类型确定
        obs_shape = self.preprocessor.get_output_shape()
        self.observation_space = spaces.Box(
            low=0.0,
            high=3.0,  # GameState枚举值范围 [0, 3]
            shape=obs_shape,
            dtype=np.float32
        )

        # 渲染设置
        self.render_mode = render_mode
        self.screen = None

        # 检测OpenCV GUI支持
        self._gui_supported = _has_gui_support()

        # 游戏状态
        self.game_state = None  # GameStateTuple
        self.direction = 'right'
        self.score = 0
        self.last_food_steps = 0
        self.total_reward = 0.0

        # 状态历史缓冲区（用于多帧状态序列）
        self.state_history = []
        self.max_history_frames = 4  # 保持4帧历史状态

        # 颜色定义（用于渲染）
        self.colors = {
            GameState.EMPTY.value: (0, 0, 0),        # 黑色 - 空地
            GameState.SNAKE_BODY.value: (0, 255, 0),  # 绿色 - 蛇身
            GameState.SNAKE_HEAD.value: (0, 128, 0),  # 深绿 - 蛇头
            GameState.FOOD.value: (0, 0, 255)         # 红色 - 食物
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境到初始状态

        Args:
            seed: 随机种子
            options: 重置选项

        Returns:
            (observation, info)
        """
        super().reset(seed=seed)

        # 初始化游戏状态
        self.game_state = create_initial_state(self.width, self.height)
        self.direction = 'right'
        self.current_step = 0
        self.score = 0
        self.last_food_steps = 0
        self.total_reward = 0.0

        # 初始化状态历史（用初始状态填充4帧）
        initial_state_dict = self._get_current_state_dict()
        self.state_history = [initial_state_dict.copy() for _ in range(self.max_history_frames)]

        # 获取观察
        observation = self._get_observation()

        # 信息字典
        info = {
            'score': self.score,
            'step': self.current_step,
            'snake_length': len(self.game_state.snake_body) + 1  # 蛇头 + 蛇身
        }

        return observation, info

    def _get_current_state_dict(self) -> Dict[str, Any]:
        """
        获取当前游戏状态的字典表示

        Returns:
            包含游戏状态信息的字典
        """
        return {
            'snake_body': self.game_state.snake_body,
            'snake_head': self.game_state.snake_head,
            'food': self.game_state.food,
            'direction': self.direction,
            'width': self.width,
            'height': self.height
        }

    def step(self, action: Union[int, np.ndarray]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        执行一个动作

        Args:
            action: 动作索引 (0: 左转, 1: 右转, 2: 直行)

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        # 转换动作
        if isinstance(action, np.ndarray):
            action = int(action.item())

        action_names = ['left', 'right', 'straight']
        action_name = action_names[action]

        # 保存当前状态用于比较
        old_body_length = len(self.game_state.snake_body)

        # 执行游戏步骤
        new_state, game_over, reason = snake_game_step(
            state=self.game_state,
            width=self.width,
            height=self.height,
            direction=self.direction,
            action=action_name,
            steps=self.current_step,
            score=self.score,
            last_food_steps=self.last_food_steps,
            max_starvation_steps=200
        )

        # 更新方向
        from snake_core import get_new_direction
        self.direction = get_new_direction(self.direction, action_name)

        # 检查是否吃到食物
        ate_food = len(new_state.snake_body) > old_body_length
        if ate_food:
            self.score += 1
            self.last_food_steps = 0
            # 食物被吃掉，需要生成新的食物
            if new_state.food is None:
                new_food = generate_random_food(new_state, self.width, self.height)
                # 更新游戏状态中的食物位置
                new_state = GameStateTuple(snake_body=new_state.snake_body, food=new_food)
        else:
            self.last_food_steps += 1

        # 更新状态（在食物生成逻辑之后）
        self.game_state = new_state

        # 更新状态历史（在执行动作后）
        current_state_dict = self._get_current_state_dict()
        self.state_history.append(current_state_dict)
        # 保持历史缓冲区大小
        if len(self.state_history) > self.max_history_frames:
            self.state_history.pop(0)

        self.current_step += 1

        # 计算奖励
        reward_info = {
            'game_over': game_over,
            'reason': reason,
            'ate_food': ate_food,
            'snake_head': new_state.snake_head,
            'snake_body': new_state.snake_body,
            'food': new_state.food,
            'width': self.width,
            'height': self.height,
            'steps': self.current_step
        }
        reward = self.reward_function.calculate_reward(reward_info)
        # print(f"奖励: {reward}({self.total_reward}->{self.total_reward + reward})")
        self.total_reward += reward

        # 获取新观察
        observation = self._get_observation()

        # 判断终止条件
        terminated = game_over
        truncated = self.current_step >= self.max_steps

        # 信息字典
        info = {
            'score': self.score,
            'step': self.current_step,
            'snake_length': len(new_state.snake_body) + 1,
            'ate_food': ate_food,
            'game_over_reason': reason,
            'direction': self.direction,
            'total_reward': self.total_reward
        }

        return observation, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """
        获取当前观察（四帧状态序列）

        Returns:
            观察数组（四帧状态序列）
        """
        # 使用状态历史作为输入（最新的4帧状态）
        # 确保有足够的帧，如果不够则用当前状态填充
        if len(self.state_history) < self.max_history_frames:
            current_state = self._get_current_state_dict()
            while len(self.state_history) < self.max_history_frames:
                self.state_history.insert(0, current_state.copy())

        # 使用预处理器处理四帧状态序列
        observation = self.preprocessor.preprocess(self.state_history)

        return observation.numpy()

    def render(self) -> Optional[np.ndarray]:
        """
        渲染环境

        Returns:
            如果render_mode为'rgb_array'，返回RGB数组，否则None
        """
        if self.render_mode is None:
            return None

        # 将游戏状态转换为网格用于渲染
        grid = state_to_grid(self.width, self.height, self.game_state.snake_body,
                           self.game_state.snake_head, self.game_state.food)

        # 创建RGB图像
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # 填充颜色
        for y in range(self.height):
            for x in range(self.width):
                value = grid[y, x]
                color = self.colors.get(value, (255, 255, 255))  # 默认白色
                image[y, x] = color

        # 放大图像便于查看
        scale_factor = 20
        image = cv2.resize(image, (self.width * scale_factor, self.height * scale_factor),
                          interpolation=cv2.INTER_NEAREST)

        if self.render_mode == 'human':
            if not self._gui_supported:
                # 如果不支持GUI，自动切换到ansi模式
                print("警告: OpenCV不支持GUI功能，自动切换到文本渲染模式")
                self.render_mode = 'ansi'
            else:
                if self.screen is None:
                    cv2.namedWindow('Snake Game', cv2.WINDOW_NORMAL)
                    self.screen = True

                cv2.imshow('Snake Game', image)
                cv2.waitKey(100)  # 等待100ms

        elif self.render_mode == 'rgb_array':
            return image

        elif self.render_mode == 'ansi':
            # 文本渲染
            symbols = {
                GameState.EMPTY.value: ' ',
                GameState.SNAKE_BODY.value: '█',
                GameState.SNAKE_HEAD.value: '●',
                GameState.FOOD.value: '🍎'
            }

            print("\n" + "="*50)
            for y in range(self.height):
                row = ""
                for x in range(self.width):
                    value = grid[y, x]
                    row += symbols.get(value, '?')
                print(row)
            print(f"分数: {self.score} | 步数: {self.current_step}")

    def close(self):
        """关闭环境"""
        if self.screen is not None and self._gui_supported:
            cv2.destroyAllWindows()
            self.screen = None

    def get_state_info(self) -> Dict[str, Any]:
        """
        获取当前状态的详细信息

        Returns:
            状态信息字典
        """
        # 将当前游戏状态转换为网格表示
        grid = state_to_grid(self.width, self.height, self.game_state.snake_body,
                           self.game_state.snake_head, self.game_state.food)

        return {
            'grid': grid,
            'snake_head': self.game_state.snake_head,
            'snake_body': self.game_state.snake_body,
            'food': self.game_state.food,
            'direction': self.direction,
            'score': self.score,
            'step': self.current_step,
            'snake_length': len(self.game_state.snake_body),
            'last_food_steps': self.last_food_steps,
            'total_reward': self.total_reward
        }


class SnakeEnvPixel(gym.Env):
    """
    像素级贪吃蛇环境

    返回RGB像素图像作为观察，适合端到端视觉强化学习。
    """

    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        pixel_size: int = 10,
        max_steps: int = 1000,
        reward_type: str = 'simplified',
        render_mode: Optional[str] = None
    ):
        """
        初始化像素级贪吃蛇环境

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
            pixel_size: 每个格子的像素大小
            max_steps: 每局最大步数
            reward_type: 奖励函数类型
            render_mode: 渲染模式
        """
        super(SnakeEnvPixel, self).__init__()

        self.width = width
        self.height = height
        self.pixel_size = pixel_size
        self.max_steps = max_steps
        self.reward_type = reward_type
        self.render_mode = render_mode

        # 创建基础环境
        self.base_env = SnakeEnv(
            width=width,
            height=height,
            max_steps=max_steps,
            reward_type=reward_type,
            render_mode=render_mode
        )

        # 动作空间与基础环境相同
        self.action_space = self.base_env.action_space

        # 观察空间：RGB图像
        image_height = height * pixel_size
        image_width = width * pixel_size
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(image_height, image_width, 3),
            dtype=np.uint8
        )

        # 颜色定义（更鲜艳的颜色便于视觉识别）
        self.colors = {
            GameState.EMPTY.value: (0, 0, 0),        # 黑色 - 空地
            GameState.SNAKE_BODY.value: (0, 255, 0),  # 亮绿 - 蛇身
            GameState.SNAKE_HEAD.value: (0, 128, 0),  # 深绿 - 蛇头
            GameState.FOOD.value: (255, 0, 0)         # 亮红 - 食物
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境"""
        obs, info = self.base_env.reset(seed=seed, options=options)

        # 获取基础环境的网格状态
        grid = state_to_grid(self.width, self.height, self.base_env.game_state.snake_body,
                           self.base_env.game_state.snake_head, self.base_env.game_state.food)

        # 转换为像素图像
        pixel_obs = self._grid_to_pixels(grid)

        return pixel_obs, info

    def step(self, action: Union[int, np.ndarray]) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """执行动作"""
        obs, reward, terminated, truncated, info = self.base_env.step(action)

        # 获取基础环境的网格状态
        grid = state_to_grid(self.width, self.height, self.base_env.game_state.snake_body,
                           self.base_env.game_state.snake_head, self.base_env.game_state.food)

        # 转换为像素图像
        pixel_obs = self._grid_to_pixels(grid)

        return pixel_obs, reward, terminated, truncated, info

    def _grid_to_pixels(self, grid: np.ndarray) -> np.ndarray:
        """
        将网格转换为像素图像

        Args:
            grid: 游戏网格

        Returns:
            RGB像素图像
        """
        # 创建RGB图像
        image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # 填充颜色
        for y in range(self.height):
            for x in range(self.width):
                value = grid[y, x]
                color = self.colors.get(value, (255, 255, 255))  # 默认白色
                image[y, x] = color

        # 放大到像素尺寸
        image = cv2.resize(image, (self.width * self.pixel_size, self.height * self.pixel_size),
                          interpolation=cv2.INTER_NEAREST)

        return image

    def render(self) -> Optional[np.ndarray]:
        """渲染环境"""
        return self.base_env.render()

    def close(self):
        """关闭环境"""
        self.base_env.close()

    def get_state_info(self) -> Dict[str, Any]:
        """获取状态信息"""
        return self.base_env.get_state_info()


# 注册环境
gym.register(
    id='Snake-v0',
    entry_point='ai_agent.snake_env:SnakeEnv',
    kwargs={
        'width': 20,
        'height': 20,
        'max_steps': 1000,
        'reward_type': 'simplified',
        'preprocessor_type': 'basic'
    }
)

gym.register(
    id='Snake-Pixel-v0',
    entry_point='ai_agent.snake_env:SnakeEnvPixel',
    kwargs={
        'width': 20,
        'height': 20,
        'pixel_size': 10,
        'max_steps': 1000,
        'reward_type': 'advanced'
    }
)


# 测试代码
if __name__ == "__main__":
    # 测试基础环境
    print("=== 测试基础贪吃蛇环境 ===")
    env = SnakeEnv(width=10, height=10, render_mode='ansi')

    obs, info = env.reset()
    print(f"初始观察形状: {obs.shape}")
    print(f"初始信息: {info}")

    # 执行几个随机动作
    for i in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        print(f"步骤 {i+1}: 动作={action}, 奖励={reward:+.3f}, 结束={terminated}, 信息={info}")

        if terminated or truncated:
            break

    env.close()

    # 测试像素环境
    print("\n=== 测试像素级贪吃蛇环境 ===")
    pixel_env = SnakeEnvPixel(width=8, height=8, pixel_size=20)

    obs, info = pixel_env.reset()
    print(f"像素观察形状: {obs.shape}")

    action = 2  # 直行
    obs, reward, terminated, truncated, info = pixel_env.step(action)
    print(f"像素环境测试: 奖励={reward:+.3f}, 观察形状={obs.shape}")

    pixel_env.close()

    print("\n✅ 贪吃蛇环境测试通过!")
