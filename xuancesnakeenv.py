import numpy as np
import random
import gymnasium as gym
from gymnasium.spaces import Box, Discrete

# 依赖贪吃蛇纯函数核心
# 注意：训练脚本会在导入本模块前追加 sys.path，确保可以找到 mlsnake
from snake_core import (
    GameStateTuple,
    create_initial_state,
    generate_random_food,
    state_to_grid,
    snake_game_step,
    get_new_direction,
)
from frame_stacking import MultiChannelFrameStacker
from schedules import Schedule, constant_schedule


class XuanceSnakeEnv(gym.Env):
    """Gymnasium-compatible Snake environment (no Xuance dependency).

    简介(中文)：纯 Gymnasium 环境实现，去除对 Xuance 的继承，
    保留原有 CHW 观测与渲染/统计接口，便于后续训练脚本直接对接。
    """

    ACTION_MAP = {0: "left", 1: "straight", 2: "right"}

    def __init__(self, env_config):
        super().__init__()

        # 基本配置
        self.width = int(getattr(env_config, "width", 10))
        self.height = int(getattr(env_config, "height", 10))
        self.max_episode_steps = int(getattr(env_config, "max_episode_steps", 500))
        raw_frame_stack = int(getattr(env_config, "frame_stack", 4))
        if raw_frame_stack < 1:
            raise ValueError(f"frame_stack 必须 >= 1，当前为 {raw_frame_stack}")
        self.frame_stack = raw_frame_stack

        # 空间定义：观测为CHW格式的帧堆叠，形状为(4*frame_stack, height, width)，像素0..255
        self.observation_space = Box(low=0, high=255,
                                   shape=(4 * self.frame_stack, self.height, self.width),
                                   dtype=np.uint8)
        self.action_space = Discrete(3)

        # 奖励与塑形参数（新方案）
        # 步进成本建议略大于0以抑制磨蹭，由配置传入
        self.step_penalty = float(getattr(env_config, "step_penalty", -0.003))
        # 吃食物奖励：基础值与随长度的次线性加成（sqrt）
        self.base_food_reward = float(getattr(env_config, "base_food_reward", 1.0))
        self.len_bonus_coef = float(getattr(env_config, "len_bonus_coef", 0.04))
        # 速度加成：越快吃到下一粒食物奖励越高
        self.speed_bonus_c = float(getattr(env_config, "food_speed_bonus_c", 0.5))
        self.speed_bonus_T = int(getattr(env_config, "food_speed_bonus_T", 50))
        # 潜在函数塑形：φ(s) = -dist(head, food)
        self.use_potential_shaping = bool(getattr(env_config, "use_potential_shaping", True))
        self.distance_coef = float(getattr(env_config, "distance_coef", 0.02))
        self.shape_gamma = float(getattr(env_config, "shape_gamma", 0.99))
        # 线性退火：让塑形与速度加成在训练后期淡出，避免长期主导
        self.shape_anneal_from = int(getattr(env_config, "shape_anneal_from_steps", 100_000))
        self.shape_anneal_duration = int(getattr(env_config, "shape_anneal_duration_steps", 400_000))
        self.speed_anneal_from = int(getattr(env_config, "speed_anneal_from_steps", 100_000))
        self.speed_anneal_duration = int(getattr(env_config, "speed_anneal_duration_steps", 400_000))

        # 饿死判定阈值（默认200步未吃到食物）
        self.max_starvation_steps = int(getattr(env_config, "max_starvation_steps", 200))

        # 运行时状态
        self._current_step = 0
        self.global_steps = 0  # 跨 episode 的总步数，用于退火曲线
        self.episode_count = 0
        self.episode_scores_history = []

        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0
        self.state: GameStateTuple = None  # type: ignore
        # 用于潜在函数塑形：上一步与当前食物的曼哈顿距离
        self._prev_distance = None

        # 帧堆叠器：使用 MultiChannelFrameStacker（4通道）
        self.frame_stacker = MultiChannelFrameStacker(
            stack_size=self.frame_stack,
            channels=4,
        )

        # 退火调度：为塑形与速度加成构造随 global_steps 变化的系数函数
        if self.shape_anneal_duration <= 0:
            self._shape_factor_schedule: Schedule = constant_schedule(1.0)
        else:
            def _shape_fn(t: int) -> float:
                t = int(t)
                if t <= self.shape_anneal_from:
                    return 1.0
                if t >= self.shape_anneal_from + self.shape_anneal_duration:
                    return 0.0
                return 1.0 - (t - self.shape_anneal_from) / float(self.shape_anneal_duration)

            self._shape_factor_schedule = Schedule(_shape_fn)

        if self.speed_anneal_duration <= 0:
            self._speed_factor_schedule: Schedule = constant_schedule(1.0)
        else:
            def _speed_fn(t: int) -> float:
                t = int(t)
                if t <= self.speed_anneal_from:
                    return 1.0
                if t >= self.speed_anneal_from + self.speed_anneal_duration:
                    return 0.0
                return 1.0 - (t - self.speed_anneal_from) / float(self.speed_anneal_duration)

            self._speed_factor_schedule = Schedule(_speed_fn)

        # 渲染配置：支持 'human'(pygame 窗口) 与 'rgb_array'(返回帧)
        self.render_enabled = bool(getattr(env_config, "render", False))
        self.render_mode = str(getattr(env_config, "render_mode", "human"))
        self.render_fps = int(getattr(env_config, "fps", 30))
        self._render_cell = int(getattr(env_config, "render_cell", 32))

        # 可选：在 human 渲染窗口右侧绘制多通道张量面板
        # - render_tensor_panel: 是否启用右侧 CHW 通道热力图
        # - render_tensor_show_values: 是否在每个格子叠加 0/1 数值文本
        self.render_tensor_panel = bool(getattr(env_config, "render_tensor_panel", False))
        self.render_tensor_show_values = bool(
            getattr(env_config, "render_tensor_show_values", True)
        )

        # pygame 句柄
        self._pg = None
        self._pg_screen = None
        self._pg_clock = None
        self._pg_inited = False
        self._pg_font = None
        # 最近一帧缓存
        self._last_rgb = None  # 缓存最后一帧RGB（用于rgb_array返回）

        # 自动绘制配置
        self.auto_plot_food_curve = getattr(env_config, "auto_plot_food_curve", False)
        self.food_curve_path = getattr(env_config, "food_curve_path", None)
        # 曲线更新频率（单位：episode），默认 100
        try:
            freq = int(getattr(env_config, "food_curve_update_every_episodes", 100))
        except Exception:
            freq = 100
        self.food_curve_update_every = max(1, int(freq))
        
        # 复现性：根据配置设定种子
        self.seed(int(getattr(env_config, "env_seed", 1)))

    # ---- 基础接口 ----
    def reset(self, **kwargs):
        self._current_step = 0
        self.episode_count += 1
        self.direction = "right"
        self.last_food_steps = 0
        self.score = 0

        # 创建初始游戏状态（含外圈墙，自动生成食物）
        self.state = create_initial_state(self.width, self.height)
        
        # 初始化距离：用于潜在函数塑形
        if self.state.food is not None:
            self._prev_distance = abs(self.state.head.x - self.state.food.x) + abs(self.state.head.y - self.state.food.y)

        # 初始化帧堆叠器：用初始帧填充frame_stack次
        initial_frame = self._get_single_frame()
        if initial_frame.shape != (4, self.height, self.width) or initial_frame.dtype != np.uint8:
            raise ValueError(
                f"初始帧形状/类型异常: got {initial_frame.shape}, {initial_frame.dtype}, expected {(4, self.height, self.width)}, uint8"
            )
        observation = self.frame_stacker.reset(initial_frame)
        info = {
            "episode_count": self.episode_count,
            "max_steps": self.max_episode_steps,
        }
        # 在 human 模式下立即渲染一次，避免首次看到纯黑窗口
        try:
            if getattr(self, 'render_enabled', False) and str(getattr(self, 'render_mode', 'human')) == 'human':
                self.render()
        except Exception:
            pass
        return observation, info

    def step(self, action):
        # 校验动作
        if isinstance(action, (np.ndarray, list)):
            action = int(np.asarray(action).item())
        else:
            action = int(action)
        assert self.action_space.contains(action), f"动作{action}超出范围{self.action_space}"

        self._current_step += 1

        action_str = self.ACTION_MAP[action]
        new_dir = get_new_direction(self.direction, action_str)

        # 执行一次纯函数步进
        new_state, game_over, reason = snake_game_step(
            state=self.state,
            width=self.width,
            height=self.height,
            direction=self.direction,
            action=action_str,
            steps=self._current_step,
            score=self.score,
            last_food_steps=self.last_food_steps,
            max_starvation_steps=self.max_starvation_steps,
        )

        # 是否吃到食物：从"有食物"变为"无食物"
        ate_food = (self.state.food is not None) and (new_state.food is None)
        # 保存吃到食物前的“上次进食步数”（用于速度加成）
        prev_last_food_steps = self.last_food_steps

        # 维护食物与计数
        if ate_food:
            # 生成新食物，避免重叠
            new_food = generate_random_food(new_state, self.width, self.height)
            new_state = GameStateTuple(snake_body=new_state.snake_body, food=new_food, walls=new_state.walls)
            self.last_food_steps = 0
            self.score += 1
        else:
            self.last_food_steps += 1

        # 终止与截断
        terminated = bool(game_over)
        truncated = bool(self._current_step >= self.max_episode_steps)
        # 若为时间上限导致的截断，则将原因标记为 time_limit（用于统计）
        if truncated and not terminated:
            reason = 'time_limit'

        # ========== 新的奖励函数（潜在函数塑形 + 速度加成） ==========
        reward = 0.0
        r_food = 0.0
        r_speed = 0.0
        r_shape = 0.0
        r_step = 0.0
        r_death = 0.0

        # 退火系数（统一由 schedule 给出，便于保持一致性与日志分析）
        shape_factor = float(self._shape_factor_schedule(self.global_steps))
        speed_factor = float(self._speed_factor_schedule(self.global_steps))

        # 1) 吃食物奖励：基础 + 次线性长度项 + 速度加成
        if ate_food:
            len_bonus = self.len_bonus_coef * float(np.sqrt(max(self.score, 1)))
            r_food = self.base_food_reward + len_bonus
            if self.speed_bonus_T > 0:
                speed_term = 1.0 - float(prev_last_food_steps) / float(self.speed_bonus_T)
                r_speed = (self.speed_bonus_c * speed_factor) * max(0.0, speed_term)
                reward += (r_food + r_speed)
            # 重置塑形距离：避免因生成新食物导致立即给予负向塑形
            if new_state.food is not None:
                self._prev_distance = abs(new_state.head.x - new_state.food.x) + abs(new_state.head.y - new_state.food.y)

        # 2) 潜在函数塑形（靠近食物获得奖励，远离受罚；策略等价）
        if self.use_potential_shaping and not ate_food and not terminated:
            if self.state.food is not None and new_state.food is not None:
                # φ(s) = -dist(head, food)
                curr_dist = abs(self.state.head.x - self.state.food.x) + abs(self.state.head.y - self.state.food.y)
                next_dist = abs(new_state.head.x - new_state.food.x) + abs(new_state.head.y - new_state.food.y)
                phi_s = -float(curr_dist)
                phi_sp = -float(next_dist)
                r_shape = (self.distance_coef * shape_factor) * (self.shape_gamma * phi_sp - phi_s)
                reward += r_shape
                self._prev_distance = next_dist
            elif new_state.food is not None:
                # 初始化距离
                self._prev_distance = abs(new_state.head.x - new_state.food.x) + abs(new_state.head.y - new_state.food.y)

        # 3) 死亡惩罚（区分不同死亡原因）
        if terminated:
            if reason == 'hit_self':
                r_death = -2.0
            elif reason == 'hit_wall':
                r_death = -1.5
            elif reason == 'starvation':
                r_death = -1.0
            else:
                r_death = -1.0
            reward += r_death

        # 4) 每步时间成本
        r_step = self.step_penalty
        reward += r_step
        # 不再裁剪reward，依赖系数确保数值范围可控

        # 更新内部状态
        self.state = new_state
        self.direction = new_dir

        # 更新帧堆叠器
        new_frame = self._get_single_frame()
        observation = self.frame_stacker.append(new_frame)

        # 统计结算
        if terminated or truncated:
            self.episode_scores_history.append(self.score)
            if len(self.episode_scores_history) % self.food_curve_update_every == 0:
                # 自动绘制食物曲线（如果启用）
                if self.auto_plot_food_curve and self.food_curve_path:
                    try:
                        self.plot_food_curve(self.food_curve_path)
                    except Exception:
                        # 静默失败，避免影响训练流程
                        pass
        
        # human 模式：按需自动渲染（便于观察）。
        try:
            if getattr(self, 'render_enabled', False) and str(getattr(self, 'render_mode', 'human')) == 'human':
                self.render()
        except Exception:
            pass


        info = {
            "current_step": self._current_step,
            "ate_food": ate_food,
            # reason 将在 episode 结束时为 'hit_self'/'hit_wall'/'starvation' 或 'time_limit'
            "reason": reason,
            "score": self.score,
            "is_success": False if (terminated or truncated) else True,
            # 奖励拆分便于分析
            "r_total": float(reward),
            "r_food": float(r_food),
            "r_speed": float(r_speed),
            "r_shape": float(r_shape),
            "r_step": float(r_step),
            "r_death": float(r_death),
            "shape_factor": float(shape_factor),
            "speed_factor": float(speed_factor),
        }

        # 全局步数推进
        self.global_steps += 1

        return observation, reward, terminated, truncated, info

    def close(self):
        """释放渲染资源；human 模式下关闭 pygame 窗口。"""
        try:
            if getattr(self, '_pg_inited', False) and getattr(self, '_pg', None) is not None:
                self._pg.quit()
        except Exception:
            pass
        finally:
            self._pg = None
            self._pg_screen = None
            self._pg_clock = None
            self._pg_inited = False
            self._last_rgb = None
        
    def render(self):
        """渲染当前画面。

        - 'human': 使用 pygame 窗口显示并返回 None。
        - 'rgb_array': 返回 numpy RGB 数组 (H, W, 3)。
        """
        if self.state is None:
            return None

        mode = str(getattr(self, 'render_mode', 'human'))
        if mode == 'human':
            return self._render_with_pygame()
        else:
            rgb = self._build_rgb_image(
                cell_size=max(8, int(self._render_cell)),
                draw_grid=True,
                draw_eyes=True,
            )
            self._last_rgb = rgb
            return rgb

    def get_single_frame(self):
        """获取单帧观测（C=4, H, W），uint8 0..255（CHW）。

        English: Return the latest 4-channel grid frame in CHW format.
        中文：返回当前状态对应的 4 通道 CHW 单帧观测（供可视化/TUI 使用）。
        """
        grid = state_to_grid(
            self.width,
            self.height,
            self.state.snake_body,
            self.state.head,
            self.state.food,
            self.state.walls,
        )
        # 防御性检查：state_to_grid 的输出应为 (4, H, W)
        if grid.shape != (4, self.height, self.width):
            raise ValueError(
                f"state_to_grid 输出形状异常: got {grid.shape}, expected {(4, self.height, self.width)}"
            )
        # 直接返回 CHW（4, H, W），并放大到 0..255
        frame_chw = (grid * 255).astype(np.uint8)
        return frame_chw

    # 为保持向后兼容保留旧名称；内部与 get_single_frame 等价。
    def _get_single_frame(self):
        return self.get_single_frame()

    # ---------- 渲染辅助 ----------
    def _build_title(self) -> str:
        """构造叠加标题文本（步数/得分/朝向）。"""
        dir_str = getattr(self, "direction", "right")
        return f"Episode {self.episode_count} | Step {self._current_step} | Score {self.score} | Dir {dir_str}"

    def _build_rgb_image(self, cell_size: int = 24, draw_grid: bool = True, draw_eyes: bool = True) -> np.ndarray:
        """将当前状态渲染为RGB图像（H*cell, W*cell, 3）。

        English: Build a visually pleasing RGB frame for the current state.
        中文：根据当前状态生成好看的RGB帧图像。
        """
        H, W = self.height, self.width
        cell = int(max(4, cell_size))

        # 颜色主题（BGR→RGB）
        color_bg = np.array([15, 15, 20], dtype=np.uint8)
        color_grid = np.array([35, 35, 40], dtype=np.uint8)
        color_wall = np.array([60, 60, 75], dtype=np.uint8)
        color_body = np.array([40, 170, 70], dtype=np.uint8)
        color_head = np.array([230, 230, 60], dtype=np.uint8)
        color_food = np.array([220, 70, 80], dtype=np.uint8)

        # 小图（网格级）
        img_small = np.tile(color_bg, (H, W, 1))

        # 绘制墙体
        if self.state.walls:
            for wp in self.state.walls:
                x, y = int(getattr(wp, 'x', wp[0])), int(getattr(wp, 'y', wp[1]))
                if 0 <= x < W and 0 <= y < H:
                    img_small[y, x] = color_wall

        # 绘制蛇身（从蛇尾到蛇头，蛇头最后覆盖）
        if self.state.snake_body:
            for bp in self.state.snake_body[1:]:  # 排除蛇头
                x, y = bp.x, bp.y
                if 0 <= x < W and 0 <= y < H:
                    img_small[y, x] = color_body

        # 食物
        if self.state.food is not None:
            fx, fy = self.state.food.x, self.state.food.y
            if 0 <= fx < W and 0 <= fy < H:
                img_small[fy, fx] = color_food

        # 蛇头（覆盖其所在格）
        hx, hy = self.state.head.x, self.state.head.y
        if 0 <= hx < W and 0 <= hy < H:
            img_small[hy, hx] = color_head

        # 放大到像素图
        img = np.repeat(np.repeat(img_small, cell, axis=0), cell, axis=1)

        # 网格线（轻微对比）
        if draw_grid:
            img[::cell, :, :] = color_grid
            img[:, ::cell, :] = color_grid
            # 外边框
            img[0, :, :] = color_grid
            img[-1, :, :] = color_grid
            img[:, 0, :] = color_grid
            img[:, -1, :] = color_grid

        # 画“眼睛”表示朝向
        if draw_eyes and (0 <= hx < W and 0 <= hy < H):
            self._draw_eyes(img, hx, hy, cell)

        return img

    def _draw_eyes(self, img: np.ndarray, hx: int, hy: int, cell: int):
        """在蛇头格子内绘制两个简洁的“眼睛”。"""
        eye_color = np.array([255, 255, 255], dtype=np.uint8)
        pupil_color = np.array([30, 30, 30], dtype=np.uint8)

        # 头部像素区域
        y0, y1 = hy * cell, (hy + 1) * cell
        x0, x1 = hx * cell, (hx + 1) * cell

        # 眼睛相对位置（按朝向调整）
        d = max(2, cell // 6)  # 眼睛大小
        off = max(2, cell // 5)
        cx_left, cy_left = x0 + off, y0 + off
        cx_right, cy_right = x1 - off, y0 + off

        dir_now = getattr(self, "direction", "right")
        if dir_now == "down":
            cy_left = y1 - off
            cy_right = y1 - off
        elif dir_now == "left":
            cx_left = x0 + off
            cy_left = y0 + off
            cx_right = x0 + off
            cy_right = y1 - off
        elif dir_now == "right":
            cx_left = x1 - off
            cy_left = y0 + off
            cx_right = x1 - off
            cy_right = y1 - off
        else:  # up 已在默认
            pass

        # 绘制方形“眼睛”与瞳孔
        self._fill_square(img, cy_left, cx_left, d, eye_color)
        self._fill_square(img, cy_right, cx_right, d, eye_color)
        self._fill_square(img, cy_left, cx_left, max(1, d // 2), pupil_color)
        self._fill_square(img, cy_right, cx_right, max(1, d // 2), pupil_color)

    @staticmethod
    def _fill_square(img: np.ndarray, cy: int, cx: int, half: int, color: np.ndarray):
        """在图像上绘制一个中心为(cy,cx)的实心小方块。"""
        y0 = max(0, cy - half)
        y1 = min(img.shape[0], cy + half)
        x0 = max(0, cx - half)
        x1 = min(img.shape[1], cx + half)
        img[y0:y1, x0:x1] = color

    # ---------- Pygame 渲染 ----------
    def _ensure_pygame(self) -> bool:
        if self._pg_inited:
            return True
        try:
            import pygame as pg
            self._pg = pg
            pg.init()
            cell = max(8, int(self._render_cell))
            board_w = self.width * cell
            board_h = self.height * cell
            if self.render_tensor_panel:
                # 右侧张量面板宽度与棋盘大致相当，便于并排观察
                panel_w = board_w
                size = (board_w + panel_w, board_h)
            else:
                size = (board_w, board_h)
            self._pg_screen = pg.display.set_mode(size)
            pg.display.set_caption("Snake")
            self._pg_clock = pg.time.Clock()
            try:
                # 使用默认字体，字号随cell调整；失败时静默降级
                self._pg_font = pg.font.Font(None, max(12, cell // 2))
            except Exception:
                self._pg_font = None
            self._pg_inited = True
            return True
        except Exception:
            self._pg_inited = False
            return False

    def _render_with_pygame(self):
        # 若 pygame 不可用，降级：不报错，仅不显示窗口
        if not self._ensure_pygame():
            # 同步最新 rgb（便于调用方在失败时获取帧）
            rgb = self._build_rgb_image(cell_size=max(8, int(self._render_cell)))
            self._last_rgb = rgb
            return None

        pg = self._pg
        screen = self._pg_screen
        clock = self._pg_clock
        cell = max(8, int(self._render_cell))

        try:
            pg.event.pump()
        except Exception:
            pass

        # 颜色
        # 调高对比度，避免看起来“全黑”
        BG = (18, 18, 22)
        GRID = (70, 70, 75)
        WALL = (90, 90, 110)
        BODY = (40, 170, 70)
        HEAD = (230, 230, 60)
        FOOD = (220, 70, 80)
        WHITE = (255, 255, 255)
        BLACK = (30, 30, 30)

        screen.fill(BG)

        # 网格线 + 外边框（1px）
        for x in range(0, self.width * cell, cell):
            pg.draw.line(screen, GRID, (x, 0), (x, self.height * cell), width=1)
        for y in range(0, self.height * cell, cell):
            pg.draw.line(screen, GRID, (0, y), (self.width * cell, y), width=1)
        pg.draw.rect(screen, GRID, pg.Rect(0, 0, self.width * cell, self.height * cell), width=1)

        # 墙体
        if self.state.walls:
            for wp in self.state.walls:
                x = int(getattr(wp, 'x', wp[0]))
                y = int(getattr(wp, 'y', wp[1]))
                if 0 <= x < self.width and 0 <= y < self.height:
                    pg.draw.rect(screen, WALL, pg.Rect(x * cell, y * cell, cell, cell))

        # 身体（不含头）
        if self.state.snake_body:
            for bp in self.state.snake_body[1:]:
                x, y = bp.x, bp.y
                if 0 <= x < self.width and 0 <= y < self.height:
                    pg.draw.rect(screen, BODY, pg.Rect(x * cell, y * cell, cell, cell))

        # 食物
        if self.state.food is not None:
            fx, fy = self.state.food.x, self.state.food.y
            if 0 <= fx < self.width and 0 <= fy < self.height:
                pg.draw.rect(screen, FOOD, pg.Rect(fx * cell, fy * cell, cell, cell))

        # 头部 + 眼睛
        hx, hy = self.state.head.x, self.state.head.y
        if 0 <= hx < self.width and 0 <= hy < self.height:
            pg.draw.rect(screen, HEAD, pg.Rect(hx * cell, hy * cell, cell, cell))
            d = max(2, cell // 6)
            off = max(2, cell // 5)
            dir_now = getattr(self, "direction", "right")
            if dir_now == 'up':
                pts = [(hx * cell + off, hy * cell + off), ((hx + 1) * cell - off, hy * cell + off)]
            elif dir_now == 'down':
                pts = [(hx * cell + off, (hy + 1) * cell - off), ((hx + 1) * cell - off, (hy + 1) * cell - off)]
            elif dir_now == 'left':
                pts = [(hx * cell + off, hy * cell + off), (hx * cell + off, (hy + 1) * cell - off)]
            else:  # right
                pts = [((hx + 1) * cell - off, hy * cell + off), ((hx + 1) * cell - off, (hy + 1) * cell - off)]
            for (cx, cy) in pts:
                pg.draw.rect(screen, WHITE, pg.Rect(cx - d, cy - d, 2 * d, 2 * d))
                pg.draw.rect(screen, BLACK, pg.Rect(cx - d // 2, cy - d // 2, max(1, d), max(1, d)))

        # 右侧：多通道张量面板（基于单帧 state_to_grid 输出）
        if self.render_tensor_panel:
            try:
                self._render_tensor_panel(screen, pg, cell)
            except Exception:
                # 调试面板失败时不影响主渲染
                pass

        try:
            pg.display.set_caption(self._build_title())
        except Exception:
            pass
        pg.display.flip()

        try:
            clock.tick(max(1, int(self.render_fps)))
        except Exception:
            pass

        return None

    def _render_tensor_panel(self, screen, pg, cell: int) -> None:
        """在棋盘右侧绘制最新一帧的 4 通道张量面板。

        English: Draw a compact 2x2 grid of the latest 4-channel
        state tensor (empty/body/head/food) next to the board.
        中文：在棋盘右侧以 2x2 子图形式展示最新一帧的
        空地/蛇身/蛇头/食物通道，便于对照观察。"""

        # 获取 (4, H, W) 的单帧 CHW 网格（数值为 0 或 255）
        grid_chw = self._get_single_frame()
        if grid_chw is None or grid_chw.shape[0] < 4:
            return

        H, W = self.height, self.width
        board_w = self.width * cell
        board_h = self.height * cell
        screen_w, _screen_h = screen.get_size()

        margin = max(4, cell // 4)
        panel_x0 = board_w + margin
        panel_y0 = margin
        panel_w = max(10, screen_w - panel_x0 - margin)
        panel_h = max(10, board_h - 2 * margin)

        # 每个子面板的宽高（2x2）
        sub_w = max(10, (panel_w - margin) // 2)
        sub_h = max(10, (panel_h - margin) // 2)

        # 单个格子的像素大小：尽量利用空间，同时保证整数
        cell_px = max(2, min(sub_w // W, sub_h // H))

        # 颜色方案：每个通道使用不同高亮色
        channel_colors = [
            (130, 130, 150),  # ch0 空地
            (40, 200, 90),    # ch1 蛇身
            (240, 220, 80),   # ch2 蛇头
            (230, 80, 90),    # ch3 食物
        ]
        bg_panel = (25, 25, 30)
        bg_cell = (10, 10, 10)
        border_color = (90, 90, 100)

        labels = [
            "ch0 empty",
            "ch1 body",
            "ch2 head",
            "ch3 food",
        ]

        for idx in range(4):
            ch = grid_chw[idx]
            row, col = divmod(idx, 2)

            sub_x0 = panel_x0 + col * (sub_w + margin)
            sub_y0 = panel_y0 + row * (sub_h + margin)

            # 子面板背景 + 边框
            sub_rect = pg.Rect(sub_x0, sub_y0, sub_w, sub_h)
            pg.draw.rect(screen, bg_panel, sub_rect)
            pg.draw.rect(screen, border_color, sub_rect, width=1)

            # 将 HxW 网格居中放进子面板
            grid_w_px = W * cell_px
            grid_h_px = H * cell_px
            gx0 = sub_x0 + max(0, (sub_w - grid_w_px) // 2)
            gy0 = sub_y0 + max(0, (sub_h - grid_h_px) // 2)

            active_color = channel_colors[idx]
            active_count = 0

            for y in range(H):
                for x in range(W):
                    v = int(ch[y, x])
                    is_active = v > 0
                    color = active_color if is_active else bg_cell
                    if is_active:
                        active_count += 1
                    rect = pg.Rect(
                        gx0 + x * cell_px,
                        gy0 + y * cell_px,
                        cell_px - 1,
                        cell_px - 1,
                    )
                    pg.draw.rect(screen, color, rect)

                    # 可选：在格子中绘制 0/1 数值
                    if (
                        self.render_tensor_show_values
                        and self._pg_font is not None
                        and cell_px >= 14
                    ):
                        try:
                            text = "1" if is_active else "0"
                            surf = self._pg_font.render(text, True, (230, 230, 230))
                            text_rect = surf.get_rect(
                                center=(
                                    gx0 + x * cell_px + cell_px / 2,
                                    gy0 + y * cell_px + cell_px / 2,
                                )
                            )
                            screen.blit(surf, text_rect)
                        except Exception:
                            # 字体渲染失败时静默跳过
                            pass

            # 子面板标题：通道名 + 激活格子数量
            label = labels[idx] if idx < len(labels) else f"ch{idx}"
            title = f"{label} (active={active_count})"
            if self._pg_font is not None:
                try:
                    title_surf = self._pg_font.render(title, True, (230, 230, 230))
                    title_rect = title_surf.get_rect(
                        midleft=(sub_x0 + 6, sub_y0 + self._pg_font.get_height() // 2 + 2)
                    )
                    screen.blit(title_surf, title_rect)
                except Exception:
                    pass

    def _get_obs(self):
        """获取帧堆叠观测（C, H, W），uint8，C=4*frame_stack（CHW）"""
        # 直接从帧堆叠器获取堆叠后的帧
        return self.frame_stacker.get_stacked_frames()

    # ---- 统计与持久化 ----
    def get_reward_stats(self):
        if not self.episode_scores_history:
            return {
                "total_episodes": 0,
                "average_reward": 0.0,
                "best_reward": 0.0,
                "worst_reward": 0.0,
            }
        return {
            "total_episodes": len(self.episode_scores_history),
            "average_reward": float(np.mean(self.episode_scores_history)),
            "best_reward": float(np.max(self.episode_scores_history)),
            "worst_reward": float(np.min(self.episode_scores_history)),
        }

    def plot_rewards_curve(self, filepath: str = "snake_rewards.png"):
        try:
            import matplotlib.pyplot as plt
            if not self.episode_scores_history:
                return None
            # Note: episode_scores_history stores foods-per-episode, not true return.
            # We keep the legacy function name for backward compatibility but label clearly.
            rewards = np.asarray(self.episode_scores_history, dtype=float)
            x = np.arange(len(rewards))
            plt.figure()
            plt.plot(x, rewards, label="Foods per Episode", color="#1f77b4", linewidth=1)
            # MA(5) 移动平均
            if len(rewards) >= 5:
                window = 5
                kernel = np.ones(window, dtype=float) / window
                ma = np.convolve(rewards, kernel, mode="valid")
                x_ma = np.arange(window - 1, len(rewards))
                plt.plot(x_ma, ma, label="MA(5)", color="#d62728", linewidth=2)
            # 累计平均曲线（从第0个 episode 开始的算术平均）
            cumulative_avg = np.cumsum(rewards) / (np.arange(len(rewards)) + 1)
            plt.plot(x, cumulative_avg, color="#2ca02c", linestyle="--", linewidth=1.5, label="Cumulative Avg")
            plt.title("Foods per Episode")
            plt.xlabel("Episode")
            plt.ylabel("Foods")
            plt.legend()
            plt.tight_layout()
            plt.savefig(filepath)
            plt.close()
            return filepath
        except Exception:
            return None

    def plot_food_curve(self, save_path: str = "food_curve.png"):
        """绘制每episode吃到食物的曲线图"""
        try:
            import matplotlib.pyplot as plt
            import os, tempfile
            # 确保中文字体支持（如果全局未设置）
            font_list = plt.rcParams.get('font.sans-serif', [])
            if not font_list or (isinstance(font_list, list) and len(font_list) == 0):
                chinese_fonts = [
                    'Noto Sans CJK SC',
                    'WenQuanYi Micro Hei',
                    'WenQuanYi Zen Hei',
                    'SimHei',
                    'Microsoft YaHei',
                    'DejaVu Sans',
                ]
                plt.rcParams['font.sans-serif'] = chinese_fonts
                plt.rcParams['axes.unicode_minus'] = False
            
            if not self.episode_scores_history or len(self.episode_scores_history) == 0:
                return False
            
            scores = np.array(self.episode_scores_history)
            episodes = np.arange(len(scores))
            
            plt.figure(figsize=(10, 6))
            plt.plot(episodes, scores, 'b-', linewidth=1, alpha=0.7, label='Foods per episode')
            
            # 计算从0-episode开始的平均数
            if len(scores) >= 1:
                cumulative_avg = np.cumsum(scores) / np.arange(1, len(scores) + 1)
                plt.plot(episodes, cumulative_avg, 'r-', linewidth=2, label='Cumulative average')
            
            plt.xlabel('Episode')
            plt.ylabel('Number of foods eaten')
            plt.title(f'Training progress: Foods per episode (Total {len(scores)} episodes)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            # 原子写入，避免观察者看不到中途写入的文件
            target_dir = os.path.dirname(os.path.abspath(save_path)) or "."
            os.makedirs(target_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target_dir, suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                plt.savefig(tmp_path, dpi=100)
                # 原子替换到目标路径
                os.replace(tmp_path, save_path)
            finally:
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except Exception:
                    pass
            plt.close()
            return True
        except Exception as e:
            print(f"保存食物曲线图时发生错误: {e}")
            import traceback
            traceback.print_exc()
            return False

    # ---- 复现性控制 ----
    def seed(self, seed: int):
        try:
            seed_int = int(seed)
        except Exception:
            seed_int = 1
        random.seed(seed_int)
        np.random.seed(seed_int)
        self._seed = seed_int
        return [seed_int]

    # 去除 __del__ 渲染逻辑，不做隐式保存
