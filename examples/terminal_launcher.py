"""
终端界面贪吃蛇游戏启动器 - 实时控制版本
允许用户在终端中实时手动游玩贪吃蛇游戏

特性:
- 实时键盘控制，无需按回车
- 支持 WASD 键和方向键
- 自动游戏循环，按固定时间间隔前进
- curses 界面，流畅的游戏体验

运行方法:
    python3 examples/terminal_launcher.py

控制:
    W/A/S/D 或方向键: 控制蛇的移动方向
    Q: 退出游戏
"""

import os
import sys
import time
import curses
import numpy as np

# 添加项目根目录到路径，确保能导入 snake_core
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from snake_core import (
    create_initial_state,
    snake_game_step,
    grid_to_state,
    generate_random_food,
    state_to_grid,
    GameState,
    GameStateTuple,
    Point,
    get_new_direction
)


def clear_screen():
    """清空终端屏幕

    根据操作系统类型执行相应的清屏命令：
    - Windows: 使用'cls'命令
    - Unix/Linux/macOS: 使用'clear'命令
    """
    os.system('cls' if os.name == 'nt' else 'clear')


def print_grid_curses(stdscr, grid, title="", start_y=0):
    """在curses窗口中打印网格状态"""
    term_height, term_width = stdscr.getmaxyx()
    grid_height, grid_width = grid.shape
    y = start_y

    # 检查是否超出终端边界
    required_width = grid_width * 2 + 2  # 左右边框各1，网格每格占2字符
    required_height = grid_height + 2 + (1 if title else 0)  # 网格 + 上下边框 + 标题

    if y + required_height > term_height or required_width > term_width:
        # 如果超出边界，只显示简单的文本信息
        if y < term_height:
            stdscr.addstr(y, 0, f"网格太大 ({grid_width}x{grid_height}) 无法完整显示")
            y += 1
            if y < term_height:
                stdscr.addstr(y, 0, f"终端尺寸: {term_width}x{term_height}")
        return y + 1

    if title and y < term_height:
        stdscr.addstr(y, 0, title)
        y += 1

    # 打印顶部边框
    if y < term_height:
        border_width = min(required_width, term_width)
        stdscr.addstr(y, 0, "┌" + "─" * (border_width - 2) + "┐")
        y += 1

    # 打印网格内容
    for row in range(grid_height):
        if y >= term_height:
            break
        stdscr.addstr(y, 0, "│")
        for col in range(grid_width):
            if 1 + col * 2 + 2 > term_width:  # 确保有空间写字符
                break
            cell = grid[row, col]
            if cell == GameState.EMPTY.value:
                stdscr.addstr(y, 1 + col * 2, "  ")
            elif cell == GameState.SNAKE_BODY.value:
                stdscr.addstr(y, 1 + col * 2, "░░")
            elif cell == GameState.SNAKE_HEAD.value:
                stdscr.addstr(y, 1 + col * 2, "██")
            elif cell == GameState.FOOD.value:
                stdscr.addstr(y, 1 + col * 2, "🍎")
            elif cell == GameState.WALL.value:
                stdscr.addstr(y, 1 + col * 2, "▓▓")

        if 1 + grid_width * 2 < term_width:
            stdscr.addstr(y, 1 + grid_width * 2, "│")
        y += 1

    # 打印底部边框
    if y < term_height:
        border_width = min(required_width, term_width)
        stdscr.addstr(y, 0, "└" + "─" * (border_width - 2) + "┘")
        y += 1

    return y


def get_realtime_input(stdscr):
    """
    获取实时键盘输入（非阻塞）
    支持 WASD 键和方向键
    返回: 'up', 'down', 'left', 'right', 'quit' 或 None
    """
    # 设置非阻塞模式
    stdscr.nodelay(True)

    try:
        key = stdscr.getch()

        # curses返回的是ASCII码或特殊键码
        if key == ord('w') or key == ord('W'):
            return 'up'
        elif key == ord('s') or key == ord('S'):
            return 'down'
        elif key == ord('a') or key == ord('A'):
            return 'left'
        elif key == ord('d') or key == ord('D'):
            return 'right'
        elif key == ord('q') or key == ord('Q'):
            return 'quit'
        elif key == curses.KEY_UP:
            return 'up'
        elif key == curses.KEY_DOWN:
            return 'down'
        elif key == curses.KEY_LEFT:
            return 'left'
        elif key == curses.KEY_RIGHT:
            return 'right'

    except:
        pass

    return None


def print_game_info_curses(stdscr, steps, score, direction, last_food_steps, max_starvation_steps, start_y):
    """在curses窗口中打印游戏信息"""
    term_height, term_width = stdscr.getmaxyx()

    if start_y < term_height:
        info_text = f"步数: {steps} | 得分: {score} | 朝向: {direction} | 距上次进食: {last_food_steps}/{max_starvation_steps}"
        stdscr.addstr(start_y, 0, info_text[:term_width-1])

    if start_y + 1 < term_height:
        control_text = "控制: WASD 或方向键移动, Q 退出"
        stdscr.addstr(start_y + 1, 0, control_text[:term_width-1])

    return start_y + 3


def show_welcome_screen(stdscr):
    """显示欢迎屏幕"""
    stdscr.clear()

    # 居中显示欢迎信息
    term_height, term_width = stdscr.getmaxyx()
    welcome_lines = [
        "🐍 贪吃蛇游戏启动器 🐍",
        "",
        "游戏规则:",
        "• 使用 WASD 或方向键控制蛇的移动",
        "• 吃到 🍎 食物可以得分和增长身体",
        "• 撞墙或撞到自己身体游戏结束",
        "• 太久没吃食物也会饿死",
        "",
        "控制键: W(上) A(左) S(下) D(右) 或 Q(退出)",
        "",
        "按任意键开始游戏..."
    ]

    start_y = max(0, (term_height - len(welcome_lines)) // 2)
    for i, line in enumerate(welcome_lines):
        if start_y + i >= term_height:
            break
        x = max(0, (term_width - len(line)) // 2)
        # 确保文本不会超出右边界
        display_text = line[:term_width - x]
        if display_text:  # 只在有文本时才显示
            stdscr.addstr(start_y + i, x, display_text)

    stdscr.refresh()
    stdscr.getch()  # 等待按键


def show_game_over_screen(stdscr, grid, reason, score, steps, width, height):
    """显示游戏结束屏幕"""
    term_height, term_width = stdscr.getmaxyx()
    stdscr.clear()

    y = 0

    # 显示最终游戏状态
    y = print_grid_curses(stdscr, grid, "💀 游戏结束", y)

    # 显示统计信息
    if y < term_height:
        separator = "=" * min(40, term_width - 1)
        stdscr.addstr(y, 0, separator)
        y += 1

    # 根据结束原因显示不同的消息
    if y < term_height:
        if reason == 'hit_wall':
            stdscr.addstr(y, 0, "💥 游戏结束原因: 撞墙了！")
        elif reason == 'hit_self':
            stdscr.addstr(y, 0, "💥 游戏结束原因: 撞到自己了！")
        elif reason == 'starvation':
            stdscr.addstr(y, 0, "😵 游戏结束原因: 饿死了！")
        else:
            reason_text = f"💥 游戏结束原因: {reason}"
            stdscr.addstr(y, 0, reason_text[:term_width-1])
        y += 2

    # 显示分数和统计
    if y < term_height:
        score_text = f"🏆 最终得分: {score}"
        stdscr.addstr(y, 0, score_text[:term_width-1])
        y += 1

    if y < term_height:
        steps_text = f"👣 总步数: {steps}"
        stdscr.addstr(y, 0, steps_text[:term_width-1])
        y += 1

    if y < term_height:
        time_text = f"⏱️  生存时间: {steps * 0.15:.1f} 秒"
        stdscr.addstr(y, 0, time_text[:term_width-1])
        y += 2

    if score > 0 and y < term_height:
        avg_text = f"⭐ 平均每 {steps/score:.1f} 步吃到一个食物"
        stdscr.addstr(y, 0, avg_text[:term_width-1])
    elif y < term_height:
        hint_text = "💡 提示: 多吃点食物可以获得更高分数！"
        stdscr.addstr(y, 0, hint_text[:term_width-1])

    y += 2

    if y < term_height:
        separator = "=" * min(40, term_width - 1)
        stdscr.addstr(y, 0, separator)
        y += 1

    if y < term_height:
        exit_text = "按 Enter 键退出游戏..."
        stdscr.addstr(y, 0, exit_text[:term_width-1])

    stdscr.refresh()
    # 阻塞等待 Enter 键，确保画面定格
    try:
        stdscr.nodelay(False)
        stdscr.keypad(True)
    except Exception:
        pass
    while True:
        ch = stdscr.getch()
        if ch in (curses.KEY_ENTER, 10, 13):
            break


def game_loop(stdscr):
    """游戏主循环"""
    # 游戏配置
    width, height = 20, 15
    max_starvation_steps = 200
    game_speed = 0.15  # 游戏速度（秒每步）

    # 初始化游戏状态
    state = create_initial_state(width, height)
    grid = state_to_grid(width, height, state.snake_body, state.head, state.food)
    direction = 'right'  # 初始朝向
    steps = 0
    score = 0
    last_food_steps = 0

    # 显示欢迎屏幕
    show_welcome_screen(stdscr)

    last_move_time = time.time()

    while True:
        current_time = time.time()

        # 检查是否应该执行下一步移动
        if current_time - last_move_time >= game_speed:
            # 获取用户输入（实时）
            user_input = get_realtime_input(stdscr)

            # 处理退出
            if user_input == 'quit':
                break

            # 确定动作：如果有输入就转向，否则直行
            action = 'straight'
            if user_input:
                # 计算需要执行的动作来达到期望的方向
                desired_direction = user_input

                # 计算从当前方向到期望方向需要的动作
                directions = ['up', 'right', 'down', 'left']
                current_idx = directions.index(direction)
                desired_idx = directions.index(desired_direction)

                # 计算最短旋转方向
                diff = (desired_idx - current_idx) % 4
                if diff == 1:
                    action = 'right'  # 顺时针旋转
                elif diff == 3:
                    action = 'left'   # 逆时针旋转
                elif diff == 2:
                    action = 'right'  # 180度转弯，选择一个方向
                else:
                    action = 'straight'  # 已经在正确方向

            # 执行游戏步骤
            new_state, game_over, reason = snake_game_step(
                state=state,
                width=width,
                height=height,
                direction=direction,
                action=action,
                steps=steps,
                score=score,
                last_food_steps=last_food_steps,
                max_starvation_steps=max_starvation_steps
            )

            # 更新方向
            direction = get_new_direction(direction, action)

            # 注意：snake_game_step已经处理了食物检测和蛇身增长
            # 我们需要检查是否需要生成新食物
            if new_state.food is None:
                # 食物被吃掉了，需要生成新食物
                score += 1
                last_food_steps = 0
                # 生成新食物位置
                new_food_pos = generate_random_food(new_state, width, height)
                if new_food_pos != Point(-1, -1):
                    # 更新状态中的食物位置
                    new_state = GameStateTuple(snake_body=new_state.snake_body, food=new_food_pos)
            else:
                last_food_steps += 1

            steps += 1
            state = new_state
            grid = state_to_grid(width, height, state.snake_body, state.head, state.food)
            last_move_time = current_time

            # 检查游戏结束
            if game_over:
                show_game_over_screen(stdscr, grid, reason, score, steps, width, height)
                break

        # 实时更新显示
        stdscr.clear()

        # 显示游戏网格
        y = print_grid_curses(stdscr, grid, "🐍 贪吃蛇游戏")

        # 显示游戏信息
        print_game_info_curses(stdscr, steps, score, direction, last_food_steps, max_starvation_steps, y)

        stdscr.refresh()

        # 小延迟避免CPU占用过高
        time.sleep(0.01)


def main():
    """主函数：终端贪吃蛇游戏的入口点

    使用curses库启动终端游戏界面，初始化游戏循环。
    处理游戏的启动和基本的异常处理。
    """
    curses.wrapper(game_loop)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n游戏被中断。感谢游玩！")
    except Exception as e:
        print(f"\n发生错误: {e}")
        print("游戏退出。")
