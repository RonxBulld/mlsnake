"""
测试辅助工具模块
提供统一的测试输出格式和公共辅助函数
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Dict, List, Tuple, Any, Optional
from snake_core import Point


class TestFormatter:
    """统一的测试输出格式化器"""

    # 颜色定义（如果支持ANSI颜色）
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    RESET = '\033[0m'

    @staticmethod
    def supports_color() -> bool:
        """检查终端是否支持颜色"""
        return hasattr(sys.stdout, 'isatty') and sys.stdout.isatty()

    @staticmethod
    def success(text: str) -> str:
        """格式化成功消息"""
        if TestFormatter.supports_color():
            return f"{TestFormatter.GREEN}✅ {text}{TestFormatter.RESET}"
        return f"✅ {text}"

    @staticmethod
    def failure(text: str) -> str:
        """格式化失败消息"""
        if TestFormatter.supports_color():
            return f"{TestFormatter.RED}❌ {text}{TestFormatter.RESET}"
        return f"❌ {text}"

    @staticmethod
    def warning(text: str) -> str:
        """格式化警告消息"""
        if TestFormatter.supports_color():
            return f"{TestFormatter.YELLOW}⚠️  {text}{TestFormatter.RESET}"
        return f"⚠️  {text}"

    @staticmethod
    def info(text: str) -> str:
        """格式化信息消息"""
        if TestFormatter.supports_color():
            return f"{TestFormatter.BLUE}ℹ️  {text}{TestFormatter.RESET}"
        return f"ℹ️  {text}"

    @staticmethod
    def header(text: str, emoji: str = "🧪") -> str:
        """格式化测试头部"""
        separator = "=" * (len(text) + len(emoji) + 3)
        return f"\n{separator}\n{emoji} {text}\n{separator}"

    @staticmethod
    def section(text: str) -> str:
        """格式化测试章节"""
        return f"\n--- {text} ---"

    @staticmethod
    def summary(passed: int, total: int, test_name: str) -> str:
        """格式化测试总结"""
        success_rate = (passed / total * 100) if total > 0 else 0
        status = "通过" if passed == total else "部分失败"

        result = f"\n📊 {test_name}测试总结:\n"
        result += f"✅ 通过: {passed}/{total} ({success_rate:.1f}%)"

        if passed == total:
            result += f"\n🎉 所有{test_name}测试通过！"
        else:
            result += f"\n⚠️  {test_name}测试{status}，需要检查逻辑。"

        return result


class TestStateBuilder:
    """测试状态构建器"""

    @staticmethod
    def create_basic_state(
        width: int = 10,
        height: int = 10,
        snake_body: Optional[List[Point]] = None,
        snake_head: Optional[Point] = None,
        direction: str = 'right',
        food: Optional[Point] = None,
        steps: int = 0,
        score: int = 0,
        last_food_steps: int = 0
    ) -> Dict[str, Any]:
        """
        创建基本的游戏状态

        Args:
            width: 游戏区域宽度
            height: 游戏区域高度
            snake_body: 蛇身位置列表
            snake_head: 蛇头位置
            direction: 当前方向
            food: 食物位置
            steps: 已进行的步数
            score: 当前得分
            last_food_steps: 距离上次进食的步数

        Returns:
            完整的游戏状态字典
        """
        if snake_body is None:
            snake_body = [Point(4, 5)]

        if snake_head is None:
            snake_head = Point(5, 5)

        if food is None:
            food = Point(7, 5)

        return {
            'width': width,
            'height': height,
            'steps': steps,
            'score': score,
            'snake_body': snake_body,
            'snake_head': snake_head,
            'direction': direction,
            'food': food,
            'last_food_steps': last_food_steps
        }

    @staticmethod
    def create_boundary_state(
        position: str = 'corner',
        width: int = 10,
        height: int = 10,
        direction: str = 'right'
    ) -> Dict[str, Any]:
        """
        创建边界位置的测试状态

        Args:
            position: 位置类型 ('corner', 'edge', 'center')
            width: 游戏区域宽度
            height: 游戏区域高度
            direction: 蛇的移动方向

        Returns:
            边界位置的游戏状态
        """
        if position == 'corner':
            # 左上角
            snake_body = [Point(0, 1)]
            snake_head = Point(0, 0)
            food = Point(2, 2)
        elif position == 'edge':
            # 上边界中点
            snake_body = [Point(width//2, 1)]
            snake_head = Point(width//2, 0)
            food = Point(width//2 + 2, 2)
        else:  # center
            snake_body = [Point(width//2 - 1, height//2)]
            snake_head = Point(width//2, height//2)
            food = Point(width//2 + 2, height//2)

        return TestStateBuilder.create_basic_state(
            width=width,
            height=height,
            snake_body=snake_body,
            snake_head=snake_head,
            direction=direction,
            food=food
        )

    @staticmethod
    def create_collision_state(
        collision_type: str = 'wall',
        width: int = 10,
        height: int = 10
    ) -> Dict[str, Any]:
        """
        创建碰撞场景的测试状态

        Args:
            collision_type: 碰撞类型 ('wall', 'self')
            width: 游戏区域宽度
            height: 游戏区域高度

        Returns:
            碰撞场景的游戏状态
        """
        if collision_type == 'wall':
            # 蛇头即将撞墙
            snake_body = [(8, 5)]
            snake_head = (9, 5)
            direction = 'right'
            food = (7, 5)
        else:  # self collision
            # 蛇即将撞到自己
            snake_body = [(5, 5), (6, 5), (7, 5), (7, 6), (6, 6)]
            snake_head = (5, 6)
            direction = 'up'
            food = (3, 3)

        return TestStateBuilder.create_basic_state(
            width=width,
            height=height,
            snake_body=snake_body,
            snake_head=snake_head,
            direction=direction,
            food=food
        )


class TestRunner:
    """测试运行器"""

    def __init__(self, test_name: str):
        self.test_name = test_name
        self.results = []

    def run_test(self, test_func, *args, **kwargs):
        """运行单个测试函数"""
        try:
            result = test_func(*args, **kwargs)
            self.results.append(result)
            return result
        except Exception as e:
            print(TestFormatter.failure(f"测试异常: {type(e).__name__}: {e}"))
            self.results.append(False)
            return False

    def print_summary(self):
        """打印测试总结"""
        passed = sum(self.results)
        total = len(self.results)
        print(TestFormatter.summary(passed, total, self.test_name))
        return passed == total


# 全局测试格式化器实例
test_fmt = TestFormatter()
state_builder = TestStateBuilder()
