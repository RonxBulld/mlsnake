#!/usr/bin/env python3
"""
运行所有测试的脚本
自动发现并运行tests目录下的所有测试文件

用法:
  python run_all_tests.py              # 只运行正式测试
  python run_all_tests.py --debug      # 包含调试脚本
  python run_all_tests.py --help       # 显示帮助信息
"""

import os
import sys
import importlib.util
import traceback
import argparse
from pathlib import Path


def run_single_test(test_file):
    """运行单个测试文件"""
    print(f"\n{'='*60}")
    print(f"运行测试: {test_file.name}")
    print('='*60)

    try:
        # 使用subprocess运行Python脚本，设置正确的Python路径
        import subprocess
        env = os.environ.copy()
        env['PYTHONPATH'] = str(test_file.parent.parent)  # 添加项目根目录到Python路径

        result = subprocess.run(
            [sys.executable, str(test_file)],
            capture_output=True,
            text=True,
            timeout=300,  # 5分钟超时
            env=env,
            cwd=str(test_file.parent.parent)  # 在项目根目录运行
        )

        # 打印输出
        if result.stdout:
            print(result.stdout)

        if result.stderr:
            print("错误输出:", result.stderr, file=sys.stderr)

        if result.returncode == 0:
            print(f"✅ 测试 {test_file.name} 完成")
            return True
        else:
            print(f"❌ 测试 {test_file.name} 失败 (退出码: {result.returncode})")
            return False

    except subprocess.TimeoutExpired:
        print(f"❌ 测试 {test_file.name} 超时")
        return False
    except Exception as e:
        print(f"❌ 测试 {test_file.name} 失败: {e}")
        traceback.print_exc()
        return False


def run_all_tests(include_debug=False):
    """运行所有测试"""
    print("🐍 贪吃蛇游戏测试运行器")
    print("="*60)

    # 获取测试目录路径
    tests_dir = Path(__file__).parent / "tests"
    debug_dir = Path(__file__).parent / "debug"

    # 检查目录存在性
    dirs_to_check = []
    if tests_dir.exists():
        dirs_to_check.append(("tests", tests_dir))

    # 只有在明确要求时才包含debug目录
    if include_debug and debug_dir.exists():
        dirs_to_check.append(("debug", debug_dir))
        print("📋 包含调试脚本")
    elif debug_dir.exists():
        print("📋 跳过调试脚本 (使用 --debug 包含它们)")

    if not dirs_to_check:
        print("❌ 没有找到测试或调试目录")
        return False

    # 找到所有test_*.py和debug_*.py文件
    test_files = []
    for dir_name, dir_path in dirs_to_check:
        if dir_name == "tests":
            test_files.extend(sorted(dir_path.glob("test_*.py")))
        elif dir_name == "debug":
            test_files.extend(sorted(dir_path.glob("debug_*.py")))

    if not test_files:
        print("❌ 没有找到测试或调试文件")
        return False

    print(f"发现 {len(test_files)} 个测试/调试文件:")
    for test_file in test_files:
        print(f"  - {test_file.name}")

    # 运行所有测试
    passed = 0
    failed = 0

    for test_file in test_files:
        if run_single_test(test_file):
            passed += 1
        else:
            failed += 1

    # 打印总结
    print(f"\n{'='*60}")
    print("测试/调试总结:")
    print(f"  总计: {len(test_files)} 个测试/调试文件")
    print(f"  通过: {passed} 个")
    print(f"  失败: {failed} 个")

    if failed == 0:
        print("🎉 所有测试和调试都通过了!")
        return True
    else:
        print(f"❌ 有 {failed} 个测试/调试失败")
        return False


def main():
    """主函数：测试运行脚本的入口点

    解析命令行参数并执行所有测试文件。
    支持包含调试脚本和详细输出的选项。
    处理各种异常情况并提供适当的退出码。
    """
    parser = argparse.ArgumentParser(description='运行贪吃蛇游戏测试')
    parser.add_argument('--debug', action='store_true',
                       help='包含调试脚本 (debug/ 目录)')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='详细输出')

    args = parser.parse_args()

    try:
        success = run_all_tests(include_debug=args.debug)
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n🛑 用户中断测试运行")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 运行测试时发生错误: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
