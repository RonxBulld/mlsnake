"""
测试覆盖率分析和报告工具
分析代码覆盖率、测试完整性和缺失测试识别
"""

import os
import ast
import subprocess
import sys
from typing import Dict, List, Set, Any
from pathlib import Path


def analyze_code_coverage():
    """分析代码覆盖情况"""
    print("=== 代码分支覆盖分析 ===")

    # 分析snake_core.py中的函数和分支
    core_file = '/home/rexfield/mlsnake/snake_core.py'

    try:
        with open(core_file, 'r', encoding='utf-8') as f:
            content = f.read()

        tree = ast.parse(content)

        functions = []
        conditionals = 0
        loops = 0
        exceptions = 0

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                functions.append(node.name)
            elif isinstance(node, (ast.If, ast.IfExp)):
                conditionals += 1
            elif isinstance(node, (ast.For, ast.While)):
                loops += 1
            elif isinstance(node, ast.Try):
                exceptions += 1

        print(f"函数数量: {len(functions)}")
        print(f"条件分支: {conditionals}")
        print(f"循环结构: {loops}")
        print(f"异常处理: {exceptions}")

        # 分析测试覆盖
        test_files = [
            'test_direction_logic.py',
            'test_position_calculations.py',
            'test_collision_scenarios.py',
            'test_input_validation.py',
            'test_food_mechanism.py',
            'test_starvation_logic.py',
            'test_boundary_conditions.py',
            'test_random_food_generation.py',
            'test_error_handling.py',
            'test_scoring_system.py',
            'test_data_types.py',
            'test_game_state_consistency.py'
        ]

        covered_functions = set()

        for test_file in test_files:
            file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    test_content = f.read()

                # 检查哪些函数被测试了
                for func in functions:
                    if func in test_content:
                        covered_functions.add(func)

        coverage_rate = len(covered_functions) / len(functions) if functions else 0

        print(f"\n覆盖的函数: {len(covered_functions)}/{len(functions)}")
        print(".1%")

        if coverage_rate >= 0.8:
            print("SUCCESS: 测试覆盖率良好")
            return True
        else:
            print("WARNING: 测试覆盖率需要改进")
            return False

    except Exception as e:
        print(f"分析失败: {e}")
        return False


def run_test_suite():
    """运行完整的测试套件并收集结果"""
    print("\n=== 运行测试套件 ===")

    test_dir = Path(__file__).parent.parent
    core_dir = test_dir.parent

    # 运行所有测试文件
    test_results = {}

    for test_file in test_dir.glob("test_*.py"):
        if test_file.name.startswith("test_"):
            print(f"运行测试: {test_file.name}")

            try:
                # 设置Python路径
                env = os.environ.copy()
                env['PYTHONPATH'] = str(core_dir)

                # 运行测试文件
                result = subprocess.run(
                    [sys.executable, str(test_file)],
                    cwd=str(core_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30
                )

                if result.returncode == 0:
                    test_results[test_file.name] = "PASS"
                    print(f"✅ {test_file.name}: 通过")
                else:
                    test_results[test_file.name] = "FAIL"
                    print(f"❌ {test_file.name}: 失败")
                    if result.stderr:
                        print(f"错误输出: {result.stderr[:200]}...")

            except subprocess.TimeoutExpired:
                test_results[test_file.name] = "TIMEOUT"
                print(f"⏰ {test_file.name}: 超时")
            except Exception as e:
                test_results[test_file.name] = "ERROR"
                print(f"💥 {test_file.name}: 异常 {e}")

    return test_results


def generate_coverage_report():
    """生成综合覆盖率报告"""
    print("\n=== 生成测试覆盖率报告 ===")

    # 运行代码分析
    code_analysis = analyze_code_coverage()

    # 运行测试套件
    test_results = run_test_suite()

    # 计算统计信息
    total_tests = len(test_results)
    passed_tests = sum(1 for result in test_results.values() if result == "PASS")
    failed_tests = sum(1 for result in test_results.values() if result == "FAIL")
    error_tests = sum(1 for result in test_results.values() if result in ["TIMEOUT", "ERROR"])

    print("\n" + "=" * 60)
    print("🎯 测试覆盖率综合报告")
    print("=" * 60)

    print("\n📊 测试执行结果:")
    print(f"   总测试文件: {total_tests}")
    print(f"   通过: {passed_tests}")
    print(f"   失败: {failed_tests}")
    print(f"   异常: {error_tests}")

    if total_tests > 0:
        pass_rate = passed_tests / total_tests * 100
        print(f"   通过率: {pass_rate:.1f}%")
        if pass_rate >= 90:
            print("   ✅ 测试通过率优秀")
        elif pass_rate >= 75:
            print("   ⚠️  测试通过率良好")
        else:
            print("   ❌ 测试通过率需要改进")

    print("\n🔍 详细结果:")
    for test_file, result in test_results.items():
        status_icon = {
            "PASS": "✅",
            "FAIL": "❌",
            "TIMEOUT": "⏰",
            "ERROR": "💥"
        }.get(result, "❓")

        print(f"   {status_icon} {test_file}: {result}")

    print("\n📋 建议:")
    if failed_tests > 0:
        print("   - 检查失败的测试文件并修复问题")
    if error_tests > 0:
        print("   - 调查异常的测试文件")
    if passed_tests / total_tests < 0.8:
        print("   - 考虑增加更多测试用例")
    else:
        print("   - 测试套件运行良好")

    print("\n" + "=" * 60)

    return passed_tests == total_tests


if __name__ == "__main__":
    print("开始生成测试覆盖率报告")
    print("=" * 50)

    success = generate_coverage_report()

    print("\n" + "=" * 50)
    if success:
        print("🎉 测试覆盖率报告生成完成 - 所有测试通过！")
    else:
        print("⚠️  测试覆盖率报告生成完成 - 发现问题需要修复")