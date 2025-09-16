"""
验证异常情况测试是否充分
检查异常处理测试的完整性
"""

import os


def check_exception_test_coverage():
    """检查异常测试覆盖情况"""
    print("=== 异常情况测试完整性检查 ===")

    # 检查异常测试文件
    error_test_file = '/home/rexfield/mlsnake/tests/test_error_handling.py'

    if not os.path.exists(error_test_file):
        print("ERROR: test_error_handling.py文件不存在")
        return False

    try:
        with open(error_test_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # 统计测试函数数量
        test_functions = content.count('def test_')
        print(f"异常测试函数数量: {test_functions}")

        # 检查是否覆盖了所有主要函数
        functions_to_test = [
            'get_new_direction',
            'get_new_head_position',
            'check_collision',
            'state_to_grid',
            'grid_to_state',
            'snake_game_step',
            'generate_random_food',
            'create_initial_state'
        ]

        covered_functions = 0
        for func in functions_to_test:
            if func in content:
                covered_functions += 1

        coverage_rate = covered_functions / len(functions_to_test)
        print(f"函数异常测试覆盖: {covered_functions}/{len(functions_to_test)} ({coverage_rate:.1%})")

        # 检查异常类型覆盖
        exception_types = [
            'ValueError',
            'TypeError'
        ]

        covered_exceptions = 0
        for exc_type in exception_types:
            if exc_type in content:
                covered_exceptions += 1

        exception_coverage = covered_exceptions / len(exception_types)
        print(f"异常类型测试覆盖: {covered_exceptions}/{len(exception_types)} ({exception_coverage:.1%})")

        # 总体评估
        overall_coverage = (coverage_rate + exception_coverage) / 2

        print(f"总体异常测试评估:")
        if overall_coverage >= 0.8:
            print("SUCCESS: 异常情况测试充分")
            return True
        else:
            print("WARNING: 异常情况测试需要改进")
            return False

    except Exception as e:
        print(f"分析异常测试文件失败: {e}")
        return False


if __name__ == "__main__":
    print("开始验证异常情况测试是否充分")
    print("=" * 40)

    success = check_exception_test_coverage()

    print("\n" + "=" * 40)
    if success:
        print("异常情况测试充分性验证完成")
    else:
        print("异常情况测试需要改进")