"""
验证测试用例的独立性
检查测试函数是否相互独立
"""

import os
import ast
import re


def check_test_independence():
    """检查测试用例的独立性"""
    print("=== 测试用例独立性检查 ===")

    test_files = [
        'test_snake.py',
        'test_collision_scenarios.py',
        'test_position_calculations.py',
        'test_direction_logic.py',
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

    independence_issues = []

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 检查文件级别的独立性问题
                issues = check_file_independence(content, test_file)
                independence_issues.extend(issues)

            except Exception as e:
                independence_issues.append(f"{test_file}: 独立性检查失败 {e}")

    if independence_issues:
        print(f"发现 {len(independence_issues)} 个独立性问题:")
        for issue in independence_issues[:5]:  # 只显示前5个
            print(f"  - {issue}")
        if len(independence_issues) > 5:
            print(f"  ... 还有 {len(independence_issues) - 5} 个问题")
        return False
    else:
        print("SUCCESS: 所有测试用例独立性良好")
        return True


def check_file_independence(content: str, filename: str) -> list:
    """检查单个文件的测试独立性"""
    issues = []

    # 检查是否有全局状态修改
    global_modifications = re.findall(r'\bglobal\s+\w+', content)
    if global_modifications:
        issues.append(f"{filename}: 发现全局变量修改 {len(global_modifications)} 处")

    # 检查是否有类级别的状态
    class_definitions = re.findall(r'\bclass\s+\w+', content)
    if class_definitions:
        issues.append(f"{filename}: 发现类定义，可能影响测试独立性")

    # 检查setup/teardown函数
    setup_functions = re.findall(r'def setUp|def tearDown|def setup|def teardown', content)
    if setup_functions:
        # 这实际上是好的做法，但需要检查是否正确使用
        pass  # pytest的setup函数是正常的

    # 检查是否有模块级别的状态修改
    module_state_mods = re.findall(r'^\w+\s*=.*', content, re.MULTILINE)
    # 过滤掉正常的导入和函数定义
    module_state_mods = [mod for mod in module_state_mods
                         if not any(keyword in mod for keyword in ['import', 'from', 'def', 'class'])]

    if len(module_state_mods) > 5:  # 如果有太多模块级别状态
        issues.append(f"{filename}: 发现 {len(module_state_mods)} 个模块级状态，可能影响独立性")

    # 检查测试函数之间的依赖
    test_functions = re.findall(r'def test_\w+', content)
    if len(test_functions) > 1:
        # 检查是否有跨测试的状态依赖
        cross_test_deps = check_cross_test_dependencies(content, filename)
        issues.extend(cross_test_deps)

    return issues


def check_cross_test_dependencies(content: str, filename: str) -> list:
    """检查跨测试的依赖关系"""
    issues = []

    # 查找所有测试函数
    test_functions = re.findall(r'def (test_\w+)', content)

    if len(test_functions) <= 1:
        return issues

    # 检查是否有共享的全局变量或状态
    lines = content.split('\n')
    test_boundaries = []

    # 找到测试函数的边界
    for i, line in enumerate(lines):
        if line.startswith('def test_'):
            test_boundaries.append(i)

    test_boundaries.append(len(lines))  # 添加文件末尾

    # 检查每个测试函数的范围
    for i in range(len(test_boundaries) - 1):
        start_line = test_boundaries[i]
        end_line = test_boundaries[i + 1]

        test_content = '\n'.join(lines[start_line:end_line])

        # 检查是否有对外部状态的依赖
        external_deps = re.findall(r'\bself\.\w+|\bglobal\s+\w+', test_content)
        if external_deps:
            issues.append(f"{filename}: 测试函数 {test_functions[i]} 可能依赖外部状态")

    return issues


def check_isolation_quality():
    """检查测试隔离质量"""
    print("\n=== 测试隔离质量检查 ===")

    # 检查是否有测试运行顺序依赖
    isolation_issues = []

    # 这里可以添加更复杂的隔离检查
    # 例如：检查是否有随机种子设置、临时文件创建等

    test_files = [
        'test_random_food_generation.py',  # 可能有随机性
        'test_performance_scalability.py'  # 可能有性能测试
    ]

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 检查随机种子设置
                if 'random.seed' in content:
                    isolation_issues.append(f"{test_file}: 使用随机种子，可能影响测试隔离")

                # 检查时间相关函数
                if 'time.' in content:
                    isolation_issues.append(f"{test_file}: 使用时间函数，可能影响测试隔离")

                # 检查文件操作
                if 'open(' in content or 'os.' in content:
                    isolation_issues.append(f"{test_file}: 可能进行文件操作，影响测试隔离")

            except Exception as e:
                isolation_issues.append(f"{test_file}: 隔离检查失败 {e}")

    if isolation_issues:
        print(f"发现 {len(isolation_issues)} 个隔离问题:")
        for issue in isolation_issues:
            print(f"  - {issue}")
        return False
    else:
        print("SUCCESS: 所有测试隔离良好")
        return True


if __name__ == "__main__":
    print("开始验证测试用例的独立性")
    print("=" * 40)

    success1 = check_test_independence()
    success2 = check_isolation_quality()

    print("\n" + "=" * 40)
    if success1 and success2:
        print("测试用例独立性验证完成")
    else:
        print("测试用例存在独立性问题")
