"""
检查断言(assertion)逻辑是否正确
验证所有测试文件中的断言语句的逻辑正确性
"""

import os
import ast
import re
from typing import Dict, List, Any


def analyze_assertion_logic(file_path: str) -> Dict[str, Any]:
    """分析测试文件中的断言逻辑"""
    results = {
        'file': os.path.basename(file_path),
        'assertions_found': 0,
        'logic_issues': [],
        'assertions_valid': True,
        'assertion_types': {}
    }

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 解析AST来查找断言语句
        tree = ast.parse(content)

        assertions = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                assertions.append(node)

        results['assertions_found'] = len(assertions)

        # 分析每个断言的逻辑
        for i, assertion in enumerate(assertions):
            issues = analyze_single_assertion(assertion, content, i + 1)
            if issues:
                results['logic_issues'].extend(issues)
                results['assertions_valid'] = False

        # 统计断言类型
        results['assertion_types'] = count_assertion_types(assertions)

    except Exception as e:
        results['logic_issues'].append(f"解析断言失败: {e}")
        results['assertions_valid'] = False

    return results


def analyze_single_assertion(assertion: ast.Assert, content: str, assertion_num: int) -> List[str]:
    """分析单个断言语句的逻辑"""
    issues = []

    try:
        # 获取断言的源代码
        assertion_code = ast.get_source_segment(content, assertion)
        if assertion_code:
            assertion_code = assertion_code.strip()

            # 检查常见的断言逻辑问题
            issues.extend(check_assertion_patterns(assertion_code, assertion_num))

            # 检查断言表达式的复杂性
            if isinstance(assertion.test, ast.Compare):
                issues.extend(check_comparison_assertion(assertion.test, assertion_num))
            elif isinstance(assertion.test, ast.Call):
                issues.extend(check_function_call_assertion(assertion.test, assertion_num))

    except Exception as e:
        issues.append(f"断言{assertion_num}分析失败: {e}")

    return issues


def check_assertion_patterns(assertion_code: str, assertion_num: int) -> List[str]:
    """检查断言代码的常见模式问题"""
    issues = []

    # 检查空断言
    if assertion_code == "assert" or assertion_code == "assert ":
        issues.append(f"断言{assertion_num}: 空断言语句")
        return issues

    # 检查总是为真的断言
    always_true_patterns = [
        "assert True",
        "assert 1",
        "assert \"string\"",
        "assert [] is not None",  # 列表总是not None
    ]

    for pattern in always_true_patterns:
        if pattern in assertion_code:
            issues.append(f"断言{assertion_num}: 总是为真的断言 '{pattern}'")

    # 检查总是为假的断言（但排除合理的测试模式）
    always_false_patterns = [
        "assert False",
        "assert None",
        "assert 0",
        "assert []",
        "assert {}",
    ]

    # 排除合理的assert False使用模式（在异常处理中）
    exclude_patterns = [
        "应该抛出异常",  # 中文注释
        "should raise",   # 英文注释
        "expect",         # 期望
        "抛出ValueError", # 具体的异常类型
        "抛出TypeError",  # 具体的异常类型
        "抛出异常",       # 通用异常
    ]

    is_reasonable_false = any(excl in assertion_code for excl in exclude_patterns)

    for pattern in always_false_patterns:
        if pattern in assertion_code and not is_reasonable_false:
            issues.append(f"断言{assertion_num}: 总是为假的断言 '{pattern}'")

    # 检查不等于None的比较
    if "is not None" in assertion_code:
        issues.append(f"断言{assertion_num}: 使用'is not None'，建议使用更具体的断言")

    # 检查相等比较
    if "==" in assertion_code and not any(x in assertion_code for x in ["len(", "type(", "isinstance("]):
        issues.append(f"断言{assertion_num}: 使用'=='进行相等比较，考虑使用更具体的断言")

    # 检查魔法数字
    magic_numbers = re.findall(r'\b\d+\b', assertion_code)
    for num in magic_numbers:
        if num not in ['0', '1', '2', '3', '4', '5'] and len(num) > 1:
            issues.append(f"断言{assertion_num}: 发现魔法数字 '{num}'，建议使用常量")

    return issues


def check_comparison_assertion(compare_node: ast.Compare, assertion_num: int) -> List[str]:
    """检查比较断言的逻辑"""
    issues = []

    try:
        # 检查比较操作符的数量
        if len(compare_node.ops) > 1:
            issues.append(f"断言{assertion_num}: 链式比较，建议拆分为多个断言")

        # 检查比较操作符类型
        for op in compare_node.ops:
            if isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE)):
                # 数值比较，检查是否合理
                left_side = ast.dump(compare_node.left)
                comparators = [ast.dump(comp) for comp in compare_node.comparators]

                # 检查是否在比较不相关的类型
                if 'Name' in left_side and any('Str' in comp for comp in comparators):
                    issues.append(f"断言{assertion_num}: 比较不同类型的值")

    except Exception as e:
        issues.append(f"断言{assertion_num}比较分析失败: {e}")

    return issues


def check_function_call_assertion(call_node: ast.Call, assertion_num: int) -> List[str]:
    """检查函数调用断言的逻辑"""
    issues = []

    try:
        if isinstance(call_node.func, ast.Name):
            func_name = call_node.func.id

            # 检查常见的断言函数
            if func_name in ['len', 'type', 'isinstance']:
                # 这些是合理的断言函数
                pass
            elif func_name in ['str', 'int', 'float']:
                issues.append(f"断言{assertion_num}: 类型转换断言，建议直接比较类型")
            else:
                # 检查函数调用是否有参数
                if not call_node.args:
                    issues.append(f"断言{assertion_num}: 函数调用缺少参数")

    except Exception as e:
        issues.append(f"断言{assertion_num}函数调用分析失败: {e}")

    return issues


def count_assertion_types(assertions: List[ast.Assert]) -> Dict[str, int]:
    """统计断言的类型"""
    types = {
        'simple': 0,
        'comparison': 0,
        'function_call': 0,
        'attribute_access': 0,
        'complex': 0
    }

    for assertion in assertions:
        try:
            if isinstance(assertion.test, ast.Name):
                types['simple'] += 1
            elif isinstance(assertion.test, ast.Compare):
                types['comparison'] += 1
            elif isinstance(assertion.test, ast.Call):
                types['function_call'] += 1
            elif isinstance(assertion.test, ast.Attribute):
                types['attribute_access'] += 1
            else:
                types['complex'] += 1
        except:
            types['complex'] += 1

    return types


def analyze_all_test_files():
    """分析所有测试文件的断言逻辑"""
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
        'test_game_state_consistency.py',
        'test_performance_scalability.py'
    ]

    all_results = []
    total_valid = 0
    total_assertions = 0

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            result = analyze_assertion_logic(file_path)
            all_results.append(result)
            total_assertions += result['assertions_found']

            if result['assertions_valid']:
                total_valid += 1
                status = "✅"
            else:
                status = "❌"

            print(f"{status} {result['file']}: {result['assertions_found']}个断言")

            if result['logic_issues']:
                print(f"   发现{len(result['logic_issues'])}个逻辑问题:")
                for issue in result['logic_issues'][:3]:  # 只显示前3个问题
                    print(f"   - {issue}")
                if len(result['logic_issues']) > 3:
                    print(f"   - ...还有{len(result['logic_issues']) - 3}个问题")

            # 显示断言类型统计
            if result['assertion_types']:
                type_info = ", ".join([f"{k}:{v}" for k, v in result['assertion_types'].items() if v > 0])
                if type_info:
                    print(f"   断言类型: {type_info}")
        else:
            print(f"❌ {test_file}: 文件不存在")

    print(f"\n📊 断言逻辑验证总结:")
    print(f"✅ 有效文件: {total_valid}/{len(test_files)}")
    print(f"📊 总断言数: {total_assertions}")

    if total_valid == len(test_files):
        print("🎉 所有测试文件的断言逻辑都正确！")
        return True
    else:
        print("⚠️  部分测试文件存在断言逻辑问题")
        return False


def check_assertion_coverage():
    """检查断言覆盖率"""
    print("\n🔍 检查断言覆盖情况:")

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
        'test_game_state_consistency.py',
        'test_performance_scalability.py'
    ]

    files_without_assertions = []
    files_with_few_assertions = []

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                assertion_count = content.count('assert ')
                test_function_count = content.count('def test_')

                if assertion_count == 0:
                    files_without_assertions.append(test_file)
                elif assertion_count < test_function_count:
                    files_with_few_assertions.append(f"{test_file}({assertion_count}/{test_function_count})")

            except Exception as e:
                print(f"❌ 分析{test_file}失败: {e}")

    if files_without_assertions:
        print(f"⚠️  无断言的文件: {', '.join(files_without_assertions)}")

    if files_with_few_assertions:
        print(f"⚠️  断言不足的文件: {', '.join(files_with_few_assertions)}")

    if not files_without_assertions and not files_with_few_assertions:
        print("✅ 所有测试文件都有足够的断言覆盖")

    return len(files_without_assertions) == 0 and len(files_with_few_assertions) == 0


if __name__ == "__main__":
    print("🔍 开始检查断言(assertion)逻辑是否正确")
    print("=" * 50)

    success1 = analyze_all_test_files()
    success2 = check_assertion_coverage()

    print("\n" + "=" * 50)
    if success1 and success2:
        print("🎯 所有断言逻辑验证完成！")
    else:
        print("⚠️  发现断言逻辑问题，需要修复")
