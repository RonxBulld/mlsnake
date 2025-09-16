"""
验证测试用例的输入数据是否合理
检查所有测试文件的输入参数和测试数据的一致性
"""

import os
import ast
import inspect
import importlib.util
from typing import Dict, List, Any
from snake_core import (
    snake_game_step,
    create_initial_state,
    get_new_direction,
    get_new_head_position,
    check_collision,
    generate_random_food,
    state_to_grid,
    grid_to_state
)


def analyze_test_file_input_validity(file_path: str) -> Dict[str, Any]:
    """分析测试文件的输入数据有效性"""
    results = {
        'file': os.path.basename(file_path),
        'functions_tested': [],
        'input_validity': True,
        'issues': [],
        'test_count': 0
    }

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 解析AST来查找测试函数
        tree = ast.parse(content)

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith('test_'):
                results['test_count'] += 1

                # 分析函数中的输入数据
                issues = analyze_function_inputs(node, content)
                if issues:
                    results['issues'].extend(issues)
                    results['input_validity'] = False

                # 确定测试的函数
                func_name = extract_tested_function(node)
                if func_name and func_name not in results['functions_tested']:
                    results['functions_tested'].append(func_name)

    except Exception as e:
        results['issues'].append(f"解析文件失败: {e}")
        results['input_validity'] = False

    return results


def analyze_function_inputs(func_node: ast.FunctionDef, content: str) -> List[str]:
    """分析函数中的输入数据"""
    issues = []

    # 查找硬编码的测试数据
    for node in ast.walk(func_node):
        if isinstance(node, ast.Dict):
            # 检查字典中的测试数据
            dict_issues = validate_dict_inputs(node, content)
            issues.extend(dict_issues)
        elif isinstance(node, ast.List):
            # 检查列表中的测试数据
            list_issues = validate_list_inputs(node, content)
            issues.extend(list_issues)
        elif isinstance(node, ast.Call):
            # 检查函数调用参数
            call_issues = validate_call_inputs(node, content)
            issues.extend(call_issues)

    return issues


def validate_dict_inputs(dict_node: ast.Dict, content: str) -> List[str]:
    """验证字典输入数据"""
    issues = []

    try:
        # 提取字典的键值对
        keys = []
        values = []

        for key_node in dict_node.keys:
            if hasattr(key_node, 's'):  # Python 3.8+
                keys.append(key_node.s)
            elif hasattr(key_node, 'value'):  # Python < 3.8
                keys.append(key_node.value)

        for value_node in dict_node.values:
            if isinstance(value_node, ast.Num):
                values.append(value_node.n)
            elif isinstance(value_node, ast.Str):
                values.append(value_node.s)
            elif isinstance(value_node, ast.List):
                # 递归验证嵌套列表
                nested_issues = validate_list_inputs(value_node, content)
                issues.extend([f"嵌套列表问题: {issue}" for issue in nested_issues])

        # 验证游戏状态字典的合理性
        if set(keys).issuperset({'width', 'height', 'steps', 'score'}):
            # 这是一个游戏状态字典
            state_issues = validate_game_state_dict(dict(zip(keys, values)))
            issues.extend(state_issues)

    except Exception as e:
        issues.append(f"字典验证失败: {e}")

    return issues


def validate_list_inputs(list_node: ast.List, content: str) -> List[str]:
    """验证列表输入数据"""
    issues = []

    try:
        elements = []
        for elem_node in list_node.elts:
            if isinstance(elem_node, ast.Tuple):
                # 这是坐标元组
                tuple_issues = validate_coordinate_tuple(elem_node)
                issues.extend(tuple_issues)
            elif isinstance(elem_node, ast.Num):
                elements.append(elem_node.n)
            elif isinstance(elem_node, ast.Str):
                elements.append(elem_node.s)

        # 验证蛇身坐标列表
        if len(elements) > 0 and all(isinstance(e, tuple) for e in elements if hasattr(e, '__iter__')):
            body_issues = validate_snake_body(elements)
            issues.extend(body_issues)

    except Exception as e:
        issues.append(f"列表验证失败: {e}")

    return issues


def validate_call_inputs(call_node: ast.Call, content: str) -> List[str]:
    """验证函数调用输入"""
    issues = []

    try:
        if isinstance(call_node.func, ast.Name):
            func_name = call_node.func.id

            # 验证特定函数的参数
            if func_name == 'snake_game_step':
                step_issues = validate_snake_game_step_args(call_node)
                issues.extend(step_issues)
            elif func_name in ['create_initial_state', 'state_to_grid']:
                size_issues = validate_size_args(call_node)
                issues.extend(size_issues)

    except Exception as e:
        issues.append(f"函数调用验证失败: {e}")

    return issues


def validate_game_state_dict(state_dict: Dict[str, Any]) -> List[str]:
    """验证游戏状态字典"""
    issues = []

    # 检查必需字段
    required_fields = ['width', 'height', 'steps', 'score', 'snake_body', 'snake_head', 'direction', 'food']
    for field in required_fields:
        if field not in state_dict:
            issues.append(f"缺少必需字段: {field}")

    # 验证尺寸
    if 'width' in state_dict and state_dict['width'] <= 0:
        issues.append(f"无效宽度: {state_dict['width']}")
    if 'height' in state_dict and state_dict['height'] <= 0:
        issues.append(f"无效高度: {state_dict['height']}")

    # 验证分数
    if 'score' in state_dict and state_dict['score'] < 0:
        issues.append(f"无效分数: {state_dict['score']}")

    # 验证步数
    if 'steps' in state_dict and state_dict['steps'] < 0:
        issues.append(f"无效步数: {state_dict['steps']}")

    return issues


def validate_coordinate_tuple(tuple_node: ast.Tuple) -> List[str]:
    """验证坐标元组"""
    issues = []

    try:
        if len(tuple_node.elts) != 2:
            issues.append("坐标必须是二元组")
            return issues

        x_node, y_node = tuple_node.elts

        # 检查是否为数字
        if not (isinstance(x_node, ast.Num) and isinstance(y_node, ast.Num)):
            issues.append("坐标值必须是数字")
        else:
            x, y = x_node.n, y_node.n
            if not (isinstance(x, int) and isinstance(y, int)):
                issues.append("坐标值必须是整数")

    except Exception as e:
        issues.append(f"坐标元组验证失败: {e}")

    return issues


def validate_snake_body(body_coords: List[tuple]) -> List[str]:
    """验证蛇身坐标列表"""
    issues = []

    if len(body_coords) == 0:
        return issues  # 空蛇身是有效的

    # 检查是否有重复坐标
    coord_set = set()
    for coord in body_coords:
        if coord in coord_set:
            issues.append(f"蛇身坐标重复: {coord}")
        coord_set.add(coord)

    # 检查坐标是否连续（可选检查）
    # 这里可以添加更复杂的蛇身有效性检查

    return issues


def validate_snake_game_step_args(call_node: ast.Call) -> List[str]:
    """验证snake_game_step的参数"""
    issues = []

    # 检查是否有action参数
    has_action = False
    for keyword in call_node.keywords:
        if keyword.arg == 'action':
            has_action = True
            if isinstance(keyword.value, ast.Str):
                valid_actions = ['left', 'right', 'straight']
                if keyword.value.s not in valid_actions:
                    issues.append(f"无效动作: {keyword.value.s}")
            break

    if not has_action:
        issues.append("snake_game_step调用缺少action参数")

    return issues


def validate_size_args(call_node: ast.Call) -> List[str]:
    """验证尺寸相关参数"""
    issues = []

    # 检查width和height参数
    for keyword in call_node.keywords:
        if keyword.arg in ['width', 'height']:
            if isinstance(keyword.value, ast.Num):
                if keyword.value.n <= 0:
                    issues.append(f"无效{keyword.arg}: {keyword.value.n}")
            else:
                issues.append(f"{keyword.arg}参数必须是数字")

    return issues


def extract_tested_function(func_node: ast.FunctionDef) -> str:
    """从测试函数中提取被测试的函数名"""
    # 简单的启发式方法：查找函数名中包含的关键字
    func_name = func_node.name.lower()

    if 'direction' in func_name:
        return 'get_new_direction'
    elif 'position' in func_name or 'head' in func_name:
        return 'get_new_head_position'
    elif 'collision' in func_name:
        return 'check_collision'
    elif 'food' in func_name:
        return 'generate_random_food'
    elif 'grid' in func_name or 'state' in func_name:
        return 'state_to_grid'  # 或其他状态相关函数
    elif 'game' in func_name or 'step' in func_name:
        return 'snake_game_step'

    return None


def test_all_test_files():
    """测试所有测试文件的输入数据有效性"""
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

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            result = validate_test_file_by_execution(file_path)
            all_results.append(result)

            if result['input_validity']:
                total_valid += 1
                status = "✅"
            else:
                status = "❌"

            print(f"{status} {result['file']}: {result['test_count']}个测试")

            if result['issues']:
                print(f"   发现{len(result['issues'])}个问题:")
                for issue in result['issues'][:3]:  # 只显示前3个问题
                    print(f"   - {issue}")
                if len(result['issues']) > 3:
                    print(f"   - ...还有{len(result['issues']) - 3}个问题")
        else:
            print(f"❌ {test_file}: 文件不存在")

    print(f"\n📊 输入数据验证总结:")
    print(f"✅ 有效文件: {total_valid}/{len(test_files)}")

    if total_valid == len(test_files):
        print("🎉 所有测试文件的输入数据都有效！")
        return True
    else:
        print("⚠️  部分测试文件存在输入数据问题")
        return False


def validate_test_file_by_execution(file_path: str) -> Dict[str, Any]:
    """通过执行测试文件来验证输入数据有效性"""
    results = {
        'file': os.path.basename(file_path),
        'input_validity': True,
        'issues': [],
        'test_count': 0
    }

    try:
        # 动态加载测试模块
        spec = importlib.util.spec_from_file_location("test_module", file_path)
        if spec is None or spec.loader is None:
            results['issues'].append("无法加载测试模块")
            results['input_validity'] = False
            return results

        test_module = importlib.util.module_from_spec(spec)

        # 查找测试函数
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # 简单的测试函数计数
        test_count = content.count('def test_')
        results['test_count'] = test_count

        # 检查是否有明显的语法错误或导入错误
        try:
            compile(content, file_path, 'exec')
        except SyntaxError as e:
            results['issues'].append(f"语法错误: {e}")
            results['input_validity'] = False
        except Exception as e:
            results['issues'].append(f"编译错误: {e}")
            results['input_validity'] = False

        # 检查基本的导入和依赖
        if 'from snake_core import' in content or 'import snake_core' in content:
            # 这是一个依赖snake_core的测试文件
            try:
                spec.loader.exec_module(test_module)
            except ImportError as e:
                results['issues'].append(f"导入错误: {e}")
                results['input_validity'] = False
            except Exception as e:
                results['issues'].append(f"模块执行错误: {e}")
                results['input_validity'] = False

        # 检查是否有不合理的硬编码值
        unreasonable_patterns = [
            'width.*=.*-1',  # 负宽度
            'height.*=.*-1', # 负高度
            'score.*=.*-999', # 负分
            'steps.*=.*-100'  # 负步数
        ]

        for pattern in unreasonable_patterns:
            if pattern in content:
                results['issues'].append(f"发现不合理的值: {pattern}")
                results['input_validity'] = False

    except Exception as e:
        results['issues'].append(f"验证过程错误: {e}")
        results['input_validity'] = False

    return results


if __name__ == "__main__":
    print("🔍 开始验证测试用例的输入数据合理性")
    print("=" * 50)

    success = test_all_test_files()

    print("\n" + "=" * 50)
    if success:
        print("🎯 所有测试用例的输入数据验证完成！")
    else:
        print("⚠️  发现输入数据问题，需要修复")
