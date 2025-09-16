"""
检查测试数据的一致性和准确性
验证测试数据是否准确和一致
"""

import os
import re


def check_test_data_consistency():
    """检查测试数据的一致性"""
    print("=== 测试数据一致性检查 ===")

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

    consistency_issues = []
    data_patterns = []

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 检查常见的数据不一致问题
                issues = check_file_data_consistency(content, test_file)
                consistency_issues.extend(issues)

                # 收集数据模式用于交叉验证
                patterns = extract_data_patterns(content, test_file)
                data_patterns.extend(patterns)

            except Exception as e:
                consistency_issues.append(f"{test_file}: 读取失败 {e}")

    # 分析交叉数据一致性
    cross_issues = check_cross_file_consistency(data_patterns)
    consistency_issues.extend(cross_issues)

    if consistency_issues:
        print(f"发现 {len(consistency_issues)} 个数据一致性问题:")
        for issue in consistency_issues[:5]:  # 只显示前5个
            print(f"  - {issue}")
        if len(consistency_issues) > 5:
            print(f"  ... 还有 {len(consistency_issues) - 5} 个问题")
        return False
    else:
        print("SUCCESS: 所有测试数据一致性良好")
        return True


def check_file_data_consistency(content: str, filename: str) -> list:
    """检查单个文件的数据一致性"""
    issues = []

    # 检查重复的测试数据定义
    lines = content.split('\n')
    variable_definitions = {}

    for i, line in enumerate(lines):
        # 查找变量定义
        var_match = re.match(r'(\w+)\s*=\s*(.+)', line.strip())
        if var_match:
            var_name, var_value = var_match.groups()
            if var_name in variable_definitions:
                issues.append(f"{filename}:{i+1}: 变量 '{var_name}' 重复定义")
            else:
                variable_definitions[var_name] = var_value

    # 检查魔法数字
    magic_numbers = re.findall(r'\b\d{2,}\b', content)
    magic_numbers = [num for num in magic_numbers if num not in ['10', '20', '30', '100']]

    if magic_numbers:
        unique_magic = list(set(magic_numbers))
        if len(unique_magic) > 3:  # 如果有太多魔法数字
            issues.append(f"{filename}: 发现 {len(unique_magic)} 个魔法数字")

    # 检查不一致的命名约定
    # 这里可以添加更多的命名一致性检查

    return issues


def extract_data_patterns(content: str, filename: str) -> list:
    """提取数据模式用于交叉验证"""
    patterns = []

    # 提取坐标模式
    coords = re.findall(r'\(\d+\s*,\s*\d+\)', content)
    for coord in coords:
        patterns.append({
            'type': 'coordinate',
            'value': coord,
            'file': filename
        })

    # 提取尺寸模式
    sizes = re.findall(r'width.*=\s*\d+|height.*=\s*\d+', content)
    for size in sizes:
        patterns.append({
            'type': 'size',
            'value': size,
            'file': filename
        })

    return patterns


def check_cross_file_consistency(patterns: list) -> list:
    """检查跨文件的数据一致性"""
    issues = []

    # 按类型分组模式
    pattern_groups = {}
    for pattern in patterns:
        pattern_type = pattern['type']
        if pattern_type not in pattern_groups:
            pattern_groups[pattern_type] = []
        pattern_groups[pattern_type].append(pattern)

    # 检查坐标一致性
    if 'coordinate' in pattern_groups:
        coord_patterns = pattern_groups['coordinate']
        coord_values = [p['value'] for p in coord_patterns]

        # 检查是否有冲突的坐标定义
        if len(set(coord_values)) < len(coord_values):
            issues.append("发现重复的坐标定义")

    # 检查尺寸一致性
    if 'size' in pattern_groups:
        size_patterns = pattern_groups['size']

        # 检查是否有冲突的尺寸定义
        size_values = {}
        for pattern in size_patterns:
            size_match = re.search(r'(\w+).*=\s*(\d+)', pattern['value'])
            if size_match:
                var_name, var_value = size_match.groups()
                if var_name in size_values and size_values[var_name] != var_value:
                    issues.append(f"变量 '{var_name}' 在不同文件中有不同值")

    return issues


def verify_test_data_accuracy():
    """验证测试数据的准确性"""
    print("\n=== 测试数据准确性验证 ===")

    # 这里可以添加更具体的准确性检查
    # 例如：验证坐标是否在有效范围内，尺寸是否合理等

    accuracy_issues = []

    # 检查一些基本的准确性问题
    test_files = [
        'test_collision_scenarios.py',
        'test_position_calculations.py',
        'test_boundary_conditions.py'
    ]

    for test_file in test_files:
        file_path = f'/home/rexfield/mlsnake/tests/{test_file}'
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 检查坐标准确性
                coord_issues = check_coordinate_accuracy(content, test_file)
                accuracy_issues.extend(coord_issues)

            except Exception as e:
                accuracy_issues.append(f"{test_file}: 准确性检查失败 {e}")

    if accuracy_issues:
        print(f"发现 {len(accuracy_issues)} 个数据准确性问题")
        for issue in accuracy_issues[:3]:
            print(f"  - {issue}")
        return False
    else:
        print("SUCCESS: 所有测试数据准确性良好")
        return True


def check_coordinate_accuracy(content: str, filename: str) -> list:
    """检查坐标数据的准确性"""
    issues = []

    # 查找所有坐标
    coords = re.findall(r'\((\d+)\s*,\s*(\d+)\)', content)

    for coord in coords:
        x, y = int(coord[0]), int(coord[1])

        # 检查坐标是否在合理范围内
        if x > 100 or y > 100:
            issues.append(f"{filename}: 坐标 ({x}, {y}) 过大")
        elif x < 0 or y < 0:
            issues.append(f"{filename}: 坐标 ({x}, {y}) 为负数")

    return issues


if __name__ == "__main__":
    print("开始检查测试数据的一致性和准确性")
    print("=" * 40)

    success1 = check_test_data_consistency()
    success2 = verify_test_data_accuracy()

    print("\n" + "=" * 40)
    if success1 and success2:
        print("测试数据一致性和准确性检查完成")
    else:
        print("测试数据存在一致性或准确性问题")
