# 测试运行指南

## 快速开始

### 一次性运行所有测试

```bash
# 在项目根目录下运行
python3 run_all_tests.py
```

### 运行单个测试文件

```bash
# 直接运行特定的测试文件
python3 tests/test_snake.py
python3 tests/test_food_mechanism.py
# 等等...
```

## 测试概述

项目包含 **24 个测试文件**，涵盖以下测试类别：

### 核心功能测试
- `test_snake.py` - 基本贪吃蛇游戏逻辑
- `test_food_mechanism.py` - 食物生成和消耗机制
- `test_collision_scenarios.py` - 碰撞检测（墙壁、自身）
- `test_direction_logic.py` - 方向转换逻辑
- `test_position_calculations.py` - 坐标计算

### 边界和错误处理
- `test_boundary_conditions.py` - 边界条件测试
- `test_boundary_values.py` - 边界值分析
- `test_error_handling.py` - 错误处理和异常
- `test_input_validation.py` - 输入验证

### 数据和类型
- `test_data_types.py` - 数据类型检查
- `test_data_consistency.py` - 数据一致性
- `test_state_conversion.py` - 状态转换（字典↔网格）
- `test_grid.py` - 二维数组操作

### 高级特性
- `test_scoring_system.py` - 积分系统
- `test_starvation_logic.py` - 饥饿机制
- `test_random_food_generation.py` - 随机食物生成
- `test_performance.py` - 性能测试
- `test_performance_scalability.py` - 性能扩展性

### 测试质量保证
- `test_assertion_logic.py` - 断言逻辑检查
- `test_coverage_analysis.py` - 测试覆盖率分析
- `test_exception_coverage.py` - 异常情况覆盖
- `test_independence.py` - 测试独立性
- `test_input_validity.py` - 输入数据有效性
- `test_game_state_consistency.py` - 游戏状态一致性

## 测试结果

运行 `run_all_tests.py` 后，您将看到：

```
🐍 贪吃蛇游戏测试运行器
============================================================
发现 24 个测试文件:
  - test_assertion_logic.py
  - test_boundary_conditions.py
  - ...

============================================================
运行测试: test_snake.py
============================================================
[测试输出...]

✅ 测试 test_snake.py 完成

[...更多测试输出...]

============================================================
测试总结:
  总计: 24 个测试
  通过: 24 个
  失败: 0 个
🎉 所有测试都通过了!
```

## 故障排除

### ModuleNotFoundError
如果遇到模块导入错误，请确保：
1. 在项目根目录运行测试
2. 所有依赖都已安装：`pip install -r requirements.txt`

### 语法错误
如果某个测试文件有语法错误，`run_all_tests.py` 会报告失败并显示具体错误信息。

### 性能问题
测试运行时间通常在几秒到几十秒之间，具体取决于系统性能。

## 开发说明

### 添加新测试
1. 在 `tests/` 目录下创建新的测试文件
2. 遵循命名约定：`test_*.py`
3. 确保文件包含 `if __name__ == "__main__":` 块
4. `run_all_tests.py` 会自动发现并运行新测试

### 测试框架
当前测试使用简单的 Python 脚本，不依赖外部测试框架。您可以根据需要集成 pytest、unittest 等框架。
