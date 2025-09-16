# 测试目录结构

## 目录说明

### 测试用例 (根目录)
包含所有真正的测试用例文件，这些文件包含实际的断言和测试逻辑：

- `test_*.py` - 真正的单元测试和集成测试用例

### 分析工具 (analysis_tools/)
包含分析和检查工具，这些不是真正的测试用例，而是用于分析测试质量和覆盖率的工具：

- `analysis_coverage.py` - 代码覆盖率分析
- `analysis_data_consistency.py` - 测试数据一致性检查
- `analysis_exceptions.py` - 异常覆盖分析
- `analysis_independence.py` - 测试独立性分析
- `analysis_input_validity.py` - 输入数据有效性分析

## 使用说明

### 运行测试用例
```bash
# 运行所有测试用例
python -m pytest tests/ -v

# 运行单个测试文件
python tests/test_snake.py
```

### 使用分析工具
```bash
# 运行代码覆盖率分析
python tests/analysis_tools/analysis_coverage.py

# 检查测试数据一致性
python tests/analysis_tools/analysis_data_consistency.py
```

## 命名规范

- 测试用例文件：`test_*.py`
- 分析工具文件：`analysis_*.py`
- 测试函数：`test_*()` 或 `def test_*()`
- 分析函数：`analyze_*()` 或 `check_*()`
