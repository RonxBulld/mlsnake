# DQN算法集成测试

此文档介绍DQN算法的集成测试文件。

## 测试文件

### `test_new_algorithms.py`
完整的DQN算法集成测试脚本，验证：
- ✅ DQN代理导入和实例化
- ✅ 高级训练管理器功能
- ✅ 训练脚本执行
- ✅ 配置系统正确性
- ✅ 帮助信息完整性

#### 运行方法
```bash
cd /home/rexfield/mlsnake
python tests/test_new_algorithms.py
```

### `simple_test.py`
简化的集成测试，验证：
- ✅ 训练管理器创建
- ✅ 基本功能正常
- ✅ 配置参数正确

#### 运行方法
```bash
cd /home/rexfield/mlsnake
python tests/simple_test.py
```

### `minimal_test.py`
最小化测试，只验证：
- ✅ 导入功能
- ✅ 配置系统
- ✅ 基本兼容性

#### 运行方法
```bash
cd /home/rexfield/mlsnake
python tests/minimal_test.py
```

## 测试覆盖

### DQN算法测试
- DQN代理实例化
- CNN网络架构
- 经验回放机制
- ε-贪婪策略
- Double DQN和Dueling Networks

### 训练管理器测试
- 高级训练管理器功能
- 训练循环执行
- 模型保存和加载
- 性能监控

### 兼容性测试
- 向后兼容性
- 配置系统完整性
- 帮助信息正确性

## 故障排除

如果测试失败，请检查：

1. **导入错误**：
   ```bash
   python -c "from ai_agent.advanced_training_manager import AdvancedTrainingManager"
   ```

2. **配置错误**：
   ```bash
   python -c "from configs.training_configs import get_config; print(get_config('quick_train'))"
   ```

3. **依赖问题**：
   ```bash
   pip install -r requirements.txt
   ```

## 快速验证

运行最小化测试验证基本功能：
```bash
python tests/minimal_test.py
```

如果成功，说明新算法集成正常工作。
