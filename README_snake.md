# 贪吃蛇游戏核心函数

这是一个纯函数实现的贪吃蛇游戏核心逻辑，支持字典和二维数组两种状态表示，专门为机器学习训练设计。

## 核心函数：`snake_game_step`

### 函数签名
```python
def snake_game_step(
    grid: np.ndarray,
    direction: str,
    action: str,
    steps: int = 0,
    score: int = 0,
    last_food_steps: int = 0,
    max_starvation_steps: int = 100,
    return_grid: bool = True
) -> Tuple[np.ndarray, bool, Optional[str]]:
```

### 输入参数

| 参数 | 类型 | 说明 |
|------|------|------|
| `grid` | `np.ndarray` | 二维数组游戏状态，形状为 (height, width)，使用GameState枚举值编码 |
| `direction` | `str` | 当前朝向：'up', 'down', 'left', 'right' |
| `action` | `str` | 动作：'left'（左转）, 'right'（右转）, 'straight'（直行） |
| `steps` | `int` | 当前步数（可选，默认0） |
| `score` | `int` | 当前得分（可选，默认0） |
| `last_food_steps` | `int` | 距离上次吃到食物的步数（可选，默认0） |
| `max_starvation_steps` | `int` | 最大允许未进食步数（可选，默认100） |
| `return_grid` | `bool` | 必须为True，返回二维数组状态（可选，默认True） |

### 返回值

函数返回一个元组 `(new_grid, game_over, reason)`：

- **`new_grid`**: 新的二维数组游戏状态，形状为 (height, width)，使用GameState枚举值编码
- **`game_over`**: 布尔值，表示游戏是否结束
- **`reason`**: 字符串，游戏结束原因：
  - `'hit_wall'`: 撞墙
  - `'hit_self'`: 撞到蛇身
  - `'starvation'`: 长时间未进食
  - `None`: 游戏继续

函数统一返回二维数组格式状态，形状为 `(height, width)`，使用GameState枚举值编码。

### 二维数组状态表示

函数支持返回定长的二维数组状态，非常适合神经网络输入：

```python
# 返回二维数组状态
grid_state, game_over, reason = snake_game_step(**state, action='right', return_grid=True)

# 网格编码规则：
# GameState.EMPTY.value (0): 空地
# GameState.SNAKE_BODY.value (1): 蛇身
# GameState.SNAKE_HEAD.value (2): 蛇头
# GameState.FOOD.value (3): 食物
```

二维数组格式的优势：
- **定长格式**: 形状固定为 `(height, width)`，适合神经网络输入
- **编码简单**: 每个元素都是整数，便于处理
- **内存效率**: 相比字典格式更加紧凑
- **GPU友好**: 可以直接转换为张量进行计算

#### 状态转换函数

- **`state_to_grid(width, height, snake_body, snake_head, food)`**: 将字典状态转换为二维数组
- **`grid_to_state(grid)`**: 将二维数组转换为字典状态（用于调试）

### 坐标系说明

- 坐标原点 (0,0) 在左上角
- x 轴向右增加
- y 轴向下增加
- 游戏区域范围：x ∈ [0, width-1], y ∈ [0, height-1]

## 使用示例

### 基本使用

```python
from snake_core import snake_game_step, create_initial_state

# 创建初始游戏状态
state = create_initial_state(width=20, height=20)

# 执行游戏步骤
new_state, game_over, reason = snake_game_step(**state, action='right')

if game_over:
    print(f"游戏结束！原因：{reason}")
else:
    print(f"继续游戏，得分：{new_state['score']}")
```

### 二维数组模式使用

```python
import numpy as np
from snake_core import snake_game_step, create_initial_state, state_to_grid

# 创建初始网格状态
grid_state = create_initial_state(width=10, height=10, return_grid=True)
print(f"网格形状: {grid_state.shape}")
print(f"网格状态:\n{grid_state}")

# 执行游戏步骤（返回网格）
new_grid, game_over, reason = snake_game_step(
    width=10, height=10, steps=0, score=0,
    snake_body=[], snake_head=(5, 5), direction='right',
    food=(3, 3), action='right', return_grid=True
)

if game_over:
    print(f"游戏结束！原因：{reason}")
else:
    print(f"新的网格状态:\n{new_grid}")
```

### 混合模式使用

```python
from snake_core import create_initial_state, snake_game_step, state_to_grid, grid_to_state

# 从字典状态开始
state = create_initial_state(width=8, height=8, return_grid=False)
print("初始字典状态:", state)

# 执行一步，返回字典状态
new_state, game_over, reason = snake_game_step(**state, action='straight', return_grid=False)
print("新字典状态:", new_state)

# 转换为网格用于神经网络输入
grid = state_to_grid(new_state['width'], new_state['height'],
                     new_state['snake_body'], new_state['snake_head'], new_state['food'])
print(f"网格形状: {grid.shape}")

# 从网格转换回字典状态
snake_body, snake_head, food = grid_to_state(grid)
print(f"转换回的蛇头位置: {snake_head}")
```

### 与机器学习集成

#### 使用字典状态

```python
import torch
import torch.nn as nn

class SnakeAgent(nn.Module):
    def __init__(self, state_size):
        super().__init__()
        # 定义神经网络层
        self.fc1 = nn.Linear(state_size, 128)
        self.fc2 = nn.Linear(128, 3)  # 3个动作：左转、右转、直行

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        return self.fc2(x)

# 训练循环
agent = SnakeAgent(state_size=10)  # 假设状态被编码为10维向量
optimizer = torch.optim.Adam(agent.parameters())

for episode in range(1000):
    state = create_initial_state()

    while True:
        # 将状态转换为张量
        state_tensor = state_to_tensor(state)

        # 获取动作
        action_logits = agent(state_tensor)
        action = select_action(action_logits)  # 选择动作的函数

        # 执行动作
        new_state, game_over, reason = snake_game_step(**state, action=action)

        # 计算奖励
        reward = calculate_reward(state, new_state, game_over, reason)

        # 训练网络...
        # (省略训练代码)

        if game_over:
            break

        state = new_state
```

#### 使用二维数组状态（推荐）

```python
import torch
import torch.nn as nn

class SnakeAgent(nn.Module):
    def __init__(self, width, height):
        super().__init__()
        # 卷积神经网络，适合处理网格输入
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * width * height, 128)
        self.fc2 = nn.Linear(128, 3)  # 3个动作：左转、右转、直行

    def forward(self, grid):
        # grid shape: (batch_size, 1, height, width)
        x = torch.relu(self.conv1(grid))
        x = torch.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 训练循环
width, height = 10, 10
agent = SnakeAgent(width, height)
optimizer = torch.optim.Adam(agent.parameters())

for episode in range(1000):
    # 创建网格状态
    grid_state = create_initial_state(width, height, return_grid=True)

    while True:
        # 转换为张量 (batch_size=1, channels=1, height, width)
        grid_tensor = torch.FloatTensor(grid_state).unsqueeze(0).unsqueeze(0)

        # 获取动作
        action_logits = agent(grid_tensor)
        action = select_action(action_logits)  # 选择动作的函数

        # 执行动作（返回网格状态）
        new_grid, game_over, reason = snake_game_step(
            width=width, height=height, steps=0, score=0,
            snake_body=[], snake_head=(5, 5), direction='right',
            food=(3, 3), action=action, return_grid=True
        )

        # 计算奖励
        reward = calculate_reward(grid_state, new_grid, game_over, reason)

        # 训练网络...
        # (省略训练代码)

        if game_over:
            break

        grid_state = new_grid
```

## 辅助函数

### `create_initial_state(width=20, height=20, return_grid=False)`

创建初始游戏状态。

- `return_grid=False`: 返回字典格式状态
- `return_grid=True`: 返回二维数组格式状态

### `generate_random_food(width, height, snake_body, snake_head)`

生成随机食物位置，避免与蛇身重叠。

### `get_new_direction(current_direction, action)`

根据当前朝向和动作计算新的朝向。

### `get_new_head_position(head, direction)`

根据当前蛇头位置和朝向计算新的蛇头位置。

### `check_collision(head, body, width, height)`

检查蛇头是否发生碰撞。

### `state_to_grid(width, height, snake_body, snake_head, food)`

将字典状态转换为二维数组格式：

- `GameState.EMPTY.value (0)`: 空地
- `GameState.SNAKE_BODY.value (1)`: 蛇身
- `GameState.SNAKE_HEAD.value (2)`: 蛇头
- `GameState.FOOD.value (3)`: 食物

### `grid_to_state(grid)`

将二维数组格式转换为字典状态（用于调试和状态分析）。

## 错误处理和参数验证

所有函数都包含详细的参数验证和错误处理：

### 输入验证类型

- **类型检查**: 验证所有参数的类型是否正确
- **值范围检查**: 验证数值参数是否在有效范围内
- **格式检查**: 验证坐标、列表等复合数据结构的格式

### 异常类型

- **`TypeError`**: 参数类型不正确时抛出
- **`ValueError`**: 参数值无效时抛出

### 验证示例

```python
# 正确的调用
new_state, game_over, reason = snake_game_step(
    width=10, height=10, steps=0, score=0,
    snake_body=[], snake_head=(5, 5), direction='right',
    food=(3, 3), action='straight'
)

# 会抛出 ValueError: 无效的width
new_state, game_over, reason = snake_game_step(
    width=-1, height=10, steps=0, score=0,
    snake_body=[], snake_head=(5, 5), direction='right',
    food=(3, 3), action='straight'
)

# 会抛出 TypeError: direction必须是字符串
new_state, game_over, reason = snake_game_step(
    width=10, height=10, steps=0, score=0,
    snake_body=[], snake_head=(5, 5), direction=123,  # 应该是字符串
    food=(3, 3), action='straight'
)
```

### 常量定义

```python
# 状态编码枚举类
class GameState(Enum):
    """游戏网格中各个位置的状态枚举"""
    EMPTY = 0      # 空地
    SNAKE_BODY = 1 # 蛇身
    SNAKE_HEAD = 2 # 蛇头
    FOOD = 3       # 食物

# 方向常量
DIRECTIONS = ['up', 'right', 'down', 'left']
VALID_DIRECTIONS = ['up', 'down', 'left', 'right']
VALID_ACTIONS = ['left', 'right', 'straight']

# 默认参数值
DEFAULT_MAX_STARVATION_STEPS = 100
DEFAULT_LAST_FOOD_STEPS = 0
DEFAULT_RETURN_GRID = False
```

### 常量使用说明

- **状态编码**: 使用枚举类(GameState)定义，避免魔法数字，提高代码可读性
- **方向定义**: 定义了蛇的移动方向和有效的动作
- **默认参数**: 提供合理的默认值，避免硬编码

## 游戏规则

1. **移动**: 蛇每步向当前朝向移动一格
2. **转向**: 可以选择左转、右转或直行
3. **吃食物**: 当蛇头到达食物位置时，得分+1，蛇身增长
4. **碰撞检测**:
   - 撞墙：游戏结束
   - 撞到蛇身：游戏结束
5. **饥饿机制**: 如果长时间（默认100步）未吃到食物，游戏结束

## 设计特点

- **纯函数**: 无副作用，输入确定输出就确定，保证可重现性
- **状态完整**: 所有状态信息都包含在函数参数中，无隐藏状态
- **类型安全**: 完整的类型注解和运行时类型检查，提高代码可靠性和可读性
- **参数验证**: 详细的参数验证和错误处理，提供清晰的错误信息
- **机器学习友好**: 支持字典和二维数组两种状态表示，适合不同的ML框架
- **测试完备**: 包含全面的测试套件，覆盖各种边界条件和异常情况
- **性能优化**: 二维数组格式适合GPU计算，内存效率高
- **可扩展**: 模块化设计，可以轻松添加新功能或修改游戏规则

## 测试

项目包含全面的测试套件，覆盖各种功能和边界情况。

### 运行所有测试

```bash
# 运行所有测试（推荐）
python run_all_tests.py

# 或者直接运行单个测试文件
python tests/test_snake.py
python tests/test_grid.py
```

### 测试文件说明

| 测试文件 | 说明 |
|---------|------|
| `test_snake.py` | 核心游戏逻辑测试 |
| `test_grid.py` | 二维数组功能测试 |
| `test_input_validation.py` | 参数验证测试 |
| `test_collision_scenarios.py` | 碰撞检测测试 |
| `test_food_mechanism.py` | 食物机制测试 |
| `test_starvation_logic.py` | 饥饿机制测试 |
| `test_direction_logic.py` | 方向变化测试 |
| `test_boundary_conditions.py` | 边界条件测试 |
| `test_performance.py` | 性能测试 |

### 测试覆盖的场景

- ✅ 基本移动（直行、转向）
- ✅ 撞墙检测
- ✅ 自撞检测
- ✅ 吃食物机制
- ✅ 长时间未进食
- ✅ 方向变化逻辑
- ✅ 参数验证和错误处理
- ✅ 二维数组转换
- ✅ 边界条件处理
- ✅ 性能和稳定性测试
