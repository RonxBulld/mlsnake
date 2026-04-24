# Track 2 Plan — Flood-fill Reachability Observation Channel

> 状态：启动（设计阶段）  ·  生成日期：2026-04-24  ·  上游规划：`/home/gpuserver/.claude/plans/binary-gathering-cupcake.md` §4 Track 2

## 0. 结论先行

- **假设**：给观测增加 1 个"可达性 / flood-fill"通道，能让 agent 更早识别"即将把自己围死"的局面，从而降低 eval_std_foods（当前 mainline 500K 跑出的 std 平均 ≈ 5-6，未过 4.50 稳定性门槛）。
- **实施方式（推荐）**：在 `TensorSnakeEnv` 内做 GPU 向量化的迭代 dilation（方案 B），每 step 约 0.5ms 额外开销。新增通道通过配置开关 `use_reachability_channel: bool = False` 启用；关闭时行为与现在完全一致。
- **时间盒**：Phase 2.1 接口改造 + 单元测试（1-2 天）；Phase 2.2 A/B 训练（3 seeds × 2 配置 × 500K）约 20-30 min × 6 = 2-3 小时 GPU 时间；Phase 2.3 Go/No-Go 决策 → 锁定新 mainline 或回滚。

## 1. 背景与动机

- `docs/experiment_registry.md` 显示当前 mainline 在 500K 步稳定到 `foods avg 25-28`，但 `eval_std_foods ≈ 5-6`（阈值 ≤ 4.50）——bottom decile 仍在崩盘。
- `project_gpu_training.md` memory 指出死亡模式主要是"空间自围困"（body ~17 / 144 格）。
- 当前观测仅 4 通道：empty / body-gradient / head / food。没有任何"未来可达区域"信号；agent 必须从 history (frame_stack=4) 内隐式学会。
- Track 1.1 的 `stage14_b1_v3_coord_channels` 尝试过 coord-channels（xy 绝对坐标通道），结果比 mainline 差（foods=6.9 / std=4.89 / starv=68%），已归档。Flood-fill 与坐标本质不同：它是"动作后果的预测"，不是"位置先验"。

## 2. 硬约束回顾

- `AGENTS.md:9`: 观测接口 `(4 * frame_stack, H, W) uint8` 除非"显式变更"。本 Track 就是那个显式变更点，需要：
  - 开关默认 **False**，即 4 通道 mainline 不变；
  - 开启后形状变为 `(5 * frame_stack, H, W)`，旧 checkpoint 不兼容 → 需要在 eval / load_checkpoint 路径做版本校验。
- `AGENTS.md:8`: `mlsnake/core/` 保持无副作用、纯游戏逻辑。flood-fill 计算必须放在 `env/` 或新文件，不进 `core/`。
- 单文件 ≤ 500 行、注释率 ≥ 15%。
- `pytest -q` 和 `pytest -m baseline` 必须继续通过；Track 2 的回归门槛对 5-channel 新 mainline 另行校准。

## 3. 现状：4 通道如何被构造

| 文件 | 关键行 | 内容 |
|---|---|---|
| `mlsnake/core/grid_codec.py:12` | `state_to_grid()` | CPU 参考实现，返回 `(4, H, W)` float32 |
| `mlsnake/env/tensor_snake_env.py:100` | `observation_space` | `Box(..., shape=(4 * frame_stack, H, W), uint8)` |
| `mlsnake/env/tensor_snake_env.py:125` | `frame_buffer` | shape `(num_envs, 4 * frame_stack, H, W)` |
| `mlsnake/env/tensor_snake_env.py:408` | `_get_observations()` | 每步产生 `(N, 4, H, W)` uint8，通道：empty / body / head / food |
| `mlsnake/env/tensor_snake_env.py:446` | `_append_frames()` | 滑窗推入，显式 `[:-4]` / `[-4:]` 切片 |

修改点集中在 `tensor_snake_env.py`；`core/grid_codec.py` 只在 CPU 兼容路径用，可先不改。

## 4. 实施方案对比

### 方案 A：CPU per-env flood-fill
- 每步对每个 env 拷贝 grid 到 CPU → Python BFS → 回拷 GPU。
- **得分**：正确性 10 / 性能 3 / 复杂度 10 / **加权 5.5**
- 风险：每步 256 次 CPU-GPU sync + Python loop，性能杀手；`PLAN.md` 历史教训清楚指出 CPU sync 是之前的主要瓶颈。

### 方案 B：GPU 向量化迭代 dilation（推荐 ✅）
```python
# 单次 step 内，对 (N, H, W) 布尔 mask 做 ~14 次 3x3 dilation + obstacle mask
reach = torch.zeros_like(self.grid, dtype=torch.bool)
reach[batch_idx, head_y, head_x] = True
obstacles = (self.grid > 0) & (self.grid < lengths_i32.view(-1,1,1))  # body cells
for _ in range(max_iters):
    shifted = reach
    shifted = shifted | torch.roll(reach, 1, -1) | torch.roll(reach, -1, -1) \
                      | torch.roll(reach, 1, -2) | torch.roll(reach, -1, -2)
    shifted = shifted & ~obstacles
    if torch.equal(shifted, reach):  # 提前停止
        break
    reach = shifted
```
- 每步约 0.5ms（14 次 dilation × 3x3 邻域 × 256 envs）。
- 需要正确处理墙边界（`torch.roll` 会 wrap-around）；最简做法是先在 grid 边缘加墙保护带，或改用 F.pad + 切片的手写 shift。
- **得分**：正确性 9 / 性能 9 / 复杂度 7 / **加权 8.5**

### 方案 C：GPU sparse adjacency 矩阵乘
- 预构造 H*W × H*W 的稀疏邻接矩阵，reach = iterated `matmul`。
- 12x12 格子 → 144 × 144 矩阵，batch 256 → 显存与矩阵乘 overhead 都偏大。
- **得分**：正确性 10 / 性能 6 / 复杂度 3 / **加权 6.0**

**推荐 B**。Phase 2.1 实装 B，Phase 2.2 做 A/B。若性能 overhead > 5%，再考虑降级到 B 的变体（跳帧计算：每 4 步才更新一次，缓存在 frame_buffer 的剩余 3 帧上）。

## 5. Phase 拆分

| Phase | 交付物 | 验收 | 预估 |
|---|---|---|---|
| **2.1.1** 新增 `mlsnake/env/reachability.py`：单函数 `batched_reachability(grid, heads, lengths) -> bool[N,H,W]` | 新文件 ≤ 100 行 + `tests/env/test_reachability.py` 5-10 cases 覆盖 wall 阻挡、回形结构、孤岛、全封死 | `pytest tests/env/test_reachability.py` 全过 | 0.5 天 |
| **2.1.2** 改 `TensorSnakeEnv`：加 `use_reachability_channel` 参数、动态 channel count、调用 reachability、修改 `_append_frames` 切片 | `obs_shape` 根据开关变 4 或 5；`pytest tests/env -q` 全过；`use_reachability_channel=False` 路径与现在 byte-for-byte 一致 | `pytest -q` + 开关测试 | 0.5 天 |
| **2.1.3** 改 `mlsnake/config/schema.py` 新增字段；改 `load_config` 校验逻辑 | 默认 False；stage17 config 可显式设 True | `pytest tests/config -q` 全过 | 0.2 天 |
| **2.1.4** 新增 `configs/experiments/stage17_m0_reach_seed{1,2,3}_500k.yaml` | 3 个 config 以 stage16_c0 为基础，仅 `use_reachability_channel: True` | load_config 不报错 | 0.1 天 |
| **2.1.5** 回归验证 | `pytest -q` 346 通过 + `pytest -m baseline` 通过（无倒退）| | 0.1 天 |
| **2.2.1** 用 sweep 驱动跑 stage16_c0 × 3 seeds + stage17_m0_reach × 3 seeds（共 6 runs）| sweep 报告产出 comparison.md | `python -m mlsnake sweep configs/experiments/stage1[67]*_seed{1,2,3}_500k.yaml` 完成 | 2-3 小时 GPU |
| **2.2.2** 用 `compare.py` 对比结果，分析 `eval_std_foods`、`starvation_ratio`、`eval_avg_foods` | `docs/track2_results.md` 记录结论 | | 0.5 天 |
| **2.3.1** Go/No-Go：若 stage17 在 ≥ 2 seeds 上 `eval_avg_foods` 提升 ≥ 20% 且 `eval_std_foods` 不恶化 → 锁定为新 mainline；否则写入 `docs/negative_results.md` 并回滚 | 决策文档 | | 0.2 天 |
| **2.4.1**（可选）Pass 后做 5M step 长训单 seed | 若 avg foods ≥ 20 提前到 1M step → Track 2 成功 | | ~10 小时 GPU |

## 6. 风险与护栏

| 风险 | 缓解 |
|---|---|
| `torch.roll` wrap-around 污染 flood-fill 结果 | `batched_reachability` 的第一行：`obstacles |= wall_grid` 或先用 F.pad 替代 roll；单元测试显式覆盖 |
| 5 通道 obs 下 load_checkpoint 旧 4 通道权重 crash | 在 agent factory 加 shape 校验，不兼容就清晰报错而不是乱加载 |
| stage17 A/B 走了 2 小时但 Go/No-Go 结论是"不提升"——研究惯性接着改 recurrent / 蒸馏 | 本 Track 的 Go/No-Go 是硬性：不通过就把结论写入 `docs/negative_results.md` 并回滚到 4 通道 mainline；不开启新实验方向 |
| flood-fill 对 bottom decile 有帮助但对 mean 中性——过门槛但可读性下降 | 把"mainline 采纳"标准写入 §7；只看 mean 不看 std 是 Track 2 未通过（std 是这次的核心目标）|

## 7. Go/No-Go 硬性判据（Phase 2.3.1）

**通过**（所有条件）：
1. 在 3 个 seeds 上，中位数 `eval_avg_foods` 不低于 stage16_c0 同 seed 均值的 95%；
2. `eval_std_foods` 中位数 ≤ 4.50（过稳定性门槛）；
3. `starvation_ratio` 中位数 ≤ 10%；
4. 训练吞吐不低于 stage16_c0 的 90%（防止 flood-fill 带来的 wall-clock 损失）。

**不通过**：将 stage17 配置保留在 `configs/experiments/`，写 `docs/negative_results.md` 记录数据和回滚。不继续尝试 recurrent 或蒸馏（见 §6 研究惯性护栏）。

## 8. 反思

- 奥卡姆：方案 B 是最小"新增实体"路径——新增 1 个 env 私有函数 + 1 个 config 开关 + 3 个 stage17 config。不引入新模块、新依赖、新抽象。
- 零信任：所有关于"mainline 瓶颈是 std 而非 mean""stage14_b1 coord_channels 失败"的断言都有 `docs/experiment_registry.md` 表格支撑，可溯源。
- 结论先行 / 末尾总结：§0 给结论；§7 给硬性判据；§8 做自审。
- 分层 Go/No-Go：Phase 2.1 → 2.2 → 2.3 各有独立验收，任何一环过不了都不进下一环。
