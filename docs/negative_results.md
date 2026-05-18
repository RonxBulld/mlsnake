# Negative Results

> 失败假设的登记本。每个条目记录实验、预期、实际结果与回滚决策。

---

## Track 2: Flood-fill Reachability as 5th Observation Channel

- **日期**: 2026-05-16
- **假设**: 给观测增加 1 个 GPU 向量化 flood-fill 可达性通道（标记从蛇头可通过 4 邻域移动到达的所有格子），能让 agent 提前感知"即将自围困"，从而降低 eval_std_foods（当前 mainline 500K 的 std 集中在 5-6，高于 4.50 门槛）。
- **实验设计**: 3 seeds × 2 配置 (stage16_c0 baseline vs stage17_m0 +reachability)，各 500K step，同代码库。
- **配置**: `configs/experiments/stage17_m0_c0_reach_seed{1,2,3}_500k.yaml`

### 结果

| Metric | Baseline 中位数 | Reachability 中位数 | Δ |
|---|---|---|---|
| eval_avg_foods | 26.5 | 23.2 | **-12.5%** |
| eval_std_foods | 5.64 | 6.42 | **+13.8%** |
| starvation_ratio | 1.2% | 1.2% | 0% |

### 判定

Track 2 Go/No-Go（来自 `docs/track2_plan.md` §7）：

- ❌ avg foods 中位数 < baseline 95%（23.2 < 25.2）
- ❌ std foods > 4.50（6.42）
- ✅ starvation ≤ 10%（1.2%）

**2/3 未通过 → NO-GO。Flood-fill reachability 假设被拒绝。**

### 分析

可达性通道在所有 3 个 seed 上均未改善 mean 或 std，且在 2/3 seeds 上 std 反而恶化。可能的解释：

1. **信号过于稀疏**：在 12×12 格子上，大多数 board 状态下几乎所有非自身体单元格都是可达的——"被围困"的局面在 body 长到 ~15+ 之前不会出现，而 agent 在此之前的 ~100 步已经积累了足够多"可到达 ≠ 该走"的经验将其忽略。
2. **通道与 body-gradient 通道信息冗余**：body 通道已经编码了蛇身的形状，而 flood-fill 主要增加的信号（"哪些格子在障碍物之外"）在 body 较短时与"空白格"高度相关。
3. **5 通道增加 conv 参数量的代价**：首个 conv 层输入从 16 通道变为 20 通道，增加了约 25% 的参数量，可能轻微拖慢收敛——500K 步不足以补偿。

### 回滚

- `configs/experiments/stage17_m0_c0_reach_seed{1,2,3}_500k.yaml` 保留作为记录。
- Mainline 保持 `configs/snake_env_gpu.yaml`（4 通道，`use_reachability_channel=False`）。
- `mlsnake/env/reachability.py` 代码保留（可作为未来其他观测通道扩展的参考实现），但不在 mainline 路径启用。
- `mlsnake/config/schema.py` 的 `use_reachability_channel` 字段保留（任何实验 config 仍可显式启用，但 mainline 默认不开启）。
- 不启动 recurrent / 蒸馏 / 自博弈等替代方向——按照 `docs/track2_plan.md` §6 研究惯性护栏，Track 2 的一次性失败不自动转化为新研究方向。

### 后续

Track 3（收口与发布）是下一个合理的里程碑。Mainline 当前已达到 `avg 23-28 / std 4-6 / starv 0-8%`，500K 训练可复现。可在 `pytest -m baseline` 回归阈值锁定的基础上，将 mainline 打 tag 并写 repro guide。

### 证据

完整对比报告：`/tmp/mlsnake/phase22_ab_comparison.md`

原始 eval_summary.json 路径：
- stage16_c0: `logs/experiments/stage16_c0_m5_control_seed{1,2,3}_500k/Stage16_C0_M5_Control_Seed{1,2,3}_20260516-*/eval_summary.json`
- stage17_m0: `logs/experiments/stage17_m0_c0_reach_seed{1,2,3}_500k_500k/Stage17_M0_C0_Reach_Seed{1,2,3}_20260516-*/eval_summary.json`


---

## Track 4: Spatial Self-Attention on Conv Encoder

- **日期**: 2026-05-18
- **假设**: conv 3×3 有效感受野仅 7×7，添加 1 层 4-head MultiheadAttention 提供全局空间推理，降低 hit_self 率。
- **实验**: 3 seeds × 500K (stage16_c0 baseline vs stage22 +attention)，同代码库。
- **结果**: 中位数 foods avg 20.8 vs baseline 27.3 (-24%)。SPS 从 2.5K 降至 1.4K (-40%)。
- **结论**: NO-GO at 500K。attention 增加了 16K 参数量但在 500K 内未收敛。可能需更长训练验证，但 40% SPS 代价使 wall-clock 回报不佳。
- **最佳已知结果**（无 attention）: stage21 5M: avg=43.6 foods, max=63, +20% vs 2M。
