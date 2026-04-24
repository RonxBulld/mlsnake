# Feature Flags

> 生成日期: 2026-04-24  ·  数据源: `configs/experiments/*.yaml`（仅活跃 stage14+ 配置）+ `mlsnake/config/schema.py` 默认值

本文件是所有 `use_*` 开关的**唯一索引**。每个开关列出：mainline 当前值 / schema 默认值 / 在哪些 stage 首次出现 / 当前状态分类 / 相关测试。

- **mainline**: 指 `stage16_c0_m5_control`（见 `docs/experiment_registry.md` §0）。
- **状态分类**：
  - 🟢 **adopted** — 已并入 mainline（所有活跃 stage 都启用）。
  - 🔵 **candidate** — 少数活跃 stage 在探索，尚未并入。
  - ⚫ **archived** — 曾被评估，现无活跃 stage 启用；仅保留代码路径。
  - 🟠 **absent** — 代码已实现但无 config 显式启用。

## 0. TL;DR

| 分类 | 计数 | 开关 |
|---|---:|---|
| 🟢 adopted | 6 | `use_potential_shaping`, `use_hunger_shaping`, `use_noisy`, `use_state_conditional_cvar`, `use_safe_greedy_distill`, `use_amp`, `use_grad_clip` |
| 🔵 candidate | 4 | `use_coord_channels`, `use_food_survival_aux_heads`, `use_near_miss_replay`, `use_safe_gap_penalty` |
| ⚫ archived | 5 | `use_actions_mask`, `use_adaptive_n_step`, `use_episode_outcome_stratified_replay`, `use_failure_mode_aux_head`, `use_hunger_priority_bias`, `use_safety_aware_epsilon` |
| 🟠 absent | 1 | `use_hunger_gated_speed_bonus`（仅 stage16_r1 试过一次，非 mainline） |

## 1. Adopted（mainline 必开）🟢

| Flag | schema 默认 | mainline | 引入 stage | 备注 |
|---|---|---|---|---|
| `use_potential_shaping` | True | True | stage1 baseline | φ(s) = -dist(head,food)，shaping 退火后渐隐 |
| `use_hunger_shaping` | False | True | stage6_r1 hunger_reward | 饥饿感知奖励倍增，`hunger_shape_start_ratio`/`_max_multiplier` 控制 |
| `use_noisy` | False | True | stage1 baseline | NoisyNet 端到端探索，推理时 epsilon 可 0 |
| `use_state_conditional_cvar` | False | True | stage12_v1/v2/v3 | state-CVaR：safe action 数充足时更 aggressive |
| `use_safe_greedy_distill` | False | True | stage10_d1 gap_distill | teacher 信号辅助蒸馏，`safe_greedy_distill_loss_weight`/`_start_step` 控制 |
| `use_amp` | True | True | stage1 baseline | torch.cuda.amp.autocast |
| `use_grad_clip` | True | True | stage1 baseline | `grad_clip_norm` |

**⚠️ schema 默认与 mainline 不一致**: `use_hunger_shaping`、`use_noisy`、`use_state_conditional_cvar`、`use_safe_greedy_distill` 四项 schema 默认为 False 但 mainline 实际为 True。任何直接使用 schema 默认值的最小 config（不加载 `snake_env_default.yaml`）都不会是 mainline 行为。未来可在 Track 3 reference baseline 版本化时统一更新 schema 默认。

## 2. Candidate（正在评估）🔵

| Flag | 引入 stage | A/B 结论 | 后续 |
|---|---|---|---|
| `use_coord_channels` | stage14_b1 | 200k 短训下 `foods=6.9/std=4.89/starv=68%` — 劣于 mainline 的 23.5 | 保留配置作参考，Track 2 视为 flood-fill 通道的前置对照 |
| `use_food_survival_aux_heads` | stage14_b3 / stage16_a1 | stage16_a1 200k `foods=11.5/std=3.93/starv=0%` ✅ — 过了稳定性门槛但绝对分数未见明显提升 | Track 2 决策前不再投入 |
| `use_near_miss_replay` | stage14_b2 / stage14_m1 | m1_mild seed1,2 均 fail_stability（std 6.74 / 6.05） | 与 stage16_l1 lower_tail_weight 有重叠思路，观望 |
| `use_safe_gap_penalty` | stage14_h1 / stage14_h2a / stage14_h2b | h2a_a1 200k `foods=12.6/std=3.12/starv=0%` ✅ 小幅领先 | 候选：Track 2 flood-fill 若失败可转向此路径 |

## 3. Archived（mainline 明确不开）⚫

这些开关在所有 30 个活跃 stage 配置中均为 False。代码路径保留以便：(a) Track 2 / 以后的能力实验可再度启用；(b) 保留历史 stage 配置可复现。

| Flag | 引入 stage | 归档原因 |
|---|---|---|
| `use_actions_mask` | stage1_b0 | mask 会直接掩盖掉一步致死动作，屏蔽了 agent 学习"不要撞死自己"的信号；后续 stage2_m1 用 reward_tail_mask 软化后效果一般，最终放弃 |
| `use_hunger_priority_bias` | stage9_p3/p4 | hunger 信号通过 shaping + hunger_shape 已纳入主路径，PER 再加一层重复 |
| `use_adaptive_n_step` | stage12_n1/n2 | n_step=1 稳定性更好；长 horizon 时 TD error 方差大 |
| `use_failure_mode_aux_head` | stage11_c1/f1 | aux head 未给出主指标明显提升，却挤占容量 |
| `use_episode_outcome_stratified_replay` | stage11_s1/s2/s3 | outcome stratification 在 mainline PER 上 incremental 不显著 |
| `use_safety_aware_epsilon` | stage5_e1/e2/e3 | safe-greedy distill 已经达到相同目的且 loss 信号更稳 |

## 4. Absent（代码存在但无 config 启用）🟠

| Flag | 出处 | 状态 |
|---|---|---|
| `use_hunger_gated_speed_bonus` | stage16_r1_hunger_gated_speed | 单 seed 探索，200k 得 `foods=9.86/std=4.78/starv=8.75%` — 无明显优势，暂不深究 |

## 5. 在 schema 中的映射

| 归属 | schema.py 行号 |
|---|---|
| `use_potential_shaping` | 119 |
| `use_hunger_shaping` | 122 |
| `use_hunger_gated_speed_bonus` | 125 |
| `use_coord_channels` | 152 |
| `use_state_conditional_cvar` | 157 |
| `use_noisy` | 163 |
| `use_adaptive_n_step` | 166 |
| `use_grad_clip` | 188 |
| `use_actions_mask` | 190 |
| `use_hunger_priority_bias` | 195 |
| `use_episode_outcome_stratified_replay` | 199 |
| `use_safe_greedy_distill` | 205 |
| `use_near_miss_replay` | 208 |
| `use_safe_gap_penalty` | 212 |
| `use_failure_mode_aux_head` | 216 |
| `use_food_survival_aux_heads` | 219 |
| `use_safety_aware_epsilon` | 224 |
| `use_amp` | 232 |

## 6. 下一步（Track 2/3）

- Track 2 如启动 flood-fill 可达性通道实验，建议先产生一份新配置 `stage17_m0_reach_seed1_500k.yaml`，其中 `use_coord_channels=False`、其它 mainline 同步；再产生 baseline 并行对照。
- Track 3 reference baseline 版本化时统一 schema 默认与 mainline（消除本文 §1 的 ⚠️ 警告）。
