# Experiment Registry

> 生成日期: 2026-04-24  ·  数据源: `configs/experiments/*.yaml` + `logs/experiments/`  ·  工具: `/tmp/mlsnake/collect_experiment_status.py`

## 0. TL;DR

- 配置总数 **78**（stage1-stage16）。
- 当前 **mainline 链**: `v3 → a1 → m0 → m5 → c0`（stage12 state-CVaR strong → stage14 light late distill → stage14 mainline → stage15 early distill → stage16 control）。
- Mainline 最佳已知结果: `stage16_c0_m5_control_seed2_500k` 达到 `foods avg 27.6 / std 4.33 / starv 3.8%`（通过稳定性门槛）。
- 稳定性门槛（源自 `mlsnake/analysis/compare.py`）: `starvation_ratio ≤ 10%` **且** `eval_std_foods ≤ 4.50`。多数 500K 长训因 std > 4.50 而未通过。

## 1. 状态聚合

| 状态 | 计数 | 含义 |
|---|---:|---|
| ✅ pass | 8 | 通过稳定性门槛 |
| ⚠️ fail_stability | 21 | 跑完评估但未过门槛 |
| 📉 logs_only | 41 | 仅有 TensorBoard 事件，没有 eval_summary.json |
| ⛔ no_run | 8 | 配置存在但从未训练 |

**归档建议**: 保留 **30**，归档到 `configs/experiments/_archive/` **48**。

## 2. 按 Stage 的详细登记

### Stage 1（5 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage1_b0_no_mask_1m` | b0 → — | no_mask | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage1_f1_reward_replay_combo_1m` | f1 → — | reward_replay_combo | 1 | 1m | ⛔ no-run | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage1_h1_tail_head_1m` | h1 → — | tail_head | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage1_p1_replay_target_1m` | p1 → — | replay_target | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage1_r1_hunger_reward_1m` | r1 → — | hunger_reward | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 2（3 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage2_m1_reward_tail_mask_500k` | m1 → — | reward_tail_mask | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage2_p2_stable_variance_1m` | p2 → — | stable_variance | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage2_s1_p1_speed_bonus025_1m` | s1 → p1 | speed_bonus025 | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 3（3 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage3_g1_speed025_hunger_speed_balanced_1m` | g1 → — | speed025_hunger_speed_balanced | 1 | 1m | ⛔ no-run | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage3_g2_speed025_hunger_speed_mild_1m` | g2 → — | speed025_hunger_speed_mild | 1 | 1m | ⛔ no-run | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage3_g3_speed025_hunger_speed_strong_1m` | g3 → — | speed025_hunger_speed_strong | 1 | 1m | ⛔ no-run | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 4（4 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage4_g3_hunger_speed_strong_seed2_1m` | g3 → — | hunger_speed_strong | 2 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage4_g3_hunger_speed_strong_seed3_1m` | g3 → — | hunger_speed_strong | 3 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage4_g4_g3_plus_hunger_seed1_1m` | g4 → g3 | plus_hunger | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage4_g4_g3_plus_hunger_seed2_1m` | g4 → g3 | plus_hunger | 2 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 5（3 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage5_e1_safety_epsilon_mild_seed1_1m` | e1 → — | safety_epsilon_mild | 1 | 1m | ⛔ no-run | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage5_e2_safety_epsilon_balanced_seed1_1m` | e2 → — | safety_epsilon_balanced | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage5_e3_safety_epsilon_strong_seed1_1m` | e3 → — | safety_epsilon_strong | 1 | 1m | ⛔ no-run | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 6（2 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage6_r1_hunger_reward_seed2_1m` | r1 → — | hunger_reward | 2 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage6_r2_r1_reward_tailclip_seed1_1m` | r2 → r1 | reward_tailclip | 1 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 7（2 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage7_e4_r1_safety_epsilon_lowtrigger_seed1_500k` | e4 → r1 | safety_epsilon_lowtrigger | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage7_m2_r1_reward_mask_seed1_500k` | m2 → r1 | reward_mask | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 8（2 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage8_h3_r1_mild_tail_weight_seed1_500k` | h3 → r1 | mild_tail_weight | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage8_m3_r1_mask_curriculum_seed1_500k` | m3 → r1 | mask_curriculum | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 9（2 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage9_p3_hunger_priority_mild_seed1_500k` | p3 → — | hunger_priority_mild | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage9_p4_hunger_priority_balanced_seed1_500k` | p4 → — | hunger_priority_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 10（2 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage10_d1_gap_distill_mild_seed1_500k` | d1 → — | gap_distill_mild | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage10_d2_gap_distill_balanced_seed1_500k` | d2 → — | gap_distill_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 11（6 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage11_c1_failure_aux_seed2_1m` | c1 → — | failure_aux | 2 | 1m | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage11_f1_failure_aux_seed1_500k` | f1 → — | failure_aux | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage11_r0_r1_control_seed1_500k` | r0 → r1 | control | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage11_s1_outcome_replay_mild_seed1_500k` | s1 → — | outcome_replay_mild | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage11_s2_outcome_replay_balanced_seed1_500k` | s2 → — | outcome_replay_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage11_s3_outcome_replay_strong_seed1_500k` | s3 → — | outcome_replay_strong | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 12（7 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage12_n1_adaptive_n_step_mild_seed1_500k` | n1 → — | adaptive_n_step_mild | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage12_n2_adaptive_n_step_balanced_seed1_500k` | n2 → — | adaptive_n_step_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage12_r0_r1_control_seed1_500k` | r0 → r1 | control | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage12_v1_state_cvar_mild_seed1_500k` | v1 → — | state_cvar_mild | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage12_v2_state_cvar_balanced_seed1_500k` | v2 → — | state_cvar_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage12_v3_state_cvar_strong_seed1_500k` | v3 → — | state_cvar_strong | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage12_x1_v3_safe_gap_hinge_seed1_100k` | x1 → v3 | safe_gap_hinge | 1 | 100k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 13（5 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage13_b1_v3_schedule_compress_balanced_seed1_500k` | b1 → v3 | schedule_compress_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage13_b2_v3_schedule_compress_gentle_seed1_500k` | b2 → v3 | schedule_compress_gentle | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage13_d1_v3_distill_gentle_seed1_500k` | d1 → v3 | distill_gentle | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage13_d2_v3_distill_balanced_seed1_500k` | d2 → v3 | distill_balanced | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |
| `stage13_d3_v3_distill_delayed_seed1_500k` | d3 → v3 | distill_delayed | 1 | 500k | 📉 tb-only | - / - / - | archive — superseded by stage14+ mainline chain |

### Stage 14（15 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage14_a0_v3_repro_seed1_200k` | a0 → v3 | repro | 1 | 200k | ⚠️ fail | 7.84 / 3.62 / 86.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_a1_v3_light_late_distill_seed1_200k` | a1 → v3 | light_late_distill | 1 | 200k | ✅ pass | 13.16 / 3.46 / 4.00 | keep — stability gate passed |
| `stage14_b1_v3_coord_channels_seed1_200k` | b1 → v3 | coord_channels | 1 | 200k | ⚠️ fail | 6.90 / 4.89 / 68.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_b2_v3_near_miss_replay_seed1_200k` | b2 → v3 | near_miss_replay | 1 | 200k | ⚠️ fail | 5.70 / 2.89 / 70.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_b3_v3_food_survival_aux_seed1_200k` | b3 → v3 | food_survival_aux | 1 | 200k | ⚠️ fail | 6.58 / 3.18 / 68.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_h1_a1_safe_gap_late_seed1_200k` | h1 → a1 | safe_gap_late | 1 | 200k | ✅ pass | 11.90 / 3.18 / 2.00 | keep — stability gate passed |
| `stage14_h2a_a1_safe_gap_ultralight_seed1_200k` | h2a → a1 | safe_gap_ultralight | 1 | 200k | ✅ pass | 12.60 / 3.12 / 0.00 | keep — stability gate passed |
| `stage14_h2a_m0_safe_gap_ultralight_seed1_500k` | h2a → m0 | safe_gap_ultralight | 1 | 500k | ⚠️ fail | 25.04 / 5.53 / 36.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_h2b_a1_safe_gap_ultralight_delayed_seed1_200k` | h2b → a1 | safe_gap_ultralight_delayed | 1 | 200k | ⚠️ fail | 9.26 / 4.14 / 20.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_m0_a1_mainline_seed1_500k` | m0 → a1 | mainline | 1 | 500k | ⚠️ fail | 23.54 / 6.75 / 14.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_m0_a1_mainline_seed2_500k` | m0 → a1 | mainline | 2 | 500k | ⚠️ fail | 27.48 / 4.90 / 0.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_m0_a1_mainline_seed3_500k` | m0 → a1 | mainline | 3 | 500k | ⚠️ fail | 27.96 / 6.37 / 0.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_m1_a1_near_miss_mild_seed1_500k` | m1 → a1 | near_miss_mild | 1 | 500k | ⚠️ fail | 26.50 / 6.74 / 22.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_m1_a1_near_miss_mild_seed2_500k` | m1 → a1 | near_miss_mild | 2 | 500k | ⚠️ fail | 26.20 / 6.05 / 4.00 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage14_m1_a1_near_miss_mild_seed3_500k` | m1 → a1 | near_miss_mild | 3 | 500k | 📉 tb-only | - / - / - | keep — stage14+ tb-only (needs re-eval before archival) |

### Stage 15（7 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage15_m2_m0_schedule_compress_seed2_200k` | m2 → m0 | schedule_compress | 2 | 200k | ⚠️ fail | 6.83 / 4.97 / 36.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage15_m3_m0_schedule_gaplite_seed2_200k` | m3 → m0 | schedule_gaplite | 2 | 200k | ⛔ no-run | - / - / - | archive — never ran |
| `stage15_m4_m0_schedule_nearmisslite_seed2_200k` | m4 → m0 | schedule_nearmisslite | 2 | 200k | ⛔ no-run | - / - / - | archive — never ran |
| `stage15_m5_m0_early_distill_seed2_500k` | m5 → m0 | early_distill | 2 | 500k | ⚠️ fail | 28.32 / 5.55 / 2.50 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage15_m6_m0_early_distill_gapmicro_seed2_500k` | m6 → m0 | early_distill_gapmicro | 2 | 500k | ⚠️ fail | 27.24 / 5.55 / 1.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage15_s1_h1_schedule_compress_seed1_200k` | s1 → h1 | schedule_compress | 1 | 200k | ✅ pass | 11.75 / 4.13 / 2.50 | keep — stability gate passed |
| `stage15_s2_h1_early_distill_seed1_200k` | s2 → h1 | early_distill | 1 | 200k | ⚠️ fail | 10.29 / 4.67 / 15.00 | keep — recent run, fail_stability kept as reference / calibration data |

### Stage 16（10 配置）

| Config | Variant → Baseline | Purpose | Seed | Steps | Status | Foods / Std / Starv% | Archive |
|---|---|---|---:|---:|---|---|---|
| `stage16_a1_m5_food_survival_aux_seed1_200k` | a1 → m5 | food_survival_aux | 1 | 200k | ✅ pass | 11.49 / 3.93 / 0.00 | keep — stability gate passed |
| `stage16_c0_m5_control_seed1_200k` | c0 → m5 | control | 1 | 200k | ✅ pass | 12.26 / 3.71 / 0.00 | keep — stability gate passed |
| `stage16_c0_m5_control_seed1_500k` | c0 → m5 | control | 1 | 500k | ⚠️ fail | 25.11 / 5.32 / 11.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage16_c0_m5_control_seed2_500k` | c0 → m5 | control | 2 | 500k | ✅ pass | 27.57 / 4.33 / 3.75 | keep — stability gate passed |
| `stage16_c0_m5_control_seed3_500k` | c0 → m5 | control | 3 | 500k | ⚠️ fail | 28.18 / 5.76 / 1.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage16_l1_m5_lower_tail_weight_seed1_200k` | l1 → m5 | lower_tail_weight | 1 | 200k | ✅ pass | 12.66 / 4.23 / 6.25 | keep — stability gate passed |
| `stage16_l1_m5_lower_tail_weight_seed1_500k` | l1 → m5 | lower_tail_weight | 1 | 500k | ⚠️ fail | 24.16 / 5.72 / 6.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage16_l1_m5_lower_tail_weight_seed2_500k` | l1 → m5 | lower_tail_weight | 2 | 500k | ⚠️ fail | 26.29 / 4.80 / 11.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage16_l1_m5_lower_tail_weight_seed3_500k` | l1 → m5 | lower_tail_weight | 3 | 500k | ⚠️ fail | 25.26 / 6.51 / 1.25 | keep — recent run, fail_stability kept as reference / calibration data |
| `stage16_r1_m5_hunger_gated_speed_seed1_200k` | r1 → m5 | hunger_gated_speed | 1 | 200k | ⚠️ fail | 9.86 / 4.78 / 8.75 | keep — recent run, fail_stability kept as reference / calibration data |

## 3. 归档清单（待执行，需用户二次确认）

将以下配置与对应 log 目录整体移动到 `configs/experiments/_archive/` 与 `logs/experiments/_archive/`：

**superseded by stage14+ mainline chain** (46 个):
- `stage10_d1_gap_distill_mild_seed1_500k.yaml`
- `stage10_d2_gap_distill_balanced_seed1_500k.yaml`
- `stage11_c1_failure_aux_seed2_1m.yaml`
- `stage11_f1_failure_aux_seed1_500k.yaml`
- `stage11_r0_r1_control_seed1_500k.yaml`
- `stage11_s1_outcome_replay_mild_seed1_500k.yaml`
- `stage11_s2_outcome_replay_balanced_seed1_500k.yaml`
- `stage11_s3_outcome_replay_strong_seed1_500k.yaml`
- `stage12_n1_adaptive_n_step_mild_seed1_500k.yaml`
- `stage12_n2_adaptive_n_step_balanced_seed1_500k.yaml`
- `stage12_r0_r1_control_seed1_500k.yaml`
- `stage12_v1_state_cvar_mild_seed1_500k.yaml`
- `stage12_v2_state_cvar_balanced_seed1_500k.yaml`
- `stage12_v3_state_cvar_strong_seed1_500k.yaml`
- `stage12_x1_v3_safe_gap_hinge_seed1_100k.yaml`
- `stage13_b1_v3_schedule_compress_balanced_seed1_500k.yaml`
- `stage13_b2_v3_schedule_compress_gentle_seed1_500k.yaml`
- `stage13_d1_v3_distill_gentle_seed1_500k.yaml`
- `stage13_d2_v3_distill_balanced_seed1_500k.yaml`
- `stage13_d3_v3_distill_delayed_seed1_500k.yaml`
- `stage1_b0_no_mask_1m.yaml`
- `stage1_f1_reward_replay_combo_1m.yaml`
- `stage1_h1_tail_head_1m.yaml`
- `stage1_p1_replay_target_1m.yaml`
- `stage1_r1_hunger_reward_1m.yaml`
- `stage2_m1_reward_tail_mask_500k.yaml`
- `stage2_p2_stable_variance_1m.yaml`
- `stage2_s1_p1_speed_bonus025_1m.yaml`
- `stage3_g1_speed025_hunger_speed_balanced_1m.yaml`
- `stage3_g2_speed025_hunger_speed_mild_1m.yaml`
- `stage3_g3_speed025_hunger_speed_strong_1m.yaml`
- `stage4_g3_hunger_speed_strong_seed2_1m.yaml`
- `stage4_g3_hunger_speed_strong_seed3_1m.yaml`
- `stage4_g4_g3_plus_hunger_seed1_1m.yaml`
- `stage4_g4_g3_plus_hunger_seed2_1m.yaml`
- `stage5_e1_safety_epsilon_mild_seed1_1m.yaml`
- `stage5_e2_safety_epsilon_balanced_seed1_1m.yaml`
- `stage5_e3_safety_epsilon_strong_seed1_1m.yaml`
- `stage6_r1_hunger_reward_seed2_1m.yaml`
- `stage6_r2_r1_reward_tailclip_seed1_1m.yaml`
- `stage7_e4_r1_safety_epsilon_lowtrigger_seed1_500k.yaml`
- `stage7_m2_r1_reward_mask_seed1_500k.yaml`
- `stage8_h3_r1_mild_tail_weight_seed1_500k.yaml`
- `stage8_m3_r1_mask_curriculum_seed1_500k.yaml`
- `stage9_p3_hunger_priority_mild_seed1_500k.yaml`
- `stage9_p4_hunger_priority_balanced_seed1_500k.yaml`

**never ran** (2 个):
- `stage15_m3_m0_schedule_gaplite_seed2_200k.yaml`
- `stage15_m4_m0_schedule_nearmisslite_seed2_200k.yaml`

## 4. 保留清单（Mainline + 有价值的负面参考）

- ⚠️ `stage14_a0_v3_repro_seed1_200k` — foods 7.84 / std 3.62 / starv 86.00%
- ✅ `stage14_a1_v3_light_late_distill_seed1_200k` — foods 13.16 / std 3.46 / starv 4.00%
- ⚠️ `stage14_b1_v3_coord_channels_seed1_200k` — foods 6.90 / std 4.89 / starv 68.00%
- ⚠️ `stage14_b2_v3_near_miss_replay_seed1_200k` — foods 5.70 / std 2.89 / starv 70.00%
- ⚠️ `stage14_b3_v3_food_survival_aux_seed1_200k` — foods 6.58 / std 3.18 / starv 68.00%
- ✅ `stage14_h1_a1_safe_gap_late_seed1_200k` — foods 11.90 / std 3.18 / starv 2.00%
- ✅ `stage14_h2a_a1_safe_gap_ultralight_seed1_200k` — foods 12.60 / std 3.12 / starv 0.00%
- ⚠️ `stage14_h2a_m0_safe_gap_ultralight_seed1_500k` — foods 25.04 / std 5.53 / starv 36.00%
- ⚠️ `stage14_h2b_a1_safe_gap_ultralight_delayed_seed1_200k` — foods 9.26 / std 4.14 / starv 20.00%
- ⚠️ `stage14_m0_a1_mainline_seed1_500k` — foods 23.54 / std 6.75 / starv 14.00%
- ⚠️ `stage14_m0_a1_mainline_seed2_500k` — foods 27.48 / std 4.90 / starv 0.00%
- ⚠️ `stage14_m0_a1_mainline_seed3_500k` — foods 27.96 / std 6.37 / starv 0.00%
- ⚠️ `stage14_m1_a1_near_miss_mild_seed1_500k` — foods 26.50 / std 6.74 / starv 22.00%
- ⚠️ `stage14_m1_a1_near_miss_mild_seed2_500k` — foods 26.20 / std 6.05 / starv 4.00%
- ⚠️ `stage14_m1_a1_near_miss_mild_seed3_500k` — foods - / std - / starv -%
- ⚠️ `stage15_m2_m0_schedule_compress_seed2_200k` — foods 6.83 / std 4.97 / starv 36.25%
- ⚠️ `stage15_m5_m0_early_distill_seed2_500k` — foods 28.32 / std 5.55 / starv 2.50%
- ⚠️ `stage15_m6_m0_early_distill_gapmicro_seed2_500k` — foods 27.24 / std 5.55 / starv 1.25%
- ✅ `stage15_s1_h1_schedule_compress_seed1_200k` — foods 11.75 / std 4.13 / starv 2.50%
- ⚠️ `stage15_s2_h1_early_distill_seed1_200k` — foods 10.29 / std 4.67 / starv 15.00%
- ✅ `stage16_a1_m5_food_survival_aux_seed1_200k` — foods 11.49 / std 3.93 / starv 0.00%
- ✅ `stage16_c0_m5_control_seed1_200k` — foods 12.26 / std 3.71 / starv 0.00%
- ⚠️ `stage16_c0_m5_control_seed1_500k` — foods 25.11 / std 5.32 / starv 11.25%
- ✅ `stage16_c0_m5_control_seed2_500k` — foods 27.57 / std 4.33 / starv 3.75%
- ⚠️ `stage16_c0_m5_control_seed3_500k` — foods 28.18 / std 5.76 / starv 1.25%
- ✅ `stage16_l1_m5_lower_tail_weight_seed1_200k` — foods 12.66 / std 4.23 / starv 6.25%
- ⚠️ `stage16_l1_m5_lower_tail_weight_seed1_500k` — foods 24.16 / std 5.72 / starv 6.25%
- ⚠️ `stage16_l1_m5_lower_tail_weight_seed2_500k` — foods 26.29 / std 4.80 / starv 11.25%
- ⚠️ `stage16_l1_m5_lower_tail_weight_seed3_500k` — foods 25.26 / std 6.51 / starv 1.25%
- ⚠️ `stage16_r1_m5_hunger_gated_speed_seed1_200k` — foods 9.86 / std 4.78 / starv 8.75%

## 5. 方法论说明

- **解析**: 配置文件名遵循 `stage{N}_{variant}_{optional_baseline}_{purpose}_seed{S}_{steps}.yaml`。解析脚本 `/tmp/mlsnake/parse_experiments.py`，78/78 全部匹配成功。
- **状态判定**: 在 `logs/experiments/<stem>[_<steps>]/` 下搜索 1 级子目录中的 `eval_summary.json` 与 `training_stats.json`；回退检测 `events.out.tfevents.*`。
- **稳定性门槛**: 复用 `mlsnake/analysis/compare.py:173-179` 阈值（starvation ≤ 10% ∧ std ≤ 4.50）。
- **归档规则**（策略 B，用户确认）: `stage ≤ 13` 全部归档（被 stage14+ mainline chain 替代）；状态为 `no_run` 的也归档；其余 stage14+ 的配置一律保留。stage14 的 11 个 fail_stability 结果保留作为校准/对照数据。

## 6. 归档执行状态（Track 1.1.5）

- **已执行（2026-04-24）**: 48 个配置已移至 `configs/experiments/_archive/`；40 个匹配的 log 目录已移至 `logs/experiments/_archive/`（后者 `.gitignore` 未跟踪，属静态归档）。
- **活跃 mainline surface**: `configs/experiments/` 现余 **30 个**配置（stage14 × 15、stage15 × 5、stage16 × 10），作为 Track 1.2 sweep 驱动的候选输入。
- **未来清理**: stage14 的 11 个 fail_stability ablation 在 Track 1.3 基线阈值校准完成后可二次归档。
