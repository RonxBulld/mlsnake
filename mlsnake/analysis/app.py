"""Application workflow for training-result analysis."""

from __future__ import annotations

import os

from mlsnake.config.env_config import (
    DEFAULT_CONFIG_PATH,
    FALLBACK_CONFIG_PATH,
    load_config,
)
from mlsnake.utils.paths import get_project_root

from .export import save_statistics_json
from .plots import generate_visualizations
from .reader import extract_metrics_from_subdirs, find_latest_log_dir
from .report import generate_report


def main(
    log_dir: str | None = None,
    output_dir: str | None = None,
    config_path: str | None = None,
) -> None:
    """Run full analysis workflow.

    Args:
        log_dir: TensorBoard log root (e.g. logs/snake_dqn). Default: project_root/logs/snake_dqn.
        output_dir: Output directory for plots/report. Default: project root.
        config_path: Path to YAML config for report. Default: configs/snake_env_default.yaml.
    """
    root = get_project_root()
    default_log_root = str(root / "logs" / "snake_dqn") if log_dir is None else log_dir

    resolved_log = find_latest_log_dir(default_log_root)
    if resolved_log is None:
        print(f"警告: 日志目录不存在: {default_log_root}")
        return
    print(f"使用日志目录: {resolved_log}")

    out_dir = str(root) if output_dir is None else output_dir
    os.makedirs(out_dir, exist_ok=True)

    cfg_path = config_path
    if cfg_path is None:
        default_cfg = root / DEFAULT_CONFIG_PATH
        fallback_cfg = root / FALLBACK_CONFIG_PATH
        cfg_path = str(default_cfg) if default_cfg.exists() else str(fallback_cfg)
    if cfg_path and os.path.isfile(cfg_path):
        load_config(cfg_path)

    print("=" * 60)
    print("开始分析训练结果...")
    print("=" * 60)

    print("\n1. 读取 TensorBoard 日志...")
    metrics = extract_metrics_from_subdirs(resolved_log)
    if not metrics:
        print("错误: 未能从日志中提取到任何指标")
        print("请确保:")
        print("  1. TensorBoard 日志文件存在")
        print("  2. 已安装 tensorboard 或 tensorflow")
        return

    print(f"成功提取 {len(metrics)} 个指标:")
    for tag in sorted(metrics.keys()):
        print(f"  - {tag}: {len(metrics[tag])} 个数据点")

    print("\n2. 生成可视化图表...")
    generate_visualizations(metrics, out_dir, cfg_path)

    print("\n3. 生成分析报告...")
    generate_report(metrics, out_dir, cfg_path)

    print("\n4. 保存统计数据...")
    save_statistics_json(metrics, out_dir)

    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)
    print(f"\n输出文件:")
    print(f"  - {os.path.join(out_dir, 'training_metrics_plots.png')}")
    print(f"  - {os.path.join(out_dir, 'training_analysis_report.md')}")
    print(f"  - {os.path.join(out_dir, 'training_stats.json')}")
