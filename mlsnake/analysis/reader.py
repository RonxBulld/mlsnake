"""TensorBoard event readers for training analysis."""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Tuple

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    try:
        from tensorflow.python.summary.summary_iterator import summary_iterator

        TF_AVAILABLE = True
    except ImportError:
        print("警告: 未找到 tensorboard 或 tensorflow，尝试使用其他方法读取事件文件")
        TF_AVAILABLE = False
        EventAccumulator = None
else:
    TF_AVAILABLE = False


def read_tensorboard_events(log_dir: str) -> Dict[str, List[Tuple[float, float]]]:
    """Read scalar tags from a TensorBoard log directory."""

    metrics: Dict[str, List[Tuple[float, float]]] = {}
    if EventAccumulator is None and not TF_AVAILABLE:
        print("错误: 无法读取 TensorBoard 事件文件，需要安装 tensorboard 或 tensorflow")
        return metrics

    try:
        if EventAccumulator is not None:
            ea = EventAccumulator(log_dir, size_guidance={"scalars": 0})
            ea.Reload()

            scalar_tags = ea.Tags()["scalars"]
            for tag in scalar_tags:
                scalar_events = ea.Scalars(tag)
                metrics[tag] = [(s.step, s.value) for s in scalar_events]
        elif TF_AVAILABLE:
            event_files = glob.glob(
                os.path.join(log_dir, "**/events.out.tfevents.*"), recursive=True
            )
            for event_file in event_files:
                try:
                    for event in summary_iterator(event_file):  # type: ignore[name-defined]
                        if event.summary:
                            for value in event.summary.value:
                                tag = value.tag
                                if tag not in metrics:
                                    metrics[tag] = []
                                if value.simple_value is not None:
                                    step = event.step if hasattr(event, "step") else len(metrics[tag])
                                    metrics[tag].append((step, value.simple_value))
                except Exception as exc:
                    print(f"读取事件文件 {event_file} 时出错: {exc}")
                    continue
    except Exception as exc:
        print(f"读取 TensorBoard 日志时出错: {exc}")
        import traceback

        traceback.print_exc()

    return metrics


def extract_metrics_from_subdirs(log_base_dir: str) -> Dict[str, List[Tuple[float, float]]]:
    """Extract and merge metrics from all event-containing subdirectories."""

    all_metrics: Dict[str, List[Tuple[float, float]]] = {}
    event_dirs = set()
    for root, dirs, files in os.walk(log_base_dir):
        if any(f.startswith("events.out.tfevents") for f in files):
            event_dirs.add(root)

    print(f"找到 {len(event_dirs)} 个可能包含事件文件的目录")
    for event_dir in event_dirs:
        print(f"正在读取: {event_dir}")
        metrics = read_tensorboard_events(event_dir)
        for tag, values in metrics.items():
            if tag not in all_metrics:
                all_metrics[tag] = []
            all_metrics[tag].extend(values)

    for tag in all_metrics:
        all_metrics[tag].sort(key=lambda x: x[0])
    return all_metrics


def find_latest_log_dir(default_root: str) -> str | None:
    """Find the latest run directory by tfevents mtime."""

    if not os.path.exists(default_root):
        return None

    # When the caller already passed a concrete run directory, keep it intact
    # instead of drilling into the newest metric-specific subdirectory.
    if os.path.isdir(default_root):
        direct_event_files = glob.glob(os.path.join(default_root, "events.out.tfevents.*"))
        snapshot_cfg = os.path.join(default_root, "run_config.yaml")
        if direct_event_files or os.path.isfile(snapshot_cfg):
            return default_root

    candidates: list[tuple[float, str]] = []
    for name in os.listdir(default_root):
        run_dir = os.path.join(default_root, name)
        if not os.path.isdir(run_dir):
            continue
        event_files = glob.glob(os.path.join(run_dir, "**/events.out.tfevents.*"), recursive=True)
        if not event_files:
            continue
        latest_mtime = max(os.path.getmtime(path) for path in event_files)
        candidates.append((latest_mtime, run_dir))

    if not candidates:
        return default_root
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]
