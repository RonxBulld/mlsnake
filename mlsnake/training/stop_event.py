"""Shared stop event for graceful SIGTERM shutdown.

English: A module-level threading.Event that the SIGTERM handler (registered
in pipeline.py) sets when the process receives SIGTERM. Training runners
(single.py, vector.py) poll it once per step to break out cleanly, allowing
save_model() and logger.flush() to run before the process exits.

中文：独立模块，避免 pipeline.py ↔ runners 循环导入。
SIGTERM 收到后 set()，训练循环每步检查后 break，随后 pipeline.py 的
finally 块正常保存模型和刷新日志。
"""

from __future__ import annotations

import threading

# Singleton event shared by pipeline.py (writer) and runner modules (readers).
_stop_event = threading.Event()
