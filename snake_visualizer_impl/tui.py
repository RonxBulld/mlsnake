"""Terminal UI viewer for live Snake training."""

from __future__ import annotations

import sys
from typing import Any, Dict

from xuancesnakeenv import XuanceSnakeEnv


class SnakeTUIViewer:
    """Lightweight terminal UI viewer for live training."""

    def __init__(self, env_config: Any) -> None:
        enabled_flag = getattr(env_config, "tui_enable", False)
        self.enabled: bool = bool(enabled_flag)
        self.update_interval: int = int(getattr(env_config, "tui_update_interval_steps", 0))
        self._last_render_step: int = -1
        self._warned_not_tty: bool = False

        if self.enabled and not sys.stdout.isatty():
            print("[TUIViewer] stdout 不是交互式终端，已自动禁用 TUI 观测器。")
            self.enabled = False

    def maybe_render(self, env: XuanceSnakeEnv, stats: Dict[str, Any]) -> None:
        """Conditionally render a TUI snapshot based on training stats."""

        if not self.enabled:
            return
        if env is None or getattr(env, "state", None) is None:
            return

        step = int(stats.get("global_step", 0))
        event = str(stats.get("event", ""))

        if self.update_interval > 0 and event == "step":
            if self._last_render_step >= 0 and (step - self._last_render_step) < self.update_interval:
                return

        self._last_render_step = step
        try:
            self._render_snapshot(env, stats)
        except Exception:
            if not self._warned_not_tty:
                print("[TUIViewer] 渲染失败，已禁用 TUI 观测器（不影响训练）")
                self._warned_not_tty = True
            self.enabled = False

    def _render_snapshot(self, env: XuanceSnakeEnv, stats: Dict[str, Any]) -> None:
        width = int(getattr(env, "width", 0))
        height = int(getattr(env, "height", 0))
        state = env.state
        if state is None or width <= 0 or height <= 0:
            return

        body_points = list(getattr(state, "snake_body", []) or [])
        body_rest = body_points[1:] if len(body_points) > 1 else []
        body_set = {(p.x, p.y) for p in body_rest}
        head = getattr(state, "head", None)
        head_xy = (head.x, head.y) if head is not None else None
        food = getattr(state, "food", None)
        food_xy = (food.x, food.y) if food is not None else None

        walls_extra = getattr(state, "walls", ()) or ()
        walls_set = set()
        for wall_point in walls_extra:
            try:
                x = int(getattr(wall_point, "x", wall_point[0]))
                y = int(getattr(wall_point, "y", wall_point[1]))
                walls_set.add((x, y))
            except Exception:
                continue

        board_lines = []
        for y in range(height):
            row_chars = []
            for x in range(width):
                if x == 0 or x == width - 1 or y == 0 or y == height - 1 or (x, y) in walls_set:
                    ch = "#"
                elif head_xy is not None and (x, y) == head_xy:
                    ch = "@"
                elif (x, y) in body_set:
                    ch = "o"
                elif food_xy is not None and (x, y) == food_xy:
                    ch = "*"
                else:
                    ch = "."
                row_chars.append(ch)
            board_lines.append("".join(row_chars))

        try:
            frame_chw = env.get_single_frame()
        except Exception:
            frame_chw = None

        tensor_lines = ["" for _ in range(height)]
        if frame_chw is not None and frame_chw.ndim == 3 and frame_chw.shape[0] >= 4:
            grid_bits = (frame_chw[:4] > 0).astype(int)
            for y in range(height):
                cells = []
                for x in range(width):
                    bits = "".join(str(int(grid_bits[c, y, x])) for c in range(4))
                    cells.append(bits)
                tensor_lines[y] = " ".join(cells)

        step = int(stats.get("global_step", 0))
        total = int(stats.get("total_steps", 0) or 0)
        ep = int(stats.get("episode", 0))
        eps = float(stats.get("epsilon", 0.0) or 0.0)
        foods = int(stats.get("foods_this_ep", 0))
        ep_len = int(stats.get("ep_len", 0))
        ep_ret = float(stats.get("ep_return", 0.0) or 0.0)
        last_loss = float(stats.get("last_td_loss", float("nan")))
        sps = float(stats.get("sps", float("nan")))
        eta_sec = float(stats.get("eta_sec", 0.0) or 0.0)

        pct = 0.0
        if total > 0:
            pct = 100.0 * float(step) / float(total)

        header_lines = [
            f"Snake TUI Viewer | step {step}/{total} ({pct:5.1f}%) | episode {ep} | eps={eps:.3f}",
            (
                f"foods_this_ep={foods} | ep_len={ep_len} | ep_return={ep_ret:.2f} | "
                f"td_loss={last_loss:.4f} | sps={sps:.0f} | eta={int(eta_sec)}s"
            ),
        ]

        out = sys.stdout
        out.write("\x1b[H\x1b[2J")
        for line in header_lines:
            out.write(line + "\n")

        max_right = max((len(t) for t in tensor_lines), default=0)
        sep_width = max(width + 4 + max_right, len(header_lines[0]))
        out.write("-" * sep_width + "\n")

        for y in range(height):
            left = board_lines[y]
            right = tensor_lines[y]
            if right:
                out.write(f"{left}  |  {right}\n")
            else:
                out.write(left + "\n")

        out.flush()
