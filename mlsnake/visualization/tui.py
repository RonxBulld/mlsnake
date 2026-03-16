"""Terminal UI viewer for live Snake training."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Dict

from mlsnake.config.schema import SnakeConfig
from mlsnake.env import SnakeEnv

if TYPE_CHECKING:
    from rich.live import Live


class SnakeTUIViewer:
    """Lightweight terminal UI viewer for live training."""

    def __init__(self, env_config: SnakeConfig) -> None:
        tui_cfg = env_config.tui
        enabled_flag = tui_cfg.tui_enable
        self.enabled: bool = bool(enabled_flag)
        self.update_interval: int = int(tui_cfg.tui_update_interval_steps)
        self._last_render_step: int = -1
        self._warned_not_tty: bool = False

        if self.enabled and not sys.stdout.isatty():
            print("[TUIViewer] stdout 不是交互式终端，已自动禁用 TUI 观测器。")
            self.enabled = False

        if self.enabled:
            try:
                import rich  # noqa: F401
            except ImportError:
                raise ImportError(
                    "TUI 需要 rich。请运行: pip install mlsnake[tui] 或 pip install rich"
                )

    def maybe_render(
        self,
        env: SnakeEnv,
        stats: Dict[str, Any],
        *,
        live: Live | None = None,
    ) -> None:
        if not self.enabled or live is None:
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
            renderable = self.build_renderable(env, stats)
            live.update(renderable)
        except Exception:
            if not self._warned_not_tty:
                print("[TUIViewer] 渲染失败，已禁用 TUI 观测器（不影响训练）")
                self._warned_not_tty = True
            self.enabled = False

    def build_renderable(self, env: SnakeEnv, stats: Dict[str, Any]) -> Any:
        """构建 Rich 可渲染对象。当 env/state 无效时返回占位 Text。"""
        from rich.columns import Columns
        from rich.panel import Panel
        from rich.text import Text

        width = int(getattr(env, "width", 0))
        height = int(getattr(env, "height", 0))
        state = getattr(env, "state", None)
        if state is None or width <= 0 or height <= 0:
            return Text("Waiting for first step...", style="dim")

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

        pct = 100.0 * float(step) / float(total) if total > 0 else 0.0

        header_text = (
            f"step {step}/{total} ({pct:5.1f}%) | episode {ep} | eps={eps:.3f} | "
            f"foods={foods} | ep_len={ep_len} | return={ep_ret:.2f} | "
            f"td_loss={last_loss:.4f} | sps={sps:.0f} | eta={int(eta_sec)}s"
        )

        board_lines: list[Text] = []
        for y in range(height):
            line = Text()
            for x in range(width):
                if x == 0 or x == width - 1 or y == 0 or y == height - 1 or (x, y) in walls_set:
                    line.append("#", style="dim white")
                elif head_xy is not None and (x, y) == head_xy:
                    line.append("@", style="bold yellow")
                elif (x, y) in body_set:
                    line.append("o", style="green")
                elif food_xy is not None and (x, y) == food_xy:
                    line.append("*", style="bold red")
                else:
                    line.append(".", style="dim")
            board_lines.append(line)

        try:
            frame_chw = env.get_single_frame()
        except Exception:
            frame_chw = None

        tensor_lines: list[str] = ["" for _ in range(height)]
        if frame_chw is not None and frame_chw.ndim == 3 and frame_chw.shape[0] >= 4:
            grid_bits = (frame_chw[:4] > 0).astype(int)
            for y in range(height):
                cells = []
                for x in range(width):
                    bits = "".join(str(int(grid_bits[c, y, x])) for c in range(4))
                    cells.append(bits)
                tensor_lines[y] = " ".join(cells)

        board_text = Text("\n").join(board_lines)
        if any(tensor_lines):
            tensor_text = Text("\n").join(Text(t, style="dim cyan") for t in tensor_lines)
            content = Columns([board_text, Text("  |  ", style="dim"), tensor_text])
        else:
            content = board_text

        return Panel(content, title=header_text, border_style="blue")
