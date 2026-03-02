"""Rendering mixin for the Snake Gym environment."""

from __future__ import annotations

import numpy as np


class SnakeRenderMixin:
    """Render helpers extracted from ``XuanceSnakeEnv``."""

    def close(self):
        """Release rendering resources; close pygame window in human mode."""

        try:
            if getattr(self, "_pg_inited", False) and getattr(self, "_pg", None) is not None:
                self._pg.quit()
        except Exception:
            pass
        finally:
            self._pg = None
            self._pg_screen = None
            self._pg_clock = None
            self._pg_inited = False
            self._last_rgb = None

    def render(self):
        """Render current frame in ``human`` or ``rgb_array`` mode."""

        if self.state is None:
            return None

        mode = str(getattr(self, "render_mode", "human"))
        if mode == "human":
            return self._render_with_pygame()

        rgb = self._build_rgb_image(
            cell_size=max(8, int(self._render_cell)),
            draw_grid=True,
            draw_eyes=True,
        )
        self._last_rgb = rgb
        return rgb

    def _build_title(self) -> str:
        """Build overlay title text (episode/step/score/direction)."""

        dir_str = getattr(self, "direction", "right")
        return (
            f"Episode {self.episode_count} | Step {self._current_step} | "
            f"Score {self.score} | Dir {dir_str}"
        )

    def _build_rgb_image(
        self, cell_size: int = 24, draw_grid: bool = True, draw_eyes: bool = True
    ) -> np.ndarray:
        """Render current state to an RGB frame."""

        height = self.height
        width = self.width
        cell = int(max(4, cell_size))

        color_bg = np.array([15, 15, 20], dtype=np.uint8)
        color_grid = np.array([35, 35, 40], dtype=np.uint8)
        color_wall = np.array([60, 60, 75], dtype=np.uint8)
        color_body = np.array([40, 170, 70], dtype=np.uint8)
        color_head = np.array([230, 230, 60], dtype=np.uint8)
        color_food = np.array([220, 70, 80], dtype=np.uint8)

        img_small = np.tile(color_bg, (height, width, 1))

        if self.state.walls:
            for wall_point in self.state.walls:
                x = int(getattr(wall_point, "x", wall_point[0]))
                y = int(getattr(wall_point, "y", wall_point[1]))
                if 0 <= x < width and 0 <= y < height:
                    img_small[y, x] = color_wall

        if self.state.snake_body:
            for body_point in self.state.snake_body[1:]:
                x, y = body_point.x, body_point.y
                if 0 <= x < width and 0 <= y < height:
                    img_small[y, x] = color_body

        if self.state.food is not None:
            fx, fy = self.state.food.x, self.state.food.y
            if 0 <= fx < width and 0 <= fy < height:
                img_small[fy, fx] = color_food

        hx, hy = self.state.head.x, self.state.head.y
        if 0 <= hx < width and 0 <= hy < height:
            img_small[hy, hx] = color_head

        img = np.repeat(np.repeat(img_small, cell, axis=0), cell, axis=1)

        if draw_grid:
            img[::cell, :, :] = color_grid
            img[:, ::cell, :] = color_grid
            img[0, :, :] = color_grid
            img[-1, :, :] = color_grid
            img[:, 0, :] = color_grid
            img[:, -1, :] = color_grid

        if draw_eyes and (0 <= hx < width and 0 <= hy < height):
            self._draw_eyes(img, hx, hy, cell)

        return img

    def _draw_eyes(self, img: np.ndarray, hx: int, hy: int, cell: int):
        """Draw two simple eyes inside the snake-head cell."""

        eye_color = np.array([255, 255, 255], dtype=np.uint8)
        pupil_color = np.array([30, 30, 30], dtype=np.uint8)

        y0, y1 = hy * cell, (hy + 1) * cell
        x0, x1 = hx * cell, (hx + 1) * cell

        d = max(2, cell // 6)
        off = max(2, cell // 5)
        cx_left, cy_left = x0 + off, y0 + off
        cx_right, cy_right = x1 - off, y0 + off

        direction = getattr(self, "direction", "right")
        if direction == "down":
            cy_left = y1 - off
            cy_right = y1 - off
        elif direction == "left":
            cx_left = x0 + off
            cy_left = y0 + off
            cx_right = x0 + off
            cy_right = y1 - off
        elif direction == "right":
            cx_left = x1 - off
            cy_left = y0 + off
            cx_right = x1 - off
            cy_right = y1 - off

        self._fill_square(img, cy_left, cx_left, d, eye_color)
        self._fill_square(img, cy_right, cx_right, d, eye_color)
        self._fill_square(img, cy_left, cx_left, max(1, d // 2), pupil_color)
        self._fill_square(img, cy_right, cx_right, max(1, d // 2), pupil_color)

    @staticmethod
    def _fill_square(img: np.ndarray, cy: int, cx: int, half: int, color: np.ndarray):
        """Fill a small square centered at ``(cy, cx)``."""

        y0 = max(0, cy - half)
        y1 = min(img.shape[0], cy + half)
        x0 = max(0, cx - half)
        x1 = min(img.shape[1], cx + half)
        img[y0:y1, x0:x1] = color

    def _ensure_pygame(self) -> bool:
        if self._pg_inited:
            return True

        try:
            import pygame as pg

            self._pg = pg
            pg.init()
            cell = max(8, int(self._render_cell))
            board_w = self.width * cell
            board_h = self.height * cell
            if self.render_tensor_panel:
                panel_w = board_w
                size = (board_w + panel_w, board_h)
            else:
                size = (board_w, board_h)
            self._pg_screen = pg.display.set_mode(size)
            pg.display.set_caption("Snake")
            self._pg_clock = pg.time.Clock()
            try:
                self._pg_font = pg.font.Font(None, max(12, cell // 2))
            except Exception:
                self._pg_font = None
            self._pg_inited = True
            return True
        except Exception:
            self._pg_inited = False
            return False

    def _render_with_pygame(self):
        if not self._ensure_pygame():
            rgb = self._build_rgb_image(cell_size=max(8, int(self._render_cell)))
            self._last_rgb = rgb
            return None

        pg = self._pg
        screen = self._pg_screen
        clock = self._pg_clock
        cell = max(8, int(self._render_cell))

        try:
            pg.event.pump()
        except Exception:
            pass

        bg = (18, 18, 22)
        grid = (70, 70, 75)
        wall = (90, 90, 110)
        body = (40, 170, 70)
        head = (230, 230, 60)
        food = (220, 70, 80)
        white = (255, 255, 255)
        black = (30, 30, 30)

        screen.fill(bg)

        for x in range(0, self.width * cell, cell):
            pg.draw.line(screen, grid, (x, 0), (x, self.height * cell), width=1)
        for y in range(0, self.height * cell, cell):
            pg.draw.line(screen, grid, (0, y), (self.width * cell, y), width=1)
        pg.draw.rect(screen, grid, pg.Rect(0, 0, self.width * cell, self.height * cell), width=1)

        if self.state.walls:
            for wall_point in self.state.walls:
                x = int(getattr(wall_point, "x", wall_point[0]))
                y = int(getattr(wall_point, "y", wall_point[1]))
                if 0 <= x < self.width and 0 <= y < self.height:
                    pg.draw.rect(screen, wall, pg.Rect(x * cell, y * cell, cell, cell))

        if self.state.snake_body:
            for body_point in self.state.snake_body[1:]:
                x, y = body_point.x, body_point.y
                if 0 <= x < self.width and 0 <= y < self.height:
                    pg.draw.rect(screen, body, pg.Rect(x * cell, y * cell, cell, cell))

        if self.state.food is not None:
            fx, fy = self.state.food.x, self.state.food.y
            if 0 <= fx < self.width and 0 <= fy < self.height:
                pg.draw.rect(screen, food, pg.Rect(fx * cell, fy * cell, cell, cell))

        hx, hy = self.state.head.x, self.state.head.y
        if 0 <= hx < self.width and 0 <= hy < self.height:
            pg.draw.rect(screen, head, pg.Rect(hx * cell, hy * cell, cell, cell))
            d = max(2, cell // 6)
            off = max(2, cell // 5)
            direction = getattr(self, "direction", "right")
            if direction == "up":
                points = [
                    (hx * cell + off, hy * cell + off),
                    ((hx + 1) * cell - off, hy * cell + off),
                ]
            elif direction == "down":
                points = [
                    (hx * cell + off, (hy + 1) * cell - off),
                    ((hx + 1) * cell - off, (hy + 1) * cell - off),
                ]
            elif direction == "left":
                points = [
                    (hx * cell + off, hy * cell + off),
                    (hx * cell + off, (hy + 1) * cell - off),
                ]
            else:
                points = [
                    ((hx + 1) * cell - off, hy * cell + off),
                    ((hx + 1) * cell - off, (hy + 1) * cell - off),
                ]
            for cx, cy in points:
                pg.draw.rect(screen, white, pg.Rect(cx - d, cy - d, 2 * d, 2 * d))
                pg.draw.rect(screen, black, pg.Rect(cx - d // 2, cy - d // 2, max(1, d), max(1, d)))

        if self.render_tensor_panel:
            try:
                self._render_tensor_panel(screen, pg, cell)
            except Exception:
                pass

        try:
            pg.display.set_caption(self._build_title())
        except Exception:
            pass
        pg.display.flip()

        try:
            clock.tick(max(1, int(self.render_fps)))
        except Exception:
            pass
        return None

    def _render_tensor_panel(self, screen, pg, cell: int) -> None:
        """Draw a 2x2 panel of the latest 4-channel CHW frame."""

        grid_chw = self._get_single_frame()
        if grid_chw is None or grid_chw.shape[0] < 4:
            return

        height = self.height
        width = self.width
        board_w = self.width * cell
        board_h = self.height * cell
        screen_w, _screen_h = screen.get_size()

        margin = max(4, cell // 4)
        panel_x0 = board_w + margin
        panel_y0 = margin
        panel_w = max(10, screen_w - panel_x0 - margin)
        panel_h = max(10, board_h - 2 * margin)

        sub_w = max(10, (panel_w - margin) // 2)
        sub_h = max(10, (panel_h - margin) // 2)
        cell_px = max(2, min(sub_w // width, sub_h // height))

        channel_colors = [
            (130, 130, 150),
            (40, 200, 90),
            (240, 220, 80),
            (230, 80, 90),
        ]
        bg_panel = (25, 25, 30)
        bg_cell = (10, 10, 10)
        border_color = (90, 90, 100)
        labels = ["ch0 empty", "ch1 body", "ch2 head", "ch3 food"]

        for idx in range(4):
            channel = grid_chw[idx]
            row, col = divmod(idx, 2)
            sub_x0 = panel_x0 + col * (sub_w + margin)
            sub_y0 = panel_y0 + row * (sub_h + margin)

            sub_rect = pg.Rect(sub_x0, sub_y0, sub_w, sub_h)
            pg.draw.rect(screen, bg_panel, sub_rect)
            pg.draw.rect(screen, border_color, sub_rect, width=1)

            grid_w_px = width * cell_px
            grid_h_px = height * cell_px
            gx0 = sub_x0 + max(0, (sub_w - grid_w_px) // 2)
            gy0 = sub_y0 + max(0, (sub_h - grid_h_px) // 2)

            active_color = channel_colors[idx]
            active_count = 0

            for y in range(height):
                for x in range(width):
                    value = int(channel[y, x])
                    is_active = value > 0
                    color = active_color if is_active else bg_cell
                    if is_active:
                        active_count += 1

                    rect = pg.Rect(
                        gx0 + x * cell_px,
                        gy0 + y * cell_px,
                        cell_px - 1,
                        cell_px - 1,
                    )
                    pg.draw.rect(screen, color, rect)

                    if (
                        self.render_tensor_show_values
                        and self._pg_font is not None
                        and cell_px >= 14
                    ):
                        try:
                            text = "1" if is_active else "0"
                            surf = self._pg_font.render(text, True, (230, 230, 230))
                            text_rect = surf.get_rect(
                                center=(
                                    gx0 + x * cell_px + cell_px / 2,
                                    gy0 + y * cell_px + cell_px / 2,
                                )
                            )
                            screen.blit(surf, text_rect)
                        except Exception:
                            pass

            label = labels[idx] if idx < len(labels) else f"ch{idx}"
            title = f"{label} (active={active_count})"
            if self._pg_font is not None:
                try:
                    title_surf = self._pg_font.render(title, True, (230, 230, 230))
                    title_rect = title_surf.get_rect(
                        midleft=(sub_x0 + 6, sub_y0 + self._pg_font.get_height() // 2 + 2)
                    )
                    screen.blit(title_surf, title_rect)
                except Exception:
                    pass
