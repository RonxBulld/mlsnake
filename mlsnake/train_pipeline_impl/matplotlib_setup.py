"""Matplotlib setup helpers for headless training environments."""

from __future__ import annotations

from typing import Any


def _setup_chinese_font(plt: Any) -> None:
    """Configure matplotlib Chinese font fallback list."""
    chinese_fonts = [
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Microsoft YaHei",
        "DejaVu Sans",
    ]
    plt.rcParams["font.sans-serif"] = chinese_fonts
    plt.rcParams["axes.unicode_minus"] = False


def setup_headless_matplotlib() -> None:
    """Force Agg backend to keep server/headless environments stable."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    _setup_chinese_font(plt)
