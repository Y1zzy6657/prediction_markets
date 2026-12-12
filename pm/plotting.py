"""图表的统一样式。配色取自经过色觉障碍校验的参考色板（蓝、橙两个类别色）。
图中文字用英文，避免不同机器上中文字体缺失。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"kalshi": "#257de0", "polymarket": "#f47230"}
LABELS = {"kalshi": "Kalshi", "polymarket": "Polymarket"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
TAU_ORDER = ["1h", "1d", "7d", "30d"]
TAU_LABEL = {"1h": "1 hour", "1d": "1 day", "7d": "7 days", "30d": "30 days"}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )
