"""_style.py -- shared figure style (validated categorical slots, fixed order)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# style: validated categorical slots (fixed order, never cycled)
# ---------------------------------------------------------------------
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
NEUTRAL = "#a9a8a2"
COND_ORDER = ["raw", "attr", "evidence", "evidence_random"]
COND_LABEL = {"raw": "Raw", "attr": "Attribution", "evidence": "Evidence",
              "evidence_random": "Random\nevidence"}
COND_COLOR = {"raw": S1, "attr": S2, "evidence": S3, "evidence_random": S4}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.grid.axis": "y", "legend.frameon": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("  wrote", name)


def bar_value_labels(ax, bars, vals, fmt="{:.2f}", errs=None):
    for i, (b, v) in enumerate(zip(bars, vals)):
        if not np.isfinite(v):
            continue
        top = v + (errs[1][i] if errs is not None else 0)
        y = max(top, 0) if v >= 0 else min(v, 0)
        va = "bottom" if v >= 0 else "top"
        off = 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]) * (1 if v >= 0 else -1)
        ax.text(b.get_x() + b.get_width() / 2, y + off, fmt.format(v),
                ha="center", va=va, fontsize=7.5, color=INK)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)



bar_labels = bar_value_labels
