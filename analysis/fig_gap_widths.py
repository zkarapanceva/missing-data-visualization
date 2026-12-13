"""Paper figure: how wide gaps are on a 1000-pixel image, by database."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from latex_tables import DATABASES, NAMES, RESULTS_DIR

OUTPUT = HERE.parent / "paper_figures"
PALETTE = ("#84b9f3", "#257de0", "#0e3d7e")
SEGMENT_TEXT_COLORS = ("#191919", "#ffffff", "#ffffff")
CATEGORIES = ("< 1 px", "1–4 px", "> 4 px")


def shares(database):
    r = np.load(RESULTS_DIR / f"ends_matplotlib_{database}.npz")["rows"]
    r = r[(r[:, 1] == 0) & (r[:, 2] == 1000)]
    d = r[:, 3]
    parts = np.array([(d < 1).sum(), ((d >= 1) & (d < 4)).sum(), (d >= 4).sum()], dtype=float)
    return 100 * parts / parts.sum(), int(parts.sum())


def main():
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42})
    image, ax = plt.subplots(figsize=(3.5, 2.25))
    n = len(DATABASES)
    for row, database in enumerate(DATABASES):
        parts, count = shares(database)
        left_edge = 0.0
        for share, color, text in zip(parts, PALETTE, SEGMENT_TEXT_COLORS):
            ax.barh(row, share, left=left_edge, height=0.66, color=color, edgecolor="white", linewidth=0.8)
            if share >= 7:
                ax.text(left_edge + share / 2, row, f"{share:.0f}", ha="center", va="center", fontsize=7, color=text)
            left_edge += share
        ax.text(101.5, row, f"{count:,}", ha="left", va="center", fontsize=6.5, color="#555555")
    ax.text(101.5, -0.85, "gaps", ha="left", va="center", fontsize=6.5, color="#555555")
    ax.set_yticks(range(n), [NAMES[b] for b in DATABASES])
    ax.set_ylim(n - 0.4, -1.3)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("share of gaps (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for k, (category, color) in enumerate(zip(CATEGORIES, PALETTE)):
        x0 = 34 * k
        ax.add_patch(plt.Rectangle((x0, -1.1), 4, 0.5, color=color, clip_on=False))
        ax.text(x0 + 5.5, -0.85, category, ha="left", va="center", fontsize=7)
    image.tight_layout()
    image.subplots_adjust(right=0.86)
    OUTPUT.mkdir(exist_ok=True)
    image.savefig(OUTPUT / "gap_widths.pdf", bbox_inches="tight", pad_inches=0.01)
    image.savefig(OUTPUT / "gap_widths.png", dpi=250, bbox_inches="tight", pad_inches=0.01)
    for b in DATABASES:
        d, count = shares(b)
        print(f"{NAMES[b]:10s} <1px {d[0]:5.1f}  1-4px {d[1]:5.1f}  >4px {d[2]:5.1f}  (n={count})")


if __name__ == "__main__":
    main()
