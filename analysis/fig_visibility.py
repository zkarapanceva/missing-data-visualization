"""Paper figure: share of visible gaps by pixel distance, for both measures."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from latex_tables import NAMES, RESULTS_DIR

OUTPUT = HERE.parent / "paper_figures"
MIN_COUNT = 20
BOUNDS = (0, 0.5, 1, 1.5, 2, 3, 4, 6, np.inf)
CATEGORIES = ("<0.5", "0.5–1", "1–1.5", "1.5–2", "2–3", "3–4", "4–6", ">6")
STYLES = {"but_cgm": ("#257de0", "o", "-"), "eicu": ("#f47230", "s", "-."),
           "mimic3": ("#00b894", "^", ":"), "vitaldb": ("#f2a600", "D", "--"), "ctu_ctg": ("#ee7fac", "v", "-")}


def parts_by_class(database, column):
    r = np.load(RESULTS_DIR / f"ends_matplotlib_{database}.npz")["rows"]
    r = r[r[:, 1] == 0]
    values = []
    for lo, hi in zip(BOUNDS, BOUNDS[1:]):
        m = (r[:, 3] >= lo) & (r[:, 3] < hi)
        values.append(100 * r[m, column].mean() if m.sum() >= MIN_COUNT else np.nan)
    return values


def main():
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "axes.edgecolor": "#666666", "axes.linewidth": 0.6})
    image, fields = plt.subplots(1, 2, figsize=(3.5, 1.95), sharex=True, sharey=True)
    for ax, column, title in zip(fields, (4, 5), ("(a) Blank column", "(b) Split ends")):
        for database, (color, marker, line) in STYLES.items():
            ax.plot(range(len(CATEGORIES)), parts_by_class(database, column), color=color, marker=marker, linestyle=line,
                      linewidth=1.0, markersize=2.8, label=NAMES[database])
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylim(-4, 104)
        ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, rotation=90, fontsize=6.5)
        ax.tick_params(length=2)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    fields[0].set_ylabel("gaps visible (%)")
    image.supxlabel("distance between neighbouring samples (pixels)", fontsize=7.5, y=0.11)
    fields[1].legend(frameon=False, fontsize=6, loc="lower right", handlelength=2.2, borderaxespad=0.1,
                      labelspacing=0.3)
    image.tight_layout(w_pad=0.6, rect=(0, 0.015, 1, 1))
    OUTPUT.mkdir(exist_ok=True)
    image.savefig(OUTPUT / "visibility.pdf", bbox_inches="tight", pad_inches=0.02)
    image.savefig(OUTPUT / "visibility.png", dpi=250, bbox_inches="tight", pad_inches=0.02)
    print(f"Figure: {OUTPUT / 'visibility.pdf'}")


if __name__ == "__main__":
    main()
