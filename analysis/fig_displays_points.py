"""Paper figure: the display results as a dot chart with 95 % intervals."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from latex_tables import DATABASES, NAMES, read_results

OUTPUT = HERE.parent / "paper_figures"
BLUE, GRID_GRAY, TEXT_COLOR = "#257de0", "#dddddd", "#191919"
ROWS = (("line_empty", "Line with break, blank column"), ("line_split", "Line with break, split ends"), None,
          ("highlighted", "Line with estimate in red"), ("shade", "Shaded band"),
          ("matrix", "missingno, all expected rows"), ("matrix_saved", "missingno, as stored"), None,
          ("strip_over_half", "Presence strip, half"), ("strip_25", "Graded strip, shade > 25%"),
          ("strip_10", "Graded strip, shade > 10%"), None,
          ("heatmap_record", "Value heatmap"), ("heatmap_day", "Value heatmap by day"),
          ("day_and_hour", "Presence by day"))


def main():
    r = {(x["method"], x["database"]): x for x in read_results("confidence.csv") + read_results("ends_display.csv") + read_results("strip_display.csv")}
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": "#666666", "axes.linewidth": 0.5})
    image, fields = plt.subplots(1, len(DATABASES), figsize=(7.16, 3.25), sharey=True,
                                  gridspec_kw=dict(wspace=0.24, left=0.23, right=0.995, top=0.90, bottom=0.14))
    places, labels = [], []
    for n, row in enumerate(ROWS):
        if row is not None:
            places.append(n)
            labels.append(row[1])
    for ax, database in zip(fields, DATABASES):
        for n, row in enumerate(ROWS):
            if row is None:
                continue
            x = r.get((row[0], database))
            if x is None:
                ax.text(50, n, "n/a", ha="center", va="center", fontsize=6, color="#777777", style="italic")
                continue
            p, d, g = float(x["percent"]), float(x["lower"]), float(x["upper"])
            ax.plot([d, g], [n, n], color=BLUE, linewidth=1.1, solid_capstyle="round", zorder=2)
            ax.plot(p, n, "o", color=BLUE, markersize=3.6, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.set_xlim(-6, 106)
        ax.set_xticks([0, 50, 100])
        ax.set_title(NAMES[database], fontsize=7.5, color=TEXT_COLOR, pad=4)
        ax.grid(axis="x", color=GRID_GRAY, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, labelsize=6.5)
        for n, row in enumerate(ROWS):
            if row is None:
                ax.axhline(n, color="#bbbbbb", linewidth=0.5)
    fields[0].set_yticks(places, labels)
    fields[0].set_ylim(len(ROWS) - 0.4, -0.6)
    image.supxlabel("gaps that leave a trace (%), 1,000-pixel chart of the whole record; bars: 95% interval over records",
                    fontsize=7, y=0.01)
    OUTPUT.mkdir(exist_ok=True)
    image.savefig(OUTPUT / "displays_points.pdf")
    image.savefig(OUTPUT / "displays_points.png", dpi=250)
    print(f"Figure: {OUTPUT / 'displays_points.pdf'}")


if __name__ == "__main__":
    main()
