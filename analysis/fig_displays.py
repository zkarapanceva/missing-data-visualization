"""Paper figure: the same numbers as in fig_displays_points.py, as a coloured table in one column."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from latex_tables import DATABASES, read_results
from fig_displays_points import ROWS

OUTPUT = HERE.parent / "paper_figures"
LIMIT = 10
HEADERS = {"but_cgm": "BUT\nCGM", "big_ideas": "BIG\nIDEAs", "eicu": "eICU", "mimic3": "MIMIC\nIII",
             "vitaldb": "Vital\nDB", "ctu_ctg": "CTU\nUHB"}
PALETTE = LinearSegmentedColormap.from_list("blue", ["#f2f6fc", "#8fb8ec", "#257de0", "#12467f"])
GAP_SPACE = 0.3


def main():
    r = {(x["method"], x["database"]): x for x in read_results("confidence.csv") + read_results("ends_display.csv") + read_results("strip_display.csv")}
    plt.rcParams.update({"font.size": 6.5, "pdf.fonttype": 42})
    image = plt.figure(figsize=(3.5, 2.45))
    ax = image.add_axes((0.42, 0.005, 0.578, 0.895))
    y, labels, places = 0.0, [], []
    for row in ROWS:
        if row is None:
            y += GAP_SPACE
            continue
        method, name = row
        for column, database in enumerate(DATABASES):
            x = r.get((method, database))
            if x is None:
                ax.text(column + 0.5, y + 0.5, "n/a", ha="center", va="center", color="#777777", style="italic")
                continue
            p = float(x["percent"])
            wide = (float(x["upper"]) - float(x["lower"])) / 2 > LIMIT
            ax.add_patch(Rectangle((column + 0.02, y + 0.04), 0.96, 0.92, facecolor=PALETTE(p / 100), linewidth=0))
            ax.text(column + 0.5, y + 0.5, f"{p:.0f}" + ("*" if wide else ""), ha="center", va="center",
                      color="white" if p > 55 else "#191919")
        labels.append(name)
        places.append(y + 0.5)
        y += 1
    ax.set_xlim(0, len(DATABASES))
    ax.set_ylim(y, 0)
    ax.set_xticks([k + 0.5 for k in range(len(DATABASES))], [HEADERS[b] for b in DATABASES])
    ax.xaxis.tick_top()
    ax.set_yticks(places, labels)
    ax.tick_params(length=0, pad=2)
    ax.spines[:].set_visible(False)
    OUTPUT.mkdir(exist_ok=True)
    image.savefig(OUTPUT / "displays_heatmap.pdf")
    image.savefig(OUTPUT / "displays_heatmap.png", dpi=250)
    print(f"Figure: {OUTPUT / 'displays_heatmap.pdf'}")


if __name__ == "__main__":
    main()
