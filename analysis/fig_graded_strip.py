"""Paper figure: one record as a line chart with four ways of marking missing data."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import but_cgm
from rendering import WIDTH
from graded_strip import share_per_column
from widths import draw

RECORD_ID = "154001"
RED = "#d62728"
COMPACT_COLUMNS = WIDTH // 2


def plot_compact(z, line, rows, scale):
    short_names = ("Band \u2265 3 px", "Any part", "> half", "Graded")
    image, fields = plt.subplots(len(rows) + 1, 1, figsize=(3.5, 1.75),
                                  gridspec_kw=dict(height_ratios=[4, 1, 1, 1, 1], hspace=0.22,
                                                   left=0.175, right=0.995, top=0.99, bottom=0.085))
    fields[0].imshow(line[:, :COMPACT_COLUMNS], cmap="gray", vmin=0, vmax=255, aspect="auto",
                      interpolation="antialiased")
    fields[0].set_ylabel("Line", rotation=0, ha="right", va="center", fontsize=6.5, labelpad=2)
    for ax, title, (_, values) in zip(fields[1:], short_names, rows):
        ax.imshow(np.repeat(values[None, :COMPACT_COLUMNS], 8, axis=0), cmap=scale, vmin=0, vmax=1, aspect="auto",
                    interpolation="nearest")
        ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=6.5, labelpad=2)
    for ax in fields:
        ax.set_xticks([])
        ax.set_yticks([])
    days = COMPACT_COLUMNS * z.column_width / 86400
    count = sum(z.column(z.times[i]) < COMPACT_COLUMNS for i, _ in z.gaps)
    fields[-1].set_xlabel(f"first {days:.1f} days of the record; one pixel column = "
                           f"{z.column_width / 60:.0f} min", fontsize=6.5, labelpad=2)
    folder = HERE.parent / "paper_figures"
    image.savefig(folder / "graded_strip_compact.pdf", dpi=600)
    image.savefig(folder / "graded_strip_compact.png", dpi=300)
    print(f"Figure: {folder / 'graded_strip_compact.pdf'}; days {days:.2f}, gaps in the window {count} of {len(z.gaps)}")


def main():
    z = next(z for z in but_cgm() if z.name == RECORD_ID)
    f = share_per_column(z)
    shade = np.zeros(WIDTH, dtype=bool)
    for a, b in z.intervals:
        a2, b2 = z.widened(a, b)
        shade[z.column(a2):z.column(b2) + 1] = True
    line = draw(z.empty_x, z.empty_y, z.limits, WIDTH, "mpl_1px")
    table_rows = np.nonzero((line < 200).any(axis=1))[0]
    line = line[max(table_rows.min() - 6, 0):table_rows.max() + 7]
    rows = (("Band, at least 3 px", shade.astype(float)), ("Strip: any part missing", (f > 0).astype(float)),
              (r"Strip: $>$ half missing", (f > 0.5).astype(float)), ("Graded strip: shade = share missing", f))
    scale = LinearSegmentedColormap.from_list("red", ["white", RED])
    plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42})
    if sys.argv[1:] == ["compact"]:
        plot_compact(z, line, rows, scale)
        return
    image, fields = plt.subplots(len(rows) + 1, 1, figsize=(7.16, 3.3), dpi=300,
                                  gridspec_kw=dict(height_ratios=[3.2, 1, 1, 1, 1], hspace=0.28))
    fields[0].imshow(line, cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="nearest")
    fields[0].set_ylabel("Line with\nbreaks", rotation=0, ha="right", va="center", fontsize=7.5)
    for ax, (title, values) in zip(fields[1:], rows):
        ax.imshow(np.repeat(values[None, :], 8, axis=0), cmap=scale, vmin=0, vmax=1, aspect="auto",
                    interpolation="nearest")
        ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=7.5)
    for ax in fields:
        ax.set_xticks([])
        ax.set_yticks([])
    fields[-1].set_xlabel(f"Nine days of glucose (BUT CGM record {RECORD_ID}), one pixel column = {z.column_width / 60:.0f} min; "
                           f"{len(z.gaps)} gaps", fontsize=7.5)
    folder = HERE.parent / "paper_figures"
    folder.mkdir(exist_ok=True)
    image.savefig(folder / "graded_strip.pdf", bbox_inches="tight")
    image.savefig(folder / "graded_strip.png", bbox_inches="tight")
    print(f"Figure: {folder / 'graded_strip.pdf'}; gaps {len(z.gaps)}, column {z.column_width / 60:.1f} min")


if __name__ == "__main__":
    main()
