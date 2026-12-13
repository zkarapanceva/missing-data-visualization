"""Paper figure: the same segment with the same missing interval, shown in eight ways."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import but_cgm

OUTPUT = HERE.parent / "paper_figures"
WINDOW, BLOCK, BEFORE = 96, 24, 36
BLACK, GRAY, RED, PINK = "#191919", "#a8a8a8", "#d62728", "#f6c8d3"
TARGET_PEAK = 1.1


def find_segment():
    best = None
    for z in but_cgm():
        std_dev, middle = float(np.std(z.values)), float(np.mean(z.values))
        for start in range(0, z.times.size - WINDOW, 12):
            chunk = z.times[start:start + WINDOW]
            if np.diff(chunk).max() > 1.5 * z.step:
                continue
            v = z.values[start:start + WINDOW]
            before, after = v[BEFORE - 1], v[BEFORE + BLOCK]
            linear = np.linspace(before, after, BLOCK + 2)[1:-1]
            peak = (v[BEFORE:BEFORE + BLOCK] - linear).max() / std_dev
            if abs(before - middle) < 0.6 * std_dev or abs(before - after) < 0.4 * std_dev:
                continue
            score = abs(peak - TARGET_PEAK)
            if best is None or score < best[0]:
                best = (score, z, start, peak)
    return best


def main():
    score, z, p, peak = find_segment()
    t = (z.times[p:p + WINDOW] - z.times[p]) / 3600
    v = z.values[p:p + WINDOW].copy()
    middle = float(np.mean(z.values))
    removed = np.zeros(WINDOW, dtype=bool)
    removed[BEFORE:BEFORE + BLOCK] = True
    before, after = v[BEFORE - 1], v[BEFORE + BLOCK]

    def with_block(name):
        y = v.copy()
        if name == "blank":
            y[removed] = np.nan
        elif name == "zero":
            y[removed] = 0
        elif name == "linear":
            y[removed] = np.linspace(before, after, BLOCK + 2)[1:-1]
        elif name == "last_obs":
            y[removed] = before
        elif name == "middle":
            y[removed] = middle
        return y

    t_remaining, v_remaining = t[~removed], v[~removed]
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": "#666666", "axes.linewidth": 0.5})
    image, fields = plt.subplots(1, 8, figsize=(7.16, 1.45), sharex=True, sharey=True,
                                  gridspec_kw=dict(wspace=0.1, left=0.05, right=0.997, top=0.87, bottom=0.24))
    largest_value = float(v.max())
    titles = ("(a) Break", "(b) Bridged", "(c) Zero", "(d) Linear", "(e) Last value", "(f) Mean",
               "(g) Red estimate", "(h) Band")
    for ax, title in zip(fields.flat, titles):
        ax.plot(t[removed], v[removed], color=GRAY, linewidth=1.0, zorder=1)
        ax.set_title(title, fontsize=7, loc="left", pad=3)
    a, b, c, d, e, f, g, h = fields.flat
    a.plot(t, with_block("blank"), color=BLACK, linewidth=0.9, zorder=2)
    b.plot(t_remaining, v_remaining, color=BLACK, linewidth=0.9, zorder=2)
    c.plot(t, with_block("zero"), color=BLACK, linewidth=0.9, zorder=2)
    d.plot(t, with_block("linear"), color=BLACK, linewidth=0.9, zorder=2)
    e.plot(t, with_block("last_obs"), color=BLACK, linewidth=0.9, zorder=2)
    f.plot(t, with_block("middle"), color=BLACK, linewidth=0.9, zorder=2)
    g.plot(t, with_block("blank"), color=BLACK, linewidth=0.9, zorder=2)
    g.plot(t[BEFORE - 1:BEFORE + BLOCK + 1], np.r_[before, with_block("linear")[removed], after], color=RED, linewidth=0.9,
           zorder=3)
    h.axvspan(t[BEFORE - 1], t[BEFORE + BLOCK], color=PINK, linewidth=0, zorder=0)
    h.plot(t, with_block("blank"), color=BLACK, linewidth=0.9, zorder=2)
    for ax in fields.flat:
        ax.set_ylim(-0.05 * largest_value, 1.1 * largest_value)
        ax.set_xlim(t[0], t[-1])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, labelsize=6.5)
        ax.plot([t[BEFORE], t[BEFORE + BLOCK - 1]], [-0.05 * largest_value] * 2, color="#666666", linewidth=2.2,
                  solid_capstyle="butt", clip_on=False, zorder=4)
    fields[0].set_xticks([0, 2, 4, 6])
    fields[0].set_ylabel("glucose (mmol/L)", fontsize=7)
    image.supxlabel("hours", fontsize=7, y=0.01)
    OUTPUT.mkdir(exist_ok=True)
    image.savefig(OUTPUT / "same_series.pdf")
    image.savefig(OUTPUT / "same_series.png", dpi=250)
    print(f"Figure: {OUTPUT / 'same_series.pdf'}; record {z.name}, start {p}, peak above linear {peak:.2f} SD")


if __name__ == "__main__":
    main()
