"""Illustration of the pixel rule: one signal with an artificial gap of 0.5, 1, 2 and 4 pixels."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import SEED, mimic3
from rendering import WIDTH, HEIGHT, limits_of
from experiments import RESULTS_DIR, save
from split_ends import pixels, split
from widths import DARK_THRESHOLD, no_line, draw

STEPS = 4000
DISTANCES = (0.5, 1, 2, 4)
N_PLACES = 200
LIBRARIES = {"mpl_default": "Matplotlib", "plotly_default": "Plotly", "altair_default": "Altair"}
HALF = 12


def full_segment():
    for z in mimic3():
        for values in np.split(z.values, [i + 1 for i, _ in z.gaps]):
            if values.size > STEPS:
                return z, values[:STEPS + 1]
    sys.exit("no segment without gaps is long enough")


def with_a_gap(values, left_edge, steps):
    y = values.copy()
    y[left_edge + 1:left_edge + steps] = np.nan
    return y


def two_measures(gray, x, values, limits, left_edge, steps):
    end = [left_edge, left_edge + steps]
    _, column, row = pixels(x[end], values[end], limits, WIDTH)
    empty = bool(no_line(gray, DARK_THRESHOLD)[column[0]:column[1] + 1].any())
    return empty, empty or split(gray < DARK_THRESHOLD, (row[0], column[0]), (row[1], column[1]))


def measure(x, values, limits):
    places = np.random.default_rng(SEED).integers(100, STEPS - 100, N_PLACES)
    images, rows = {}, []
    for variant, name in LIBRARIES.items():
        full = draw(x, values, limits, WIDTH, variant)
        for distance in DISTANCES:
            steps = round(distance * STEPS / WIDTH)
            left_edge = STEPS // 2 - steps // 2
            if any(two_measures(full, x, values, limits, m, steps)[1] for m in places):
                sys.exit(f"{name}: the measure finds a gap in the complete segment too, the measurement is not valid")
            gray = draw(x, with_a_gap(values, left_edge, steps), limits, WIDTH, variant)
            example = two_measures(gray, x, values, limits, left_edge, steps)
            outcomes = np.array([two_measures(draw(x, with_a_gap(values, m, steps), limits, WIDTH, variant),
                                         x, values, limits, m, steps) for m in places])
            column, ends = 100 * outcomes.mean(axis=0)
            images[variant, distance] = gray
            rows.append(dict(variant=variant, distance_pixels=distance,
                               column_in_example=int(example[0]), split_in_example=int(example[1]), places=N_PLACES,
                               percent_blank_column=round(float(column), 1),
                               percent_split=round(float(ends), 1)))
            print(rows[-1], flush=True)
        images[variant, 0] = full
    return images, rows


def yes_no(value):
    return "yes" if value else "no"


def kept_rows():
    with open(RESULTS_DIR / "fig_pixels.csv", encoding="utf-8") as in_file:
        return [dict(r, distance_pixels=float(r["distance_pixels"]), column_in_example=int(r["column_in_example"]),
                     split_in_example=int(r["split_in_example"]),
                     percent_blank_column=float(r["percent_blank_column"]),
                     percent_split=float(r["percent_split"])) for r in csv.DictReader(in_file)]


def examples_only(x, values, limits):
    images = {}
    for variant in LIBRARIES:
        images[variant, 0] = draw(x, values, limits, WIDTH, variant)
        for distance in DISTANCES:
            steps = round(distance * STEPS / WIDTH)
            images[variant, distance] = draw(x, with_a_gap(values, STEPS // 2 - steps // 2, steps),
                                                 limits, WIDTH, variant)
    return images


def plot_paper(images, rows, signal_row):
    image = plt.figure(figsize=(7.16, 6.6), dpi=250)
    grid = image.add_gridspec(len(LIBRARIES) + 1, len(DISTANCES), height_ratios=[0.8, 1, 1, 1],
                                left=0.05, right=0.99, top=0.99, bottom=0.06, hspace=0.36, wspace=0.12)
    middle = WIDTH // 2
    above = image.add_subplot(grid[0, :])
    above.imshow(images["mpl_default", 0][:150], cmap="gray", vmin=0, vmax=255)
    above.add_patch(Rectangle((middle - HALF, signal_row - HALF), 2 * HALF, 2 * HALF,
                             fill=False, edgecolor="#d62728", linewidth=1.4))
    above.set_xticks([])
    above.set_yticks([])
    per_case = {(r["variant"], r["distance_pixels"]): r for r in rows}
    answer = {1: "yes", 0: "no"}
    for i, (variant, name) in enumerate(LIBRARIES.items()):
        for j, distance in enumerate(DISTANCES):
            ax = image.add_subplot(grid[i + 1, j])
            ax.imshow(images[variant, distance][signal_row - HALF:signal_row + HALF,
                                                     middle - HALF:middle + HALF],
                        cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            r = per_case[variant, distance]
            ax.set_xlabel(f"blank column: {answer[r['column_in_example']]} ({r['percent_blank_column']:.0f}%)\n"
                            f"split ends: {answer[r['split_in_example']]} ({r['percent_split']:.0f}%)",
                            fontsize=7)
            if i == 0:
                ax.set_title(f"{distance:g} px", fontsize=9)
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
    path = HERE.parent / "paper_figures"
    path.mkdir(exist_ok=True)
    image.savefig(path / "pixels_paper.png")
    plt.close(image)
    print(f"Figure: {path / 'pixels_paper.png'}")


def plot_compact(images, rows, signal_row):
    middle = WIDTH // 2
    crops = {k: s[signal_row - HALF:signal_row + HALF, middle - HALF:middle + HALF]
                for k, s in images.items() if k[1]}
    dark_rows = np.flatnonzero(np.any([(i < DARK_THRESHOLD).any(axis=1) for i in crops.values()], axis=0))
    above, below = max(dark_rows[0] - 2, 0), min(dark_rows[-1] + 3, 2 * HALF)
    height = (below - above) / (2 * HALF)
    image = plt.figure(figsize=(3.5, 3 * (0.78 * height + 0.27) + 0.2))
    grid = image.add_gridspec(len(LIBRARIES), len(DISTANCES), left=0.065, right=0.995,
                                top=1 - 0.19 / image.get_figheight(), bottom=0.27 / image.get_figheight(),
                                hspace=0.42, wspace=0.08)
    per_case = {(r["variant"], r["distance_pixels"]): r for r in rows}
    answer = {1: "yes", 0: "no"}
    for i, (variant, name) in enumerate(LIBRARIES.items()):
        for j, distance in enumerate(DISTANCES):
            ax = image.add_subplot(grid[i, j])
            ax.imshow(crops[variant, distance][above:below], cmap="gray", vmin=0, vmax=255,
                        interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            r = per_case[variant, distance]
            ax.set_xlabel(f"blank: {answer[r['column_in_example']]} ({r['percent_blank_column']:.0f}%)\n"
                            f"split: {answer[r['split_in_example']]} ({r['percent_split']:.0f}%)",
                            fontsize=6, labelpad=2, linespacing=1.1)
            if i == 0:
                ax.set_title(f"{distance:g} px", fontsize=7.5, pad=3)
            if j == 0:
                ax.set_ylabel(name, fontsize=7.5, labelpad=2)
    path = HERE.parent / "paper_figures"
    path.mkdir(exist_ok=True)
    image.savefig(path / "pixels_compact.pdf", dpi=600)
    image.savefig(path / "pixels_compact.png", dpi=250)
    plt.close(image)
    print(f"Figure: {path / 'pixels_compact.pdf'}")


def plot(images, rows, signal_row, minutes):
    image = plt.figure(figsize=(7.2, 8.4), dpi=200)
    grid = image.add_gridspec(len(LIBRARIES) + 1, len(DISTANCES), height_ratios=[1.25, 1, 1, 1],
                                left=0.07, right=0.98, top=0.96, bottom=0.105, hspace=0.42, wspace=0.12)
    middle = WIDTH // 2

    above = image.add_subplot(grid[0, :])
    above.imshow(images["mpl_default", 0], cmap="gray", vmin=0, vmax=255)
    above.add_patch(Rectangle((middle - HALF, signal_row - HALF), 2 * HALF, 2 * HALF,
                             fill=False, edgecolor="#d62728", linewidth=1.4))
    above.set_title(f"The whole segment without gaps (heart rate, {minutes:.0f} minutes), chart {WIDTH} pixels wide.\n"
                   "The red square is the part enlarged below.", fontsize=9)
    above.set_xticks([])
    above.set_yticks([])

    per_case = {(r["variant"], r["distance_pixels"]): r for r in rows}
    for i, (variant, name) in enumerate(LIBRARIES.items()):
        for j, distance in enumerate(DISTANCES):
            ax = image.add_subplot(grid[i + 1, j])
            crop = images[variant, distance][signal_row - HALF:signal_row + HALF,
                                                   middle - HALF:middle + HALF]
            ax.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            r = per_case[variant, distance]
            ax.set_xlabel(f"blank column: {yes_no(r['column_in_example'])} ({r['percent_blank_column']:.0f} %)\n"
                            f"split ends: {yes_no(r['split_in_example'])} ({r['percent_split']:.0f} %)",
                            fontsize=7.5)
            if i == 0:
                title = f"{distance:g}".replace(".", ",") + (" pixel" if distance == 1 else " pixels")
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(name, fontsize=10)
    image.text(0.5, 0.01, "Blank column: a whole pixel column without the line between the two neighbouring samples.\n"
                          "Split ends: the line does not connect the two ends, also when there is no such column.\n"
                          f"'Yes' and 'no' refer to the example shown, and the percentage is over {N_PLACES} random places "
                          "in the same segment.", ha="center", fontsize=8, linespacing=1.4)
    (HERE / "figures").mkdir(exist_ok=True)
    image.savefig(HERE / "figures" / "pixels.png")
    plt.close(image)
    print(f"Figure: {HERE / 'figures' / 'pixels.png'}")


def main():
    import kaleido

    z, values = full_segment()
    x = np.arange(values.size) * z.step
    limits = limits_of(x, values)
    print(f"record {z.name}, step {z.step:g} s, values from {values.min():.0f} to {values.max():.0f}")
    lowest, highest = limits[1]
    signal_row = int((highest - values[STEPS // 2]) / (highest - lowest) * HEIGHT)
    in_english = sys.argv[1:] in (["paper"], ["compact"])
    kaleido.start_sync_server(silence_warnings=True)
    try:
        images, rows = (examples_only(x, values, limits), kept_rows()) if in_english \
            else measure(x, values, limits)
    finally:
        kaleido.stop_sync_server(silence_warnings=True)
    if in_english:
        (plot_compact if sys.argv[1] == "compact" else plot_paper)(images, rows, signal_row)
        return
    save("fig_pixels.csv", rows)
    plot(images, rows, signal_row, x[-1] / 60)


if __name__ == "__main__":
    main()
