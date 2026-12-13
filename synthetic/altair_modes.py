"""What Altair does with an empty value, depending on the `invalid` setting of the line."""
import csv
import io
from pathlib import Path

import altair as alt
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rendering import WIDTH, HEIGHT, altair_spec, draw_altair, draw_altair_spec, limits_of, to_gray
from image_metrics import blank_columns, differing_pixels
from gaps import with_a_gap
from signals import SIGNALS

CONFIGS = {
    "not set": {},
    "break-paths-show-domains": {"invalid": "break-paths-show-domains"},
    "break-paths-filter-domains": {"invalid": "break-paths-filter-domains"},
    "filter": {"invalid": "filter"},
    "show": {"invalid": "show"},
    "null": {"invalid": None},
}
RESULTS_DIR = Path(__file__).parent / "results"


def drop_to_zero(image, limits, lo, hi):
    y_min, y_max = limits[1]
    zero_row = int((y_max - 0) / (y_max - y_min) * HEIGHT)
    return bool((image[max(zero_row - 4, 0):zero_row + 4, lo + 3:hi - 3] < 200).any())


def check_render_path(times, values, limits):
    rows = [{"t": float(t), "v": float(v)} for t, v in zip(times, values)]
    description = altair_spec(limits, WIDTH, HEIGHT, strokeWidth=1)
    chart = alt.Chart.from_dict({**description, "data": {"values": rows}})
    out_file = io.BytesIO()
    chart.save(out_file, format="png")
    return differing_pixels(to_gray(out_file.getvalue()), draw_altair(times, values, limits))


def plot_examples(times, values, limits, start, length):
    examples = {"default (not set): the line is broken": {},
               "invalid=\"filter\": the line bridges the gap": {"invalid": "filter"},
               "invalid=\"show\": the empty value is drawn as 0": {"invalid": "show"}}
    x, y = with_a_gap(times, values, start, length, "empty")
    image, fields = plt.subplots(len(examples), 1, figsize=(10, 7), dpi=110)
    for ax, (title, setting) in zip(fields, examples.items()):
        gray = draw_altair_spec(altair_spec(limits, WIDTH, HEIGHT, **setting), x, y)
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255, aspect="auto")
        ax.set_title(title, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    image.tight_layout()
    (Path(__file__).parent / "figures").mkdir(exist_ok=True)
    image.savefig(Path(__file__).parent / "figures" / "altair_modes.png")
    plt.close(image)


def main():
    times, values = SIGNALS["glucose"][0]()
    limits = limits_of(times, values)
    print(f"Altair {alt.__version__}; difference between the two rendering paths: "
          f"{check_render_path(times, values, limits)} pixels")

    length = times.size // 5
    start = 2 * length
    lo = int((times[start] - times[0]) / (times[-1] - times[0]) * WIDTH)
    hi = int((times[start + length] - times[0]) / (times[-1] - times[0]) * WIDTH)
    rows = []
    for name, setting in CONFIGS.items():
        def draw(record):
            x, y = with_a_gap(times, values, start, length, record)
            return draw_altair_spec(altair_spec(limits, WIDTH, HEIGHT, strokeWidth=1, **setting), x, y)

        empty, omitted = draw("empty"), draw("omitted")
        rows.append(dict(invalid=name, blank_columns_empty_value=blank_columns(empty),
                           drop_to_zero="yes" if drop_to_zero(empty, limits, lo, hi) else "no",
                           diff_from_omitted_row=differing_pixels(empty, omitted),
                           blank_columns_omitted_row=blank_columns(omitted)))

    plot_examples(times, values, limits, start, length)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "altair_modes.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nThe gap covers about {hi - lo} columns.")
    print(f"{'invalid':28}{'blank columns':>15}{'drop to 0':>10}{'diff. from omitted row':>26}{'omitted row':>15}")
    for r in rows:
        print(f"{r['invalid']:28}{r['blank_columns_empty_value']:15}{r['drop_to_zero']:>10}"
              f"{r['diff_from_omitted_row']:26}{r['blank_columns_omitted_row']:15}")


if __name__ == "__main__":
    main()
