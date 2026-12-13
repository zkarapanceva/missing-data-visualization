"""How many of the real gaps each display marks (whole record, 1000-pixel area)."""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from rendering import WIDTH, DPI, HEIGHT, limits_of
from measure_gaps import STEP, DAY, DATA_DIR, find_gaps, with_empties, load, save

RED = (1.0, 0.0, 0.0)
PINK = (1.0, 0.7, 0.7)
DISPLAYS = {
    "line_saved": "line, as stored (omitted rows)",
    "line_empty": "line with NaN",
    "highlighted": "estimates highlighted in red",
    "shade": "shaded background",
    "shade_min": "shaded background, at least 3 pixels",
    "strip_any_part": "presence strip: column marked if anything is missing",
    "strip_over_half": "presence strip: if more than half a column is missing",
    "strip_middle": "presence strip: by the middle of the column",
    "day_and_hour": "presence by day and hour (one row per day)",
    "daily_profile": "daily profile (all days in one)",
}


class Record:

    def __init__(self, file):
        start, times, values = load(file)
        midnight = -(start.hour * 3600 + start.minute * 60 + start.second)
        self.set_up(file.name.split("_")[0], times, values, STEP, midnight)

    @classmethod
    def from_arrays(cls, name, times, values, step, midnight=0.0, sentinel=None):
        record = cls.__new__(cls)
        record.set_up(name, times, values, step, midnight, sentinel)
        return record

    def set_up(self, name, times, values, step, midnight, sentinel=None):
        self.name, self.step, self.midnight, self.sentinel = name, float(step), float(midnight), sentinel
        self.kept_x, self.kept_y = times, values
        valid = np.isfinite(values) if sentinel is None else np.isfinite(values) & (values != sentinel)
        self.times, self.values = times[valid], values[valid]
        self.gaps = find_gaps(self.times, self.step)
        self.empty_x, self.empty_y = with_empties(self.times, self.values, self.gaps)
        self.limits = limits_of(self.times, self.values)
        self.column_width = (self.times[-1] - self.times[0]) / WIDTH
        self.intervals = [(self.times[i] + self.step / 2, self.times[i + 1] - self.step / 2)
                          for i, _ in self.gaps]

    def column(self, t):
        return int(np.clip((t - self.times[0]) / self.column_width, 0, WIDTH - 1))

    def widened(self, a, b):
        half = max(b - a, 3 * self.column_width) / 2
        middle = (a + b) / 2
        return middle - half, middle + half


def draw(record, config, height=HEIGHT):
    with plt.rc_context({"path.simplify": False}):
        image = plt.figure(figsize=(WIDTH / DPI, height / DPI), dpi=DPI)
        ax = image.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        if config.startswith("shade"):
            for a, b in record.intervals:
                if config == "shade_min":
                    a, b = record.widened(a, b)
                ax.axvspan(a, b, color=PINK, linewidth=0, antialiased=False)
        x, y = (record.kept_x, record.kept_y) if config == "line_saved" else (record.empty_x, record.empty_y)
        ax.plot(x, y, color="black", linewidth=72 / DPI, antialiased=False, solid_capstyle="butt")
        if config == "highlighted":
            segments = [[(record.times[i], record.values[i]), (record.times[i + 1], record.values[i + 1])]
                        for i, _ in record.gaps]
            ax.add_collection(LineCollection(segments, colors=[RED], linewidths=72 / DPI,
                                               antialiaseds=False, capstyle="butt"))
        ax.set_xlim(*record.limits[0])
        ax.set_ylim(*record.limits[1])
        out_file = io.BytesIO()
        image.savefig(out_file, format="png", dpi=DPI)
        plt.close(image)
    return np.asarray(Image.open(io.BytesIO(out_file.getvalue())).convert("RGB")).astype(int)


def column_labels(image, config):
    r, g, b = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    if config.startswith("line"):
        return ~((r + g + b) < 3 * 200).any(axis=0)
    if config == "highlighted":
        return ((r > 200) & (g < 80) & (b < 80)).any(axis=0)
    return ((r > 240) & (g > 150) & (g < 210) & (b > 150) & (b < 210)).any(axis=0)


def strip(record, rule):
    width = record.column_width
    left_ones = record.times[0] + width * np.arange(WIDTH)
    missing = np.zeros(WIDTH)
    by_midpoint = np.zeros(WIDTH, dtype=bool)
    for a, b in record.intervals:
        missing += np.clip(np.minimum(b, left_ones + width) - np.maximum(a, left_ones), 0, None)
        by_midpoint |= (left_ones + width / 2 >= a) & (left_ones + width / 2 < b)
    if rule == "any_part":
        return missing > 0
    if rule == "over_half":
        return missing > width / 2
    return by_midpoint


def columns_per_gap(record):
    counts = {name: [] for name in DISPLAYS}
    for config in ("line_saved", "line_empty", "highlighted", "shade", "shade_min"):
        labels = column_labels(draw(record, config), config)
        for (i, _), (a, b) in zip(record.gaps, record.intervals):
            if config == "shade_min":
                a, b = record.widened(a, b)
            elif config != "shade":
                a, b = record.times[i], record.times[i + 1]
            counts[config].append(int(labels[record.column(a):record.column(b) + 1].sum()))

    for rule in ("any_part", "over_half", "middle"):
        labels = strip(record, rule)
        counts[f"strip_{rule}"] = [int(labels[record.column(a):record.column(b) + 1].sum()) for a, b in record.intervals]

    if record.times[-1] - record.times[0] < 2 * DAY:
        del counts["day_and_hour"], counts["daily_profile"]
        return counts

    s = DAY / WIDTH
    counts["day_and_hour"] = [int(np.ceil((b - record.midnight) / s - 0.5) - np.ceil((a - record.midnight) / s - 0.5))
                            for a, b in record.intervals]

    c = record.step
    places = (((record.times - record.midnight) % DAY) // c).astype(int)
    present = np.bincount(places, minlength=int(DAY // c)) > 0
    for i, count in record.gaps:
        when = record.times[i] + c * np.arange(1, count + 1)
        empties = int((~present[(((when - record.midnight) % DAY) // c).astype(int)]).sum())
        counts["daily_profile"].append(int(round(empties * WIDTH / (DAY / c))))
    return counts


def color_comparison():
    rows = []
    for name in ("viridis", "plasma", "coolwarm", "YlOrRd", "Blues", "Reds", "Greys"):
        lowest = np.array(plt.get_cmap(name)(0.0)[:3]) * 255
        rows.append(dict(color_scale=name, distance_from_white=round(float(np.linalg.norm(255 - lowest)), 1)))
    return rows


def main():
    records = [Record(d) for d in sorted(DATA_DIR.glob("*_CGM.csv"))]
    all_items = {name: [] for name in DISPLAYS}
    lengths = []
    for record in records:
        if not record.gaps:
            continue
        for name, counts in columns_per_gap(record).items():
            all_items[name].extend(counts)
        lengths.extend(b for _, b in record.gaps)
    lengths = np.array(lengths)

    rows = []
    print(f"Gaps: {lengths.size} (of a single sample: {(lengths == 1).sum()})\n")
    print(f"{'display':66} {'>=1 column':>10} {'>=3 columns':>10} {'single sample, >=1':>16}")
    for name, description in DISPLAYS.items():
        k = np.array(all_items[name])
        row = dict(display=name, description=description, percent_at_least_1=round(100 * (k >= 1).mean(), 1),
                   percent_at_least_3=round(100 * (k >= 3).mean(), 1),
                   percent_single_sample_at_least_1=round(100 * (k[lengths == 1] >= 1).mean(), 1))
        rows.append(row)
        print(f"{description:66} {row['percent_at_least_1']:9.1f}% {row['percent_at_least_3']:9.1f}% "
              f"{row['percent_single_sample_at_least_1']:15.1f}%")
    save("displays.csv", rows)

    palette = color_comparison()
    save("colors.csv", palette)
    print("\nHeatmap: distance between the white empty cell and the colour of the lowest value (0 = same)")
    for row in palette:
        print(f"  {row['color_scale']:10} {row['distance_from_white']}")


if __name__ == "__main__":
    main()
