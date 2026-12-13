"""All 11 methods of the plan, measured on the same real gaps (whole record, 1000 pixels, Matplotlib)."""
import io
import random
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import missingno
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, SEED
from rendering import WIDTH, HEIGHT, draw_matplotlib
from experiments import MAX_RECORDS, save
from measure_gaps import DAY
from visibility_curve import SHORT_NAMES
from compare_displays import Record, draw, columns_per_gap, strip

ROW_IN_HEATMAP = 20

METHODS = [
    ("line_empty", "1. broken line", ""),
    ("bridged", "2. bridged line", ""),
    ("zero", "3. zero instead of a sample", "marked as missing"),
    ("zero_drop", "3. zero instead of a sample", "seen as a drop to zero"),
    ("linear", "4. filling", "linear"),
    ("last_value", "4. filling", "last value"),
    ("mean_fill", "4. filling", "mean value"),
    ("highlighted", "5. marked estimates", "red"),
    ("shade", "6. shaded background", ""),
    ("shade_min", "6. shaded background", "at least 3 pixels"),
    ("matrix", "7. missingness matrix", "missingno, all expected rows"),
    ("matrix_saved", "7. missingness matrix", "missingno, as stored"),
    ("strip_any_part", "8. presence strip", "if anything is missing"),
    ("strip_over_half", "8. presence strip", "if more than half a column"),
    ("day_and_hour", "8. presence strip", "row per day"),
    ("heatmap_record", "9. value heatmap", "row per record, default settings"),
    ("heatmap_merged", "9. value heatmap", "row per record, mean per column"),
    ("heatmap_day", "9. value heatmap", "row per day, default settings"),
    ("duration_classes", "10. distribution of durations", "10 equal classes"),
    ("duration_each", "10. distribution of durations", "a bar for every duration"),
    ("daily_image", "11. daily profile", "median by time of day"),
]


def to_rgb(image):
    out_file = io.BytesIO()
    image.savefig(out_file, format="png", dpi=100)
    plt.close(image)
    return np.asarray(Image.open(io.BytesIO(out_file.getvalue())).convert("RGB")).astype(int)


def blank_canvas(width, height):
    image = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    ax = image.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    return image, ax


def full_grid(z):
    counts = np.zeros(z.times.size, dtype=int)
    for i, count in z.gaps:
        counts[i] = count
    place = np.arange(z.times.size) + np.concatenate(([0], np.cumsum(counts)[:-1]))
    n = z.times.size + int(counts.sum())
    values = np.full(n, np.nan)
    values[place] = z.values
    times = np.interp(np.arange(n), place, z.times)
    ranges = [(int(place[i]) + 1, int(place[i]) + 1 + count) for i, count in z.gaps]
    return times, values, ranges


def filled_ones(times, values, z):
    has = np.isfinite(values)
    previous = np.maximum.accumulate(np.where(has, np.arange(values.size), 0))
    return {"zero": np.where(has, values, 0.0),
            "linear": np.where(has, values, np.interp(times, z.times, z.values)),
            "last_value": values[previous],
            "mean_fill": np.where(has, values, z.values.mean())}


def line_plots(z):
    times, values, _ = full_grid(z)
    series = {"bridged": (z.times, z.values)}
    series.update({name: (times, arr) for name, arr in filled_ones(times, values, z).items()})
    columns = [slice(z.column(z.times[i]), z.column(z.times[i + 1]) + 1) for i, _ in z.gaps]
    counts = {}
    for name, (x, y) in series.items():
        gray = draw_matplotlib(x, y, z.limits)
        no_line = ~(gray < 200).any(axis=0)
        counts[name] = [int(no_line[k].sum()) for k in columns]
        if name == "zero":
            y_min, y_max = z.limits[1]
            row = int(y_max / (y_max - y_min) * HEIGHT)
            to_zero = (gray[row - 2:row + 3] < 200).any(axis=0)
            counts["zero_drop"] = [int(to_zero[k].sum()) for k in columns]
    return counts


def in_pixels(lo, hi, total):
    s = WIDTH / total
    return slice(int(lo * s), min(int(hi * s), WIDTH - 1) + 1)


def matrix_image(values):
    image, ax = blank_canvas(100, WIDTH)
    missingno.matrix(pd.DataFrame({"v": values}), ax=ax, sparkline=False)
    ax.set_axis_off()
    return to_rgb(image)


def white_rows(values):
    return (matrix_image(values) > 200).all(axis=2).any(axis=1)


def matrices(z):
    _, values, ranges = full_grid(z)
    white = white_rows(values)
    complete_values = [int(white[in_pixels(lo, hi, values.size)].sum()) for lo, hi in ranges]

    white = white_rows(z.kept_y)
    saved = []
    for i, _ in z.gaps:
        lo = np.searchsorted(z.kept_x, z.times[i], "right")
        hi = np.searchsorted(z.kept_x, z.times[i + 1], "left")
        has_empty = lo < hi and np.isnan(z.kept_y[lo:hi]).any()
        saved.append(int(white[in_pixels(lo, hi, z.kept_y.size)].sum()) if has_empty else 0)
    return {"matrix": complete_values, "matrix_saved": saved}


def white_in_map(arr, height, **config):
    image, ax = blank_canvas(WIDTH, height)
    ax.imshow(arr, aspect="auto", **config)
    ax.set_axis_off()
    return (to_rgb(image) > 230).all(axis=2)


def aggregate(arr, max_records=WIDTH):
    if arr.size <= max_records:
        return arr
    group = np.arange(arr.size) * max_records // arr.size
    has = np.isfinite(arr)
    totals = np.bincount(group[has], weights=arr[has], minlength=max_records)
    count = np.bincount(group[has], minlength=max_records)
    with np.errstate(invalid="ignore"):
        return totals / count


def heatmaps_by_record(z):
    _, values, ranges = full_grid(z)
    counts = {}
    for name, arr, config in (("heatmap_record", values, {}),
                              ("heatmap_merged", aggregate(values), {"interpolation": "nearest"})):
        white = white_in_map(arr[None, :], ROW_IN_HEATMAP, **config).any(axis=0)
        counts[name] = [int(white[in_pixels(lo, hi, values.size)].sum()) for lo, hi in ranges]
    return counts


def by_days(z):
    times, values, _ = full_grid(z)
    m = int(round(DAY / z.step))
    first = int((times[0] - z.midnight) // DAY)
    last = int((times[-1] - z.midnight) // DAY)
    start = z.midnight + DAY * first
    ax = DAY / m
    start += (times[0] - start) % ax - ax / 2
    when = start + (np.arange((last - first + 1) * m) + 0.5) * ax
    right_edge = np.clip(np.searchsorted(times, when), 1, times.size - 1)
    nearest_value = np.where(when - times[right_edge - 1] <= times[right_edge] - when, right_edge - 1, right_edge)
    arr = values[nearest_value]
    arr[(when < times[0] - z.step / 2) | (when > times[-1] + z.step / 2)] = np.nan
    return arr.reshape(-1, m), start


def parts_by_day(z, m, start):
    panel_width = DAY / m
    all_items = []
    for a, b in z.intervals:
        k0 = int(np.ceil((a - start) / panel_width - 0.5))
        k1 = max(int(np.ceil((b - start) / panel_width - 0.5)) - 1, k0)
        parts = []
        for day in range(k0 // m, k1 // m + 1):
            j0, j1 = max(k0 - day * m, 0), min(k1 - day * m, m - 1)
            lo = int(j0 * WIDTH / m)
            parts.append((day, lo, max(int((j1 + 1) * WIDTH / m), lo + 1)))
        all_items.append(parts)
    return all_items


def mean_by_time_of_day(arr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(arr, axis=0)


def by_day(z):
    arr, start = by_days(z)
    days, m = arr.shape
    parts = parts_by_day(z, m, start)
    white = white_in_map(arr, days * ROW_IN_HEATMAP)
    heatmap = [int(sum(white[d * ROW_IN_HEATMAP + ROW_IN_HEATMAP // 2, lo:hi].sum() for d, lo, hi in gap))
             for gap in parts]

    middle = mean_by_time_of_day(arr)
    x = (np.arange(m) + 0.5) * (DAY / m)
    x = np.concatenate(([x[-1] - DAY], x, [x[0] + DAY]))
    middle = np.concatenate((middle[-1:], middle, middle[:1]))
    no_line = ~(draw_matplotlib(x, middle, ((0.0, DAY), z.limits[1])) < 200).any(axis=0)
    profile = [int(sum(no_line[lo:hi].sum() for _, lo, hi in gap)) for gap in parts]
    return {"heatmap_day": heatmap, "daily_image": profile}


def bar_heights(counts):
    image, ax = blank_canvas(WIDTH, HEIGHT)
    k = counts.size
    ax.bar(np.arange(k), counts, width=0.8, color="black", linewidth=0, antialiased=False)
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(0, counts.max() * 1.05)
    by_midpoint = ((np.arange(k) + 0.5) * WIDTH / k).astype(int)
    return (to_rgb(image)[:, by_midpoint, 0] < 200).sum(axis=0)


def distribution(seconds):
    counts, bounds = np.histogram(seconds, bins=10)
    category = np.clip(np.searchsorted(bounds, seconds, "right") - 1, 0, 9)
    _, place, max_records = np.unique(np.round(seconds, 3), return_inverse=True, return_counts=True)
    return {"duration_classes": list(bar_heights(counts)[category]),
            "duration_each": list(bar_heights(max_records)[place])}


def controls():
    times = np.arange(5000, dtype=float)
    values = 100 + 10 * np.sin(times / 80)
    has = np.ones(5000, dtype=bool)
    has[2000:2500] = False
    z = Record.from_arrays("control", times[has], values[has], 1.0)
    l, m, k = line_plots(z), matrices(z), heatmaps_by_record(z)
    days = np.arange(3 * 1440) * 60.0
    has_day = np.ones(days.size, dtype=bool)
    has_day[1440 + 600:1440 + 720] = False
    day_record = Record.from_arrays("control_day", days[has_day], (100 + 10 * np.sin(days / 4000))[has_day], 60.0)
    d = by_day(day_record)
    checks = [
        ("the bridged and filled lines have no blank column",
         all(l[name][0] == 0 for name in ("bridged", "zero", "linear", "last_value", "mean_fill"))),
        ("zero is seen as a drop", l["zero_drop"][0] >= 90),
        ("the matrix marks about 100 rows out of 1000", abs(m["matrix"][0] - 100) <= 3),
        ("the matrix does not see an omitted row", m["matrix_saved"][0] == 0),
        ("a complete signal gives a matrix without white rows", not white_rows(values).any()),
        ("the heatmap marks about 100 columns", abs(k["heatmap_record"][0] - 100) <= 4),
        ("the merged heatmap marks about 100 columns", abs(k["heatmap_merged"][0] - 100) <= 3),
        ("a complete signal gives a heatmap without white pixels", not white_in_map(values[None, :], 20).any()),
        ("row per day: 2 hours are about 83 columns", abs(d["heatmap_day"][0] - 83) <= 4),
        ("the daily profile does not show a gap on one day", d["daily_image"][0] == 0),
        ("the bar height is proportional", abs(int(bar_heights(np.array([1000, 500]))[1]) - 143) <= 3),
    ]
    for description, ok in checks:
        print(f"  control: {description}: {'ok' if ok else 'NOT OK'}")
    if not all(ok for _, ok in checks):
        sys.exit("the controls did not pass; the measurement is not run")


def subset(records):
    if len(records) > MAX_RECORDS:
        records = random.Random(SEED).sample(records, MAX_RECORDS)
    return records


def samples():
    rows = []
    for database, (load, _, _) in DATABASES.items():
        totals, seconds = defaultdict(list), []
        for z in subset(load()):
            if not z.gaps:
                continue
            parts = [columns_per_gap(z), line_plots(z), matrices(z), heatmaps_by_record(z)]
            if z.times[-1] - z.times[0] >= 2 * DAY:
                parts.append(by_day(z))
            for share_single_sample in parts:
                for name, counts in share_single_sample.items():
                    totals[name].extend(counts)
            seconds.extend(count * z.step for _, count in z.gaps)
        totals.update(distribution(np.array(seconds)))
        for key, method, config in METHODS:
            if totals.get(key):
                k = np.array(totals[key])
                rows.append(dict(key=key, method=method, config=config, database=database, gaps=k.size,
                                   percent_at_least_1=round(float(100 * (k >= 1).mean()), 3),
                                   percent_at_least_3=round(float(100 * (k >= 3).mean()), 3)))
        print(f"  database done: {database}", flush=True)
    save("all_methods.csv", rows)

    for threshold in ("percent_at_least_1", "percent_at_least_3"):
        print(f"\nShare of gaps marked in at least {threshold[-1]} pixel(s), by method and database")
        print(f"{'method':34}{'variant':38}" + "".join(f"{SHORT_NAMES[b]:>11}" for b in DATABASES))
        for key, method, config in METHODS:
            values = {r["database"]: r[threshold] for r in rows if r["key"] == key}
            print(f"{method:34}{config:38}"
                  + "".join(f"{values[b]:10.0f}%" if b in values else f"{'-':>11}" for b in DATABASES))


def gallery():
    records = [z for z in DATABASES["but_cgm"][0]() if any(count * z.step >= 2 * 3600 for _, count in z.gaps)]
    z = max(records, key=lambda a: len(a.gaps))
    times, values, _ = full_grid(z)
    arrays = filled_ones(times, values, z)
    days, _ = by_days(z)

    image, fields = plt.subplots(7, 2, figsize=(22, 18), dpi=100)
    fields = list(fields.flat)

    def panel(title, result=None, **config):
        ax = fields.pop(0)
        ax.set_title(title, fontsize=13)
        if result is not None:
            ax.imshow(result, aspect="auto", **config)
            ax.set_xticks([])
            ax.set_yticks([])
        return ax

    gray = dict(cmap="gray", vmin=0, vmax=255, interpolation="none")
    panel("1. broken line", draw(z, "line_empty").astype(np.uint8), interpolation="none")
    panel("2. bridged line", draw_matplotlib(z.times, z.values, z.limits), **gray)
    for key, title in (("zero", "3. zero instead of a sample"), ("linear", "4a. filling: linear"),
                          ("last_value", "4b. filling: last value"), ("mean_fill", "4c. filling: mean value")):
        panel(title, draw_matplotlib(times, arrays[key], z.limits), **gray)
    panel("5. marked estimates", draw(z, "highlighted").astype(np.uint8), interpolation="none")
    panel("6. shaded background (at least 3 pixels)", draw(z, "shade_min").astype(np.uint8), interpolation="none")
    panel("7. missingness matrix (missingno, rotated: time from left to right)",
          np.rot90(matrix_image(values)).astype(np.uint8), interpolation="none")
    labels = strip(z, "any_part")
    strip_image = np.where(labels[None, :, None], np.array([214, 39, 40]), np.array([210, 210, 210]))
    panel("8. presence strip (red: something is missing)", np.repeat(strip_image, 40, axis=0).astype(np.uint8),
          interpolation="none")
    ax = panel("9. value heatmap, row per day (white: no data)")
    ax.imshow(days, aspect="auto", interpolation="nearest")
    ax.set_ylabel("day")
    ax.set_xticks(np.arange(0, 25, 4) / 24 * days.shape[1], [f"{h} h" for h in range(0, 25, 4)])
    ax = panel("10. distribution of gap durations")
    lengths, max_records = np.unique([count * z.step / 60 for _, count in z.gaps], return_counts=True)
    ax.bar([f"{d:.0f}" for d in lengths], max_records, color="black")
    ax.set_xlabel("duration (minutes)")
    ax.set_ylabel("number of gaps")
    ax = panel("11. daily profile (median by time of day)")
    hours = (np.arange(days.shape[1]) + 0.5) * 24 / days.shape[1]
    ax.plot(hours, mean_by_time_of_day(days), color="black", linewidth=1)
    ax.set_xlim(0, 24)
    ax.set_xlabel("hour of day")
    for remaining in fields:
        remaining.set_axis_off()
    image.suptitle(f"All methods on the same record: BUT CGM {z.name}, "
                   f"{(z.times[-1] - z.times[0]) / DAY:.0f} days, {len(z.gaps)} gaps", fontsize=16)
    image.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    image.savefig(HERE / "figures" / "all_methods.png")
    plt.close(image)
    print(f"Figure: {HERE / 'figures' / 'all_methods.png'}")


def main():
    if "figure" not in sys.argv[1:]:
        controls()
        samples()
    gallery()


if __name__ == "__main__":
    main()
