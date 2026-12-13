"""The same three experiments on every selected database."""
import csv
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, SEED
from compare_processing import by_smoothing, by_grid, by_downsampling, blank_on_chart
from compare_displays import DISPLAYS, columns_per_gap

RESULTS_DIR = HERE / "results" / "databases"
MAX_RECORDS = 100
ARTIFICIAL = 1000


def save(name, rows):
    if not rows:
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / name, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percent(fraction, total):
    return round(float(100 * fraction / total), 2) if total else 0.0


def characteristics(records):
    lengths, seconds, steps = [], [], []
    lost = empties = sentinels = expected_ones = 0
    longest_complete, per_record = [], []
    for z in records:
        counts = [b for _, b in z.gaps]
        lengths += counts
        seconds += [b * z.step for b in counts]
        steps.append(z.step)
        per_record.append(len(counts))
        lost += sum(counts)
        expected_ones += z.times.size + sum(counts)
        within_range = (z.kept_x >= z.times[0]) & (z.kept_x <= z.times[-1])
        y = z.kept_y[within_range]
        empties += int(np.isnan(y).sum())
        if z.sentinel is not None:
            sentinels += int((y == z.sentinel).sum())
        bounds = [0] + [i + 1 for i, _ in z.gaps] + [z.times.size]
        longest_complete.append(max(z.times[b - 1] - z.times[a] for a, b in zip(bounds, bounds[1:])))
    quantile = lambda arr, k: round(float(np.percentile(arr, k)), 2) if arr else 0.0
    omitted_rows = max(lost - empties - sentinels, 0)
    return dict(
        records=len(records), step_s=round(float(np.median(steps)), 3), gaps=len(lengths),
        gaps_per_record_median=float(np.median(per_record)),
        percent_missing=percent(lost, expected_ones),
        gap_median_s=quantile(seconds, 50), gap_p90_s=quantile(seconds, 90), gap_p99_s=quantile(seconds, 99),
        percent_one_sample_gaps=percent(sum(d == 1 for d in lengths), len(lengths)),
        recorded_as_omitted_row=percent(omitted_rows, lost), recorded_as_empty=percent(empties, lost),
        recorded_as_sentinel=percent(sentinels, lost),
        longest_complete_h_median=round(float(np.median(longest_complete)) / 3600, 2),
    )


def displays(records):
    all_items = {name: [] for name in DISPLAYS}
    for z in records:
        if z.gaps:
            for name, counts in columns_per_gap(z).items():
                all_items[name].extend(counts)
    rows = []
    for name, counts in all_items.items():
        if counts:
            k = np.array(counts)
            rows.append(dict(display=name, gaps=k.size, percent_at_least_1=percent((k >= 1).sum(), k.size),
                               percent_at_least_3=percent((k >= 3).sum(), k.size)))
    return rows


def processing_rows(records):
    with_gaps = [z for z in records if z.gaps]
    long_records = [z for z in with_gaps if z.times.size > 2000]
    rows = []
    cases = [(f"grid of {m} steps", by_grid, m, with_gaps) for m in (3, 12)]
    cases += [(f"moving mean of {m} steps", by_smoothing, m, with_gaps) for m in (3, 12)]
    cases += [(f"downsampling {name}", by_downsampling, name, long_records) for name in (None, "M4", "LTTB", "NaNM4")]
    for description, procedure, parameter, which in cases:
        outcomes = []
        for z in which:
            outcomes += procedure(z, parameter * z.step if isinstance(parameter, int) else parameter)
        if not outcomes:
            continue
        in_image = procedure is by_downsampling
        rows.append(dict(processing=description.replace("downsampling None", "no downsampling"), records=len(which),
                           percent_remaining=percent(sum(outcomes), len(outcomes)),
                           how="in image" if in_image else "in data",
                           percent_empty_field=blank_on_chart(which, parameter) if in_image else ""))
    return rows


def fillings(records, seed=5):
    lengths = [b for z in records for _, b in z.gaps]
    if not lengths:
        return []
    segments = []
    for z in records:
        bounds = [i + 1 for i, _ in z.gaps]
        segments += [(o, float(z.values.mean()), float(z.values.std()) or 1.0)
                     for o in np.split(z.values, bounds)]
    generator = np.random.default_rng(seed)
    rows = []
    for length in sorted({max(1, int(np.percentile(lengths, k))) for k in (50, 90, 99)}):
        possible = np.array([max(0, o.size - length - 1) for o, _, _ in segments], dtype=float)
        if possible.sum() == 0:
            continue
        errors = {n: [] for n in ("linear", "last value", "record mean")}
        peaks = {n: 0 for n in errors}
        for count in generator.choice(len(segments), size=ARTIFICIAL, p=possible / possible.sum()):
            o, mean_value, deviation = segments[count]
            p = int(generator.integers(1, o.size - length))
            truth = o[p:p + length]
            estimates = {"linear": np.linspace(o[p - 1], o[p + length], length + 2)[1:-1],
                        "last value": np.full(length, o[p - 1]),
                        "record mean": np.full(length, mean_value)}
            for config, estimate in estimates.items():
                errors[config].append((np.abs(estimate - truth).mean(), np.abs(estimate - truth).mean() / deviation))
                peaks[config] += truth.max() - estimate.max() > 0.5 * deviation
        for config, g in errors.items():
            rows.append(dict(length_samples=length, filling=config,
                               mean_error=round(float(np.mean([a for a, _ in g])), 3),
                               mean_error_in_std=round(float(np.mean([r for _, r in g])), 3),
                               percent_lost_peaks=percent(peaks[config], ARTIFICIAL)))
    return rows


def main():
    selection = sys.argv[1:] or list(DATABASES)
    for name in selection:
        load, description, unit = DATABASES[name]
        try:
            records = load()
        except Exception as error:
            print(f"{description}: LOADING FAILED ({type(error).__name__}: {error})", flush=True)
            continue
        if not records:
            print(f"{description}: no records", flush=True)
            continue
        basic_stats = dict(database=name, unit=unit, **characteristics(records))
        values = np.concatenate([z.values for z in records])
        basic_stats["values_from"], basic_stats["values_to"] = float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5))
        save(f"{name}_characteristics.csv", [basic_stats])
        print(f"\n=== {description}\n{basic_stats}", flush=True)

        subset = records
        if len(records) > MAX_RECORDS:
            subset = random.Random(SEED).sample(records, MAX_RECORDS)
        for title, procedure in (("displays", displays), ("processing", processing_rows), ("fillings", fillings)):
            rows = procedure(subset)
            save(f"{name}_{title}.csv", rows)
            print(f"-- {title}")
            for r in rows:
                print("  ", "  ".join(str(v) for v in r.values()), flush=True)


if __name__ == "__main__":
    main()
