"""The second visibility measure for line displays: split ends."""
import csv
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tsdownsample
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, SEED
from rendering import WIDTH, HEIGHT, draw_matplotlib
from experiments import MAX_RECORDS, RESULTS_DIR, save
from widths import WIDTHS, DARK_THRESHOLD, VARIANTS, draw
from confidence import N_PROCESSES, interval, prepare_plotly, records_with_gaps
from compare_processing import N_POINTS

MARGIN = 6
RADIUS = 2
DOWNSAMPLINGS = {"no downsampling": None, "downsampling M4": "M4", "downsampling LTTB": "LTTB",
                "downsampling NaNM4": "NaNM4"}


def nearest(dark, row, column):
    above, left_edge = max(row - RADIUS, 0), max(column - RADIUS, 0)
    places = np.argwhere(dark[above:row + RADIUS + 1, left_edge:column + RADIUS + 1])
    if not places.size:
        return None
    places = places + (above, left_edge)
    return tuple(places[((places - (row, column)) ** 2).sum(axis=1).argmin()])


def split(dark, left_position, right_position):
    lo, hi = left_position[1], right_position[1]
    start = max(lo - MARGIN, 0)
    patch = dark[:, start:hi + MARGIN + 1]
    a = nearest(patch, left_position[0], lo - start)
    b = nearest(patch, right_position[0], hi - start)
    if a is None or b is None:
        return False
    components = ndimage.label(patch, structure=np.ones((3, 3)))[0]
    return bool(components[a] != components[b])


def pixels(times, values, limits, width):
    (first_one, last_obs), (low, high) = limits
    x = (times - first_one) / (last_obs - first_one) * width
    column = np.clip(x.astype(int), 0, width - 1)
    row = np.clip(((high - values) / (high - low) * HEIGHT).astype(int), 0, HEIGHT - 1)
    return x, column, row


def measure(z, configs):
    rows = []
    for config in configs:
        config_index = list(VARIANTS).index(config)
        for width in WIDTHS:
            dark = draw(z.empty_x, z.empty_y, z.limits, width, config) < DARK_THRESHOLD
            full_mask = draw(z.times, z.values, z.limits, width, config) < DARK_THRESHOLD
            empties = ~dark.any(axis=0)
            x, column, row = pixels(z.times, z.values, z.limits, width)
            for i, _ in z.gaps:
                a, b = (row[i], column[i]), (row[i + 1], column[i + 1])
                blank_column = bool(empties[a[1]:b[1] + 1].any())
                rows.append((config_index, width, x[i + 1] - x[i], blank_column,
                               blank_column or split(dark, a, b), split(full_mask, a, b)))
    return rows


def samples(library, databases):
    configs = tuple(v for v, (b, _, _) in VARIANTS.items() if b == library)
    settings = dict(initializer=prepare_plotly, max_workers=4) if library == "plotly" else dict(max_workers=N_PROCESSES)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(**settings) as processes:
        for database in databases:
            records = records_with_gaps(database)
            rows = []
            for count, share in enumerate(processes.map(measure, records, [configs] * len(records), chunksize=2)):
                rows.extend((count, *r) for r in share)
            np.savez_compressed(RESULTS_DIR / f"ends_{library}_{database}.npz", rows=np.array(rows, dtype=float))
            print(f"  {library}, database done: {database} ({len(records)} records)", flush=True)


def by_downsampling(z, name):
    x, y = z.empty_x, z.empty_y
    if name:
        procedure = getattr(tsdownsample, f"{name}Downsampler")()
        places = np.unique(np.asarray(procedure.downsample(x, y, n_out=N_POINTS)).astype(np.int64))
        x, y = x[places], y[places]
    dark = draw_matplotlib(x, y, z.limits) < DARK_THRESHOLD
    empties = ~dark.any(axis=0)
    has = np.isfinite(y)
    x, y = x[has], y[has]
    _, column, row = pixels(x, y, z.limits, WIDTH)
    outcomes = []
    for i, _ in z.gaps:
        blank_column = bool(empties[z.column(z.times[i]):z.column(z.times[i + 1]) + 1].any())
        left_edge = np.searchsorted(x, z.times[i], side="right") - 1
        right_edge = np.searchsorted(x, z.times[i + 1], side="left")
        separated = (0 <= left_edge and right_edge < x.size
                   and split(dark, (row[left_edge], column[left_edge]), (row[right_edge], column[right_edge])))
        outcomes.append((blank_column, blank_column or separated))
    return outcomes


def measure_downsampled():
    rows = []
    for database, (load, _, _) in DATABASES.items():
        records = load()
        if len(records) > MAX_RECORDS:
            records = random.Random(SEED).sample(records, MAX_RECORDS)
        long_records = [z for z in records if z.gaps and z.times.size > 2000]
        for description, name in DOWNSAMPLINGS.items():
            outcomes = np.array([r for z in long_records for r in by_downsampling(z, name)], dtype=float)
            if not outcomes.size:
                continue
            column, ends = outcomes.mean(axis=0) * 100
            rows.append(dict(database=database, processing=description, gaps=len(outcomes),
                               percent_blank_column=round(float(column), 2), percent_split=round(float(ends), 2)))
        print(f"  downsampling, database done: {database}", flush=True)
    save("ends_processing.csv", rows)


def read_results(name):
    file = RESULTS_DIR / name
    if not file.exists():
        return []
    with open(file, encoding="utf-8") as in_file:
        return list(csv.DictReader(in_file))


def tables():
    earlier = {(r["database"], r["config"], int(r["width"])): r for r in read_results("confidence_rule.csv")}
    display, rule, mismatches, compared = [], [], [], 0
    for database in DATABASES:
        parts = [np.load(d)["rows"] for d in sorted(RESULTS_DIR.glob(f"ends_*_{database}.npz"))]
        if not parts:
            continue
        p = np.concatenate(parts)
        for config_index, config in enumerate(VARIANTS):
            for width in WIDTHS:
                m = (p[:, 1] == config_index) & (p[:, 2] == width)
                if not m.any():
                    continue
                distance = p[m, 3]
                column, ends, false_splits = (p[m, j].astype(bool) for j in (4, 5, 6))
                below, over = distance < 1, distance > 4
                row = dict(database=database, config=config, width=width, gaps=int(m.sum()),
                           blank_column=int(column.sum()), split=int(ends.sum()),
                           below_1=int(below.sum()), column_below_1=int(column[below].sum()),
                           split_below_1=int(ends[below].sum()), above_4=int(over.sum()),
                           unsplit_above_4=int((~ends[over]).sum()), false_splits=int(false_splits.sum()))
                rule.append(row)
                old = earlier.get((database, config, width))
                if old:
                    compared += 1
                    if (int(old["gaps"]), int(old["visible_below_1"]), int(old["above_4"])) != \
                            (row["gaps"], row["column_below_1"], row["above_4"]):
                        mismatches.append((database, config, width))
                if config == "mpl_1px" and width == 1000:
                    record = p[m, 0].astype(int)
                    total = np.bincount(record)
                    has = total > 0
                    marked = np.bincount(record, weights=ends)[has]
                    total = total[has]
                    lower, upper = interval(marked, total)
                    display.append(dict(method="line_split", database=database,
                                       percent=round(float(100 * marked.sum() / total.sum()), 3),
                                       lower=round(float(lower), 3), upper=round(float(upper), 3),
                                       per_record=round(float(100 * np.mean(marked / total)), 3),
                                       percent_blank_column=round(float(100 * column.mean()), 3)))
    save("ends_rule.csv", rule)
    save("ends_display.csv", display)

    print("\nSplit ends, Matplotlib, 1-pixel line, width 1000")
    for r in display:
        print(f"  {r['database']:10} blank column {r['percent_blank_column']:5.1f} %   split {r['percent']:5.1f} %"
              f"  [{r['lower']:5.1f}, {r['upper']:5.1f}]  per record {r['per_record']:5.1f}")
    print("\nBy drawing method (all databases and widths)")
    for config in VARIANTS:
        g = [r for r in rule if r["config"] == config]
        if not g:
            continue
        totals = {k: sum(r[k] for r in g) for k in
                ("gaps", "below_1", "column_below_1", "split_below_1", "above_4", "unsplit_above_4", "false_splits")}
        print(f"  {config:15} below 1 pixel: column {100 * totals['column_below_1'] / totals['below_1']:5.2f} %, "
              f"split {100 * totals['split_below_1'] / totals['below_1']:5.2f} %; above 4 not split "
              f"{totals['unsplit_above_4']} of {totals['above_4']}; falsely split {totals['false_splits']} of {totals['gaps']}")
    print(f"\nComparison of blank column with the earlier run: {compared} cases, {len(mismatches)} mismatches")
    for n in mismatches[:10]:
        print("  ", n)

    differences = []
    for r in read_results("ends_processing.csv"):
        old_rows = {x["processing"]: x for x in read_results(f"{r['database']}_processing.csv")}
        if r["processing"] in old_rows:
            if abs(float(old_rows[r["processing"]]["percent_remaining"]) - float(r["percent_blank_column"])) > 0.05:
                differences.append((r["database"], r["processing"], old_rows[r["processing"]]["percent_remaining"],
                                r["percent_blank_column"]))
    print(f"Comparison by downsampling with experiments.py: {len(differences)} mismatches")
    for n in differences:
        print("  ", n)


def control():
    x = np.arange(4001, dtype=float)
    full_signal = np.full(x.size, 50.0)
    broken = full_signal.copy()
    broken[1900:2100] = np.nan
    limits = ((0.0, 4000.0), (0.0, 100.0))
    for name, y, expected in (("full", full_signal, False), ("broken", broken, True)):
        dark = draw(x, y, limits, WIDTH, "mpl_1px") < DARK_THRESHOLD
        row = int(np.argwhere(dark[:, 470])[0][0])
        obtained = split(dark, (row, 474), (row, 525))
        print(f"  control, {name} line: split {obtained}, expected {expected}")
        if obtained != expected:
            sys.exit("the control did not pass")


def main():
    arguments = sys.argv[1:]
    if arguments:
        control()
        if arguments[0] == "downsampling":
            measure_downsampled()
        else:
            samples(arguments[0], arguments[1:] or list(DATABASES))
    tables()


if __name__ == "__main__":
    main()
