"""RQ4: whether M4 keeps gaps stored as empty values, with four points per pixel column."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tsdownsample

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES
from experiments import RESULTS_DIR, save
from split_ends import pixels, split
from widths import WIDTHS, DARK_THRESHOLD, VARIANTS, draw
from confidence import N_PROCESSES, prepare_plotly, records_with_gaps

PROCEDURES = ("M4", "NaNM4")


def reduce_points(name, x, y, width):
    procedure = getattr(tsdownsample, f"{name}Downsampler")()
    places = np.unique(np.asarray(procedure.downsample(x, y, n_out=4 * width)).astype(np.int64))
    return x[places], y[places]


def by_gaps(z, dark, x_drawn, y_drawn, width):
    empties = ~dark.any(axis=0)
    has = np.isfinite(y_drawn)
    x_drawn, y_drawn = x_drawn[has], y_drawn[has]
    _, column, row = pixels(x_drawn, y_drawn, z.limits, width)
    _, real_ones, _ = pixels(z.times, z.values, z.limits, width)
    outcomes = []
    for i, _ in z.gaps:
        empty = bool(empties[real_ones[i]:real_ones[i + 1] + 1].any())
        left_edge = np.searchsorted(x_drawn, z.times[i], side="right") - 1
        right_edge = np.searchsorted(x_drawn, z.times[i + 1], side="left")
        separated = (0 <= left_edge and right_edge < x_drawn.size
                   and split(dark, (row[left_edge], column[left_edge]), (row[right_edge], column[right_edge])))
        outcomes.append((empty, empty or separated))
    return outcomes


def measure(record_index, z, configs):
    per_gap, per_record = [], []
    for config in configs:
        config_index = list(VARIANTS).index(config)
        for width in WIDTHS:
            if z.empty_y.size <= 4 * width:
                continue
            all_items = draw(z.empty_x, z.empty_y, z.limits, width, config) < DARK_THRESHOLD
            outcomes = [by_gaps(z, all_items, z.empty_x, z.empty_y, width)]
            differences = []
            for name in PROCEDURES:
                x, y = reduce_points(name, z.empty_x, z.empty_y, width)
                dark = draw(x, y, z.limits, width, config) < DARK_THRESHOLD
                outcomes.append(by_gaps(z, dark, x, y, width))
                differences.append(int((dark != all_items).sum()))
            full_mask = draw(z.times, z.values, z.limits, width, config) < DARK_THRESHOLD
            m4_mask = draw(*reduce_points("M4", z.times, z.values, width), z.limits, width, config) < DARK_THRESHOLD
            per_record.append((record_index, config_index, width, *differences, int((full_mask != m4_mask).sum()),
                             int(all_items.sum()), int(full_mask.sum())))
            exact, _, _ = pixels(z.times, z.values, z.limits, width)
            for j, (i, _) in enumerate(z.gaps):
                per_gap.append((record_index, config_index, width, exact[i + 1] - exact[i],
                                  *[v for outcome in outcomes for v in outcome[j]]))
    return per_gap, per_record


def align_record(z, width=1000):
    first_one, last_obs = z.limits[0]
    per_column = lambda t: np.minimum(((t - first_one) / (last_obs - first_one) * width).astype(int), width - 1) + 0.5
    limits = ((0.0, float(width)), z.limits[1])
    xs = per_column(z.empty_x)
    _, column, row = pixels(xs, np.nan_to_num(z.empty_y), limits, width)
    all_places = np.arange(z.empty_x.size)
    m4_indices = np.unique(np.asarray(tsdownsample.M4Downsampler().downsample(
        z.empty_x, z.empty_y, n_out=4 * width)).astype(np.int64))
    outcomes = []
    for places in (all_places, m4_indices):
        dark = draw(xs[places], z.empty_y[places], limits, width, "mpl_1px") < DARK_THRESHOLD
        empties = ~dark.any(axis=0)
        drawn = places[np.isfinite(z.empty_y[places])]
        time_list = z.empty_x[drawn]
        single = []
        for i, _ in z.gaps:
            left_edge = drawn[np.searchsorted(time_list, z.times[i], side="right") - 1]
            right_edge = drawn[min(np.searchsorted(time_list, z.times[i + 1], side="left"), drawn.size - 1)]
            empty = bool(empties[int(per_column(z.times[i])):int(per_column(z.times[i + 1])) + 1].any())
            single.append((empty, empty or split(dark, (row[left_edge], column[left_edge]), (row[right_edge], column[right_edge]))))
        outcomes.append(single)
    xv = per_column(z.times)
    idx = np.unique(np.asarray(tsdownsample.M4Downsampler().downsample(z.times, z.values, n_out=4 * width)).astype(np.int64))
    full_mask = draw(xv, z.values, limits, width, "mpl_1px") < DARK_THRESHOLD
    m4_mask = draw(xv[idx], z.values[idx], limits, width, "mpl_1px") < DARK_THRESHOLD
    return [(*a, *b) for a, b in zip(*outcomes)], int((full_mask != m4_mask).sum())


def measure_aligned():
    rows = []
    for database in DATABASES:
        records = [z for z in records_with_gaps(database) if z.empty_y.size > 4000]
        if not records:
            continue
        with ProcessPoolExecutor(max_workers=N_PROCESSES) as processes:
            outcomes = list(processes.map(align_record, records))
        g = np.array([r for share, _ in outcomes for r in share], dtype=bool)
        rows.append(dict(database=database, records=len(records), gaps=len(g),
                           column_all=int(g[:, 0].sum()), ends_all=int(g[:, 1].sum()),
                           column_m4=int(g[:, 2].sum()), ends_m4=int(g[:, 3].sum()),
                           same_without_gaps=sum(difference == 0 for _, difference in outcomes)))
        r = rows[-1]
        print(f"  {database:8} records {r['records']:4}: column {100 * r['column_all'] / len(g):5.1f} -> "
              f"{100 * r['column_m4'] / len(g):5.1f} %, ends {100 * r['ends_all'] / len(g):5.1f} -> "
              f"{100 * r['ends_m4'] / len(g):5.1f} %; same image without gaps in {r['same_without_gaps']} records", flush=True)
    save("m4_aligned.csv", rows)


def samples(library, databases):
    configs = tuple(v for v, (b, _, _) in VARIANTS.items() if b == library)
    settings = dict(initializer=prepare_plotly, max_workers=4) if library == "plotly" else dict(max_workers=N_PROCESSES)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(**settings) as processes:
        for database in databases:
            records = records_with_gaps(database)
            per_gap, per_record = [], []
            for a, b in processes.map(measure, range(len(records)), records, [configs] * len(records)):
                per_gap.extend(a)
                per_record.extend(b)
            np.savez_compressed(RESULTS_DIR / f"m4_{library}_{database}.npz",
                                per_gap=np.array(per_gap, dtype=float).reshape(-1, 10),
                                per_record=np.array(per_record, dtype=float).reshape(-1, 8))
            long_records = len({r[0] for r in per_record if r[2] == 1000})
            print(f"  {library}, database done: {database} ({long_records} records long enough for 1000 pixels)", flush=True)


def load_results(database):
    parts = [np.load(d) for d in sorted(RESULTS_DIR.glob(f"m4_*_{database}.npz"))]
    if not parts:
        return None, None
    return (np.concatenate([d["per_gap"] for d in parts]), np.concatenate([d["per_record"] for d in parts]))


def tables():
    rows, mismatches, compared = [], 0, 0
    for database in DATABASES:
        p, z = load_results(database)
        if p is None or not p.size:
            continue
        for config_index, config in enumerate(VARIANTS):
            for width in WIDTHS:
                m = (p[:, 1] == config_index) & (p[:, 2] == width)
                mz = (z[:, 1] == config_index) & (z[:, 2] == width)
                if not m.any():
                    continue
                g = p[m]
                row = dict(database=database, config=config, width=width, records=int(mz.sum()), gaps=int(m.sum()))
                for k, name in ((0, "all"), (1, "m4"), (2, "nanm4")):
                    row[f"column_{name}"] = int(g[:, 4 + 2 * k].sum())
                    row[f"ends_{name}"] = int(g[:, 5 + 2 * k].sum())
                for k, name in ((1, "m4"), (2, "nanm4")):
                    for offset, metric in ((0, "column"), (1, "ends")):
                        before, after = g[:, 4 + offset].astype(bool), g[:, 4 + 2 * k + offset].astype(bool)
                        row[f"{metric}_{name}_lost"] = int((before & ~after).sum())
                        row[f"{metric}_{name}_new"] = int((~before & after).sum())
                h = z[mz]
                row["diff_m4"] = round(float(np.median(h[:, 3] / h[:, 6]) * 100), 3)
                row["diff_nanm4"] = round(float(np.median(h[:, 4] / h[:, 6]) * 100), 3)
                row["diff_m4_without_gaps"] = round(float(np.median(h[:, 5] / h[:, 7]) * 100), 3)
                row["same_images_m4"] = int((h[:, 3] == 0).sum())
                rows.append(row)
                library = VARIANTS[config][0]
                file = RESULTS_DIR / f"ends_{library}_{database}.npz"
                if file.exists():
                    k = np.load(file)["rows"]
                    k = k[(k[:, 1] == config_index) & (k[:, 2] == width) & np.isin(k[:, 0], np.unique(g[:, 0]))]
                    compared += 1
                    if (len(k), int(k[:, 4].sum()), int(k[:, 5].sum())) != (len(g), row["column_all"], row["ends_all"]):
                        mismatches += 1
    save("m4_gaps.csv", rows)
    print("\nWidth 1000: share of gaps (%), all samples -> M4 -> NaNM4; pixel difference from the line")
    for r in rows:
        if r["width"] != 1000:
            continue
        n = r["gaps"]
        print(f"  {r['database']:8} {r['config']:15} records {r['records']:4} gaps {n:6} | column "
              f"{100 * r['column_all'] / n:5.1f} {100 * r['column_m4'] / n:5.1f} {100 * r['column_nanm4'] / n:5.1f}"
              f" | ends {100 * r['ends_all'] / n:5.1f} {100 * r['ends_m4'] / n:5.1f} {100 * r['ends_nanm4'] / n:5.1f}"
              f" | pixels M4 {r['diff_m4']:5.2f} (without gaps {r['diff_m4_without_gaps']:5.2f})")
    print(f"\nComparison of all samples with split_ends.py: {compared} cases, {mismatches} mismatches")


def main():
    if sys.argv[1:] == ["aligned"]:
        measure_aligned()
        return
    if sys.argv[1:]:
        samples(sys.argv[1], sys.argv[2:] or list(DATABASES))
    tables()


if __name__ == "__main__":
    main()
