"""How reliable the numbers are: all downloaded records and confidence intervals over records."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, eicu
from experiments import RESULTS_DIR, save
from measure_gaps import DAY
from visibility_curve import SHORT_NAMES
from widths import WIDTHS, VARIANTS, draw
from all_methods import heatmaps_by_record, line_plots, matrices, by_day, subset
from compare_displays import columns_per_gap

N_PROCESSES = 8
N_REPEATS = 2000
BOOTSTRAP_SEED = 7
LINES = ("mpl_1px", "mpl_default")
VARIABLE = {
    "line_empty": "broken line",
    "highlighted": "estimate in red",
    "shade": "shaded background",
    "matrix": "matrix, all rows",
    "matrix_saved": "matrix, as stored",
    "strip_over_half": "strip, half a column",
    "day_and_hour": "presence by day",
    "heatmap_record": "heatmap, per record",
    "heatmap_merged": "heatmap, mean",
    "heatmap_day": "heatmap, per day",
}
FIXED = {
    "bridged": 0, "zero": 0, "linear": 0, "last_value": 0, "mean_fill": 0, "daily_profile": 0, "daily_image": 0,
    "zero_drop": 100, "shade_min": 100, "strip_any_part": 100,
}
METHODS = [*VARIABLE, *FIXED]


def measure_record(z):
    all_items = {}
    all_items.update(columns_per_gap(z))
    all_items.update(line_plots(z))
    all_items.update(matrices(z))
    all_items.update(heatmaps_by_record(z))
    if z.times[-1] - z.times[0] >= 2 * DAY:
        all_items.update(by_day(z))
    counts = [(sum(k > 0 for k in all_items[m]), len(all_items[m])) if m in all_items else (0, 0) for m in METHODS]
    return counts, for_rule(z, LINES)


def for_rule(z, configs):
    rule = []
    for config in configs:
        config_index = list(VARIANTS).index(config)
        for width in WIDTHS:
            empties = ~(draw(z.empty_x, z.empty_y, z.limits, width, config) < 200).any(axis=0)
            place = (z.times - z.times[0]) / (z.times[-1] - z.times[0]) * width
            for i, _ in z.gaps:
                lo, hi = min(int(place[i]), width - 1), min(int(place[i + 1]), width - 1)
                rule.append((config_index, width, place[i + 1] - place[i], empties[lo:hi + 1].any()))
    return rule


def records_with_gaps(database):
    records = eicu(10 ** 9) if database == "eicu" else DATABASES[database][0]()
    return [z for z in records if z.gaps]


def prepare_plotly():
    import warnings
    from multiprocessing import util

    import kaleido

    warnings.filterwarnings("ignore", message="The kopts argument is ignored")
    kaleido.start_sync_server(silence_warnings=True)
    util.Finalize(None, kaleido.stop_sync_server, kwargs={"silence_warnings": True}, exitpriority=10)


def rule_in_library(library, databases):
    configs = tuple(v for v, (b, _, _) in VARIANTS.items() if b == library)
    settings = dict(initializer=prepare_plotly, max_workers=4) if library == "plotly" else dict(max_workers=N_PROCESSES)
    with ProcessPoolExecutor(**settings) as processes:
        for database in databases:
            records = records_with_gaps(database)
            rows = [r for share in processes.map(for_rule, records, [configs] * len(records), chunksize=2) for r in share]
            np.savez_compressed(RESULTS_DIR / f"confidence_rule_{library}_{database}.npz",
                                rule=np.array(rows, dtype=float))
            print(f"  {library}, database done: {database} ({len(records)} records)", flush=True)


def samples(database):
    if database == "eicu":
        records = eicu(10 ** 9)
        primary = {z.name for z in eicu()}
    else:
        records = DATABASES[database][0]()
        primary = {z.name for z in subset(records)}
    records = [z for z in records if z.gaps]
    counts, rule = [], []
    with ProcessPoolExecutor(max_workers=N_PROCESSES) as processes:
        for index_no, (b, p) in enumerate(processes.map(measure_record, records, chunksize=2), 1):
            counts.append(b)
            rule.extend(p)
            if index_no % 200 == 0:
                print(f"  {database}: {index_no} of {len(records)} records", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS_DIR / f"confidence_{database}.npz", counts=np.array(counts),
                        rule=np.array(rule, dtype=float),
                        in_subset=np.array([z.name in primary for z in records]))
    print(f"  database done: {database}, records with gaps {len(records)}", flush=True)


def interval(marked, total):
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    selection = generator.integers(0, marked.size, size=(N_REPEATS, marked.size))
    parts = marked[selection].sum(axis=1) / total[selection].sum(axis=1)
    return np.percentile(parts, [2.5, 97.5]) * 100


def tables():
    with open(RESULTS_DIR / "all_methods.csv", encoding="utf-8") as in_file:
        previous_ones = {(r["key"], r["database"]): float(r["percent_at_least_1"]) for r in csv.DictReader(in_file)}
    rows, mismatches, exceptions = [], [], []
    rule_rows = []
    for database in DATABASES:
        file = RESULTS_DIR / f"confidence_{database}.npz"
        if not file.exists():
            print(f"  no measurement for {database}")
            continue
        data = np.load(file)
        counts, in_subset = data["counts"], data["in_subset"]
        for j, method in enumerate(METHODS):
            marked, total = counts[:, j, 0], counts[:, j, 1]
            has = total > 0
            if not has.any():
                continue
            old_rows = has & in_subset
            if (method, database) in previous_ones and old_rows.any():
                repeated_value = 100 * marked[old_rows].sum() / total[old_rows].sum()
                if abs(repeated_value - previous_ones[(method, database)]) > 0.01:
                    mismatches.append((database, method, previous_ones[(method, database)], round(float(repeated_value), 3)))
            o, v = marked[has], total[has]
            percent = 100 * o.sum() / v.sum()
            if method in FIXED:
                if abs(percent - FIXED[method]) > 0:
                    exceptions.append((database, method, int(o.sum()), int(v.sum())))
                continue
            lower, upper = interval(o, v)
            rows.append(dict(database=database, method=method, records=int(o.size), gaps=int(v.sum()),
                               percent=round(float(percent), 3), lower=round(float(lower), 3),
                               upper=round(float(upper), 3), per_record=round(float(100 * np.mean(o / v)), 3),
                               earlier=previous_ones.get((method, database), "")))
        others = [np.load(d)["rule"] for d in sorted(RESULTS_DIR.glob(f"confidence_rule_*_{database}.npz"))]
        p = np.concatenate([data["rule"], *others])
        for config_index, config in enumerate(VARIANTS):
            for width in WIDTHS:
                m = (p[:, 0] == config_index) & (p[:, 1] == width)
                if not m.any():
                    continue
                distance, visible = p[m, 2], p[m, 3].astype(bool)
                below, over = distance < 1, distance > 4
                rule_rows.append(dict(
                    database=database, config=config, width=width, gaps=int(m.sum()),
                    below_1=int(below.sum()), visible_below_1=int(visible[below].sum()),
                    above_4=int(over.sum()), invisible_above_4=int((~visible[over]).sum()),
                    largest_invisible=round(float(distance[~visible].max()), 3) if (~visible).any() else ""))
    save("confidence.csv", rows)
    save("confidence_rule.csv", rule_rows)

    print("\nShare of marked gaps with 95 % interval (in brackets: earlier, on the smaller sample)")
    for method, description in VARIABLE.items():
        print(f"\n{description}")
        for r in rows:
            if r["method"] == method:
                earlier = f"  (earlier {r['earlier']:.0f})" if r["earlier"] != "" and abs(r["earlier"] - r["percent"]) >= 0.5 else ""
                print(f"  {SHORT_NAMES[r['database']]:10} {r['percent']:5.1f} %  [{r['lower']:5.1f}, {r['upper']:5.1f}]"
                      f"  per record {r['per_record']:5.1f}  records {r['records']:5}  gaps {r['gaps']:6}{earlier}")

    print("\nThe pixel rule over all records")
    for config in VARIANTS:
        g = [r for r in rule_rows if r["config"] == config]
        if not g:
            continue
        print(f"  {config}: below 1 pixel visible {sum(r['visible_below_1'] for r in g)} of {sum(r['below_1'] for r in g)}; "
              f"above 4 pixels invisible {sum(r['invisible_above_4'] for r in g)} of {sum(r['above_4'] for r in g)}; "
              f"largest distance of an invisible gap {max(r['largest_invisible'] for r in g if r['largest_invisible'] != '')}")
        worst = max((100 * r["visible_below_1"] / r["below_1"], r["database"], r["width"]) for r in g if r["below_1"] >= 20)
        print(f"      largest share visible below 1 pixel: {worst[0]:.1f} % ({worst[1]}, {worst[2]} pixels)")

    print(f"\nComparison with the earlier numbers on the same records: {len(mismatches)} mismatches")
    for n in mismatches:
        print("  ", n)
    print(f"Exceptions among displays expected at 0 % or 100 %: {len(exceptions)}")
    for database, method, o, v in exceptions:
        print(f"   {SHORT_NAMES[database]:10} {method:14} marked {o} of {v}")


def main():
    arguments = sys.argv[1:]
    if arguments[:1] == ["rule"]:
        rule_in_library(arguments[1], arguments[2:] or list(DATABASES))
    else:
        for database in arguments:
            samples(database)
    tables()


if __name__ == "__main__":
    main()
