"""How much the two visibility measures depend on the grey threshold and on the number of neighbouring columns."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

import split_ends as ends
from databases import DATABASES
from experiments import save
from widths import VARIANTS, draw
from confidence import N_PROCESSES, prepare_plotly, records_with_gaps

WIDTH = 1000
SETTINGS = {"main": (200, 6), "grey_150": (150, 6), "grey_230": (230, 6),
            "columns_4": (200, 4), "columns_8": (200, 8)}


def measure(z, config):
    gray = draw(z.empty_x, z.empty_y, z.limits, WIDTH, config)
    _, column, row = ends.pixels(z.times, z.values, z.limits, WIDTH)
    totals = {}
    for name, (threshold, margin) in SETTINGS.items():
        dark = gray < threshold
        empties = ~dark.any(axis=0)
        ends.MARGIN = margin
        with_column = with_ends = 0
        for i, _ in z.gaps:
            a, b = (row[i], column[i]), (row[i + 1], column[i + 1])
            empty = bool(empties[a[1]:b[1] + 1].any())
            with_column += empty
            with_ends += empty or ends.split(dark, a, b)
        totals[name] = (with_column, with_ends)
    return totals, len(z.gaps)


def main():
    rows = []
    for database in DATABASES:
        records = records_with_gaps(database)
        for library in ("matplotlib", "plotly", "altair"):
            settings = (dict(initializer=prepare_plotly, max_workers=4) if library == "plotly"
                        else dict(max_workers=N_PROCESSES))
            with ProcessPoolExecutor(**settings) as processes:
                for config, (backend, _, _) in VARIANTS.items():
                    if backend != library:
                        continue
                    outcomes = list(processes.map(measure, records, [config] * len(records), chunksize=2))
                    total = sum(count for _, count in outcomes)
                    for name in SETTINGS:
                        rows.append(dict(
                            database=database, config=config, setting=name, gaps=total,
                            percent_blank_column=round(100 * sum(int(z[name][0]) for z, _ in outcomes) / total, 3),
                            percent_split=round(100 * sum(int(z[name][1]) for z, _ in outcomes) / total, 3)))
                    print(f"  done: {database}, {config}", flush=True)
        save("sensitivity.csv", rows)

    main_rows = {(r["database"], r["config"]): r for r in rows if r["setting"] == "main"}
    print("\nLargest difference from the main values, in percentage points (all databases)")
    for config in VARIANTS:
        for name in list(SETTINGS)[1:]:
            g = [r for r in rows if r["config"] == config and r["setting"] == name]
            differences = [max(abs(r[k] - main_rows[r["database"], config][k]) for r in g)
                       for k in ("percent_blank_column", "percent_split")]
            print(f"  {config:15} {name:9} blank column {differences[0]:6.2f}   split ends {differences[1]:6.2f}")
    print("\nFor the appendix table: blank column / split ends")
    for config in ("mpl_1px", "plotly_1px", "altair_1px"):
        for name in SETTINGS:
            cells = [f"{r['percent_blank_column']:.0f}/{r['percent_split']:.0f}"
                     for r in rows if r["config"] == config and r["setting"] == name]
            print(f"  {config:12} {name:9} " + " | ".join(cells))


if __name__ == "__main__":
    main()
