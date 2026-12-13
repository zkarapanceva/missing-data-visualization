"""Presence strip whose shade is proportional to the share of the column without data (graded strip)."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES
from rendering import WIDTH
from experiments import RESULTS_DIR, save
from confidence import interval, records_with_gaps
from all_methods import subset
from compare_displays import strip

THRESHOLDS = (0.0, 0.1, 0.25, 0.5)


def share_per_column(z):
    width = z.column_width
    left_ones = z.times[0] + width * np.arange(WIDTH)
    missing = np.zeros(WIDTH)
    for a, b in z.intervals:
        missing += np.clip(np.minimum(b, left_ones + width) - np.maximum(a, left_ones), 0, None)
    return np.clip(missing / width, 0, 1)


def measure_record(z):
    f = share_per_column(z)
    marked = np.zeros(len(THRESHOLDS), dtype=int)
    for a, b in z.intervals:
        largest = f[z.column(a):z.column(b) + 1].max()
        marked += np.array([largest > threshold for threshold in THRESHOLDS])
    shade = np.zeros(WIDTH, dtype=bool)
    for a, b in z.intervals:
        a2, b2 = z.widened(a, b)
        shade[z.column(a2):z.column(b2) + 1] = True
    width_totals = (f.sum(), f.sum(), (f > 0).sum(), (f > 0.5).sum(), shade.sum())
    control = (int((strip(z, "any_part") > 0).sum()) == int((f > 0).sum()),
                int(strip(z, "over_half").sum()) == int((f > 0.5).sum()))
    return marked, len(z.gaps), width_totals, control


def main():
    display, width_rows, mismatches = [], [], 0
    for database in DATABASES:
        records = records_with_gaps(database)
        results = [measure_record(z) for z in records]
        marked = np.array([r[0] for r in results])
        total = np.array([r[1] for r in results])
        mismatches += sum(not all(r[3]) for r in results)
        for k, threshold in enumerate(THRESHOLDS):
            if threshold in (0.1, 0.25):
                lower, upper = interval(marked[:, k], total)
                display.append(dict(method=f"strip_{int(threshold * 100)}", database=database,
                                   percent=round(float(100 * marked[:, k].sum() / total.sum()), 3),
                                   lower=round(float(lower), 3), upper=round(float(upper), 3),
                                   per_record=round(float(100 * np.mean(marked[:, k] / total)), 3)))
        s = np.array([r[2] for r in results]).sum(axis=0)
        width_rows.append(dict(database=database, actual=round(float(s[0]), 1), graded=round(float(s[1] / s[0]), 3),
                                  any_part=round(float(s[2] / s[0]), 3), over_half=round(float(s[3] / s[0]), 3),
                                  shade_min=round(float(s[4] / s[0]), 3)))
        print(f"  {database:9} gaps {total.sum():6}: marked above 10 % {100 * marked[:, 1].sum() / total.sum():5.1f} %, "
              f"above 25 % {100 * marked[:, 2].sum() / total.sum():5.1f} %, above half {100 * marked[:, 3].sum() / total.sum():5.1f} %, "
              f"any part {100 * marked[:, 0].sum() / total.sum():5.1f} % | marked width relative to actual: "
              f"graded 1.00, any part {width_rows[-1]['any_part']:.2f}, more than half {width_rows[-1]['over_half']:.2f}, "
              f"3-pixel minimum {width_rows[-1]['shade_min']:.2f}", flush=True)
    save("strip_display.csv", display)
    save("strip_width.csv", width_rows)
    print(f"\nCheck against the binary strips: {mismatches} records disagree")


if __name__ == "__main__":
    main()
