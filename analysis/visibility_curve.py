"""Whether the visibility of a gap is determined by its width in pixels, regardless of the database."""
import csv
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, SEED
from experiments import MAX_RECORDS
from compare_displays import columns_per_gap

BOUNDS = [0, 0.5, 1, 1.5, 2, 3, 4, np.inf]
LABELS = ["below 0.5", "0,5–1", "1–1,5", "1,5–2", "2–3", "3–4", "above 4"]
CURVE_DISPLAYS = {"line_empty": "line with NaN", "shade": "shaded background",
                     "strip_over_half": "strip: more than half a column"}
SHORT_NAMES = {"but_cgm": "BUT CGM", "big_ideas": "BIG IDEAs", "eicu": "eICU", "mimic3": "MIMIC-III",
          "vitaldb": "VitalDB", "ctu_ctg": "CTU-UHB"}


def samples():
    for database, (load, _, _) in DATABASES.items():
        records = load()
        if len(records) > MAX_RECORDS:
            records = random.Random(SEED).sample(records, MAX_RECORDS)
        for z in records:
            if not z.gaps:
                continue
            columns = columns_per_gap(z)
            for place, ((i, _), (a, b)) in enumerate(zip(z.gaps, z.intervals)):
                distance = (z.times[i + 1] - z.times[i]) / z.column_width
                duration = (b - a) / z.column_width
                yield database, distance, duration, {p: columns[p][place] > 0 for p in CURVE_DISPLAYS}


def main():
    all_items = list(samples())
    rows = []
    for display, description in CURVE_DISPLAYS.items():
        on_line = display == "line_empty"
        by_what = "distance between neighbouring samples" if on_line else "time without data"
        print(f"\n{description}: share marked, by {by_what} in pixels (in brackets: number of gaps)")
        print(f"{'database':10}" + "".join(f"{o:>15}" for o in LABELS))
        for database in [*DATABASES, "all"]:
            text = f"{SHORT_NAMES.get(database, 'all'):10}"
            for lo, hi, range_name in zip(BOUNDS, BOUNDS[1:], LABELS):
                group = [v[display] for b, distance, duration, v in all_items
                         if (database == "all" or b == database) and lo <= (distance if on_line else duration) < hi]
                percent = round(100 * float(np.mean(group)), 1) if group else None
                rows.append(dict(display=display, database=database, width_pixels=range_name, gaps=len(group),
                                   percent=percent))
                text += f"{'-':>15}" if not group else f"{f'{percent:.0f}% ({len(group)})':>15}"
            print(text)

    (HERE / "results" / "databases").mkdir(parents=True, exist_ok=True)
    with open(HERE / "results" / "databases" / "visibility_curve.csv", "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    image, fields = plt.subplots(1, 3, figsize=(15, 4.6), dpi=110, sharey=True)
    for ax, (display, description) in zip(fields, CURVE_DISPLAYS.items()):
        for database in DATABASES:
            points = [r["percent"] if r["gaps"] >= 10 else np.nan
                      for r in rows if r["display"] == display and r["database"] == database]
            ax.plot(range(len(points)), points, marker="o", linewidth=1.5, label=SHORT_NAMES[database])
        ax.set_title(description, fontsize=11)
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=30, fontsize=9)
        ax.set_xlabel("distance between neighbouring samples (pixels)" if display == "line_empty"
                        else "time without data (pixels)")
        ax.grid(alpha=0.3)
    fields[0].set_ylabel("marked gaps (%)")
    fields[0].legend(fontsize=9)
    image.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    image.savefig(HERE / "figures" / "visibility_curve.png")
    print(f"\nFigure: {HERE / 'figures' / 'visibility_curve.png'} (ranges with fewer than 10 gaps are empty)")


if __name__ == "__main__":
    main()
