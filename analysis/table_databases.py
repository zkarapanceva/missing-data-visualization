"""Table II of the paper: records, gaps, duration and how absence is recorded, per database (all records)."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, eicu
from experiments import characteristics

OUTPUT = HERE / "results" / "table_databases.csv"


def database_row(name, records):
    k = characteristics(records)
    longest = max(count * z.step for z in records for _, count in z.gaps)
    return dict(database=name, records=k["records"],
                median_record_h=round(float(np.median([z.times[-1] - z.times[0] for z in records])) / 3600, 2),
                gaps=k["gaps"], gaps_per_record_median=k["gaps_per_record_median"],
                percent_missing=k["percent_missing"], gap_duration_median_s=k["gap_median_s"],
                longest_gap_s=round(float(longest), 2),
                recorded_as_omitted_row=k["recorded_as_omitted_row"],
                recorded_as_empty=k["recorded_as_empty"], recorded_as_zero=k["recorded_as_sentinel"])


def main():
    rows = []
    for name, (load, _, _) in DATABASES.items():
        rows.append(database_row(name, eicu(10 ** 9) if name == "eicu" else load()))
        print("  ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
