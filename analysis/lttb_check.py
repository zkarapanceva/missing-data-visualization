"""Whether downsampling keeps empty values (synthetic signal with known gaps)."""
import csv
from pathlib import Path

import numpy as np
import tsdownsample

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "databases" / "lttb_empty.csv"
N_SAMPLES = 20000
N_POINTS = 1000
LENGTHS = (1, 3, 12, 72)
N_ATTEMPTS = 500
SEED = 7
PROCEDURES = ("LTTB", "M4", "NaNM4")


def main():
    generator = np.random.default_rng(SEED)
    times = np.arange(N_SAMPLES, dtype=float)
    values = np.sin(times / 300) + generator.normal(0, 0.05, N_SAMPLES)
    rows = []
    for length in LENGTHS:
        starts = generator.integers(N_SAMPLES // 20, N_SAMPLES - N_SAMPLES // 20 - length, N_ATTEMPTS)
        for name in PROCEDURES:
            procedure = getattr(tsdownsample, f"{name}Downsampler")()
            kept = 0
            for p in starts:
                arr = values.copy()
                arr[p:p + length] = np.nan
                places = np.asarray(procedure.downsample(times, arr, n_out=N_POINTS)).astype(np.int64)
                kept += bool(np.isnan(arr[places]).any())
            rows.append(dict(procedure=name, length=length, attempts=N_ATTEMPTS,
                               percent_kept=round(100 * kept / N_ATTEMPTS, 1)))
            print(f"  {name:6} gap of {length:2} samples: kept in {rows[-1]['percent_kept']:5.1f} % of the trials",
                  flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
