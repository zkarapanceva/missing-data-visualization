"""What processing before drawing does to the gaps in BUT CGM."""
import sys
from pathlib import Path

import numpy as np
import tsdownsample

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from rendering import draw_matplotlib
from measure_gaps import STEP, DATA_DIR, GAP_THRESHOLD, save
from image_metrics import DARK_THRESHOLD
from compare_displays import Record

N_POINTS = 1000
DOWNSAMPLINGS = ("LTTB", "MinMax", "M4", "EveryNth", "NaNM4", "NaNMinMax")
ARTIFICIAL_PER_LENGTH = 2000
LENGTHS = {1: "5 min", 3: "15 min", 12: "1 h", 72: "6 h"}


def by_grid(record, interval):
    bin_index = lambda t: np.floor((t - record.midnight) / interval)
    return [bool(bin_index(record.times[i + 1]) - bin_index(record.times[i]) >= 2) for i, _ in record.gaps]


def by_smoothing(record, window):
    return [((count + 1) // 2) * record.step > window / 2 for _, count in record.gaps]


def blank_in_image(record, name=None):
    x, y = record.empty_x, record.empty_y
    if name:
        procedure = getattr(tsdownsample, f"{name}Downsampler")()
        in_file = (y,) if name == "EveryNth" else (x, y)
        places = np.unique(np.asarray(procedure.downsample(*in_file, n_out=N_POINTS)).astype(np.int64))
        x, y = x[places], y[places]
    return ~(draw_matplotlib(x, y, record.limits) < DARK_THRESHOLD).any(axis=0)


def blank_on_chart(records, name=None):
    return round(float(100 * np.mean([blank_in_image(z, name).mean() for z in records])), 1)


def by_downsampling(record, name):
    blank_column = blank_in_image(record, name)
    return [bool(blank_column[record.column(record.times[i]):record.column(record.times[i + 1]) + 1].any())
            for i, _ in record.gaps]


def real_ones(records):
    processing_rows = [("no processing (line with NaN)", None),
                 *[(f"grid of {m} min (mean value)", ("grid", m * 60)) for m in (15, 30, 60)],
                 *[(f"moving mean of {m} min", ("smoothing", m * 60)) for m in (15, 60)],
                 *[(f"downsampling {name}", ("downsampling", name)) for name in DOWNSAMPLINGS]]
    rows = []
    for description, processing in processing_rows:
        outcomes, lengths = [], []
        kind, parameter = processing or ("downsampling", None)
        procedure = {"grid": by_grid, "smoothing": by_smoothing, "downsampling": by_downsampling}[kind]
        for record in records:
            outcomes += procedure(record, parameter)
            lengths += [b for _, b in record.gaps]
        outcomes, lengths = np.array(outcomes), np.array(lengths)
        in_image = kind == "downsampling"
        rows.append(dict(processing=description, percent_remaining=round(float(100 * outcomes.mean()), 1),
                           percent_single_sample=round(float(100 * outcomes[lengths == 1].mean()), 1),
                           how="in image" if in_image else "in data",
                           percent_empty_field=blank_on_chart(records, parameter) if in_image else ""))
    return rows


def complete_segments(records):
    for record in records:
        bounds = np.nonzero(np.diff(record.times) > GAP_THRESHOLD)[0] + 1
        for segment in np.split(record.values, bounds):
            yield segment, float(record.values.mean())


def artificial(records, seed=5):
    segments = list(complete_segments(records))
    generator = np.random.default_rng(seed)
    rows = []
    for length, description in LENGTHS.items():
        possible = np.array([max(0, o.size - length - 1) for o, _ in segments])
        selected = generator.choice(len(segments), size=ARTIFICIAL_PER_LENGTH, p=possible / possible.sum())
        errors = {config: [] for config in ("linear", "last value", "record mean")}
        lost_peaks = {config: 0 for config in errors}
        for count in selected:
            segment, mean_value = segments[count]
            p = int(generator.integers(1, segment.size - length))
            truth = segment[p:p + length]
            estimates = {
                "linear": np.linspace(segment[p - 1], segment[p + length], length + 2)[1:-1],
                "last value": np.full(length, segment[p - 1]),
                "record mean": np.full(length, mean_value),
            }
            for config, estimate in estimates.items():
                errors[config].append(float(np.abs(estimate - truth).mean()))
                lost_peaks[config] += truth.max() - estimate.max() > 1.0
        for config, values in errors.items():
            rows.append(dict(length=description, filling=config,
                               mean_error=round(float(np.mean(values)), 2),
                               error_p95=round(float(np.percentile(values, 95)), 2),
                               percent_lost_peaks=round(100 * lost_peaks[config] / len(selected), 1)))
    return rows


def main():
    records = [Record(d) for d in sorted(DATA_DIR.glob("*_CGM.csv"))]
    with_gaps = [z for z in records if z.gaps]

    rows = real_ones(with_gaps)
    save("processing.csv", rows)
    missing_time = 100 * np.mean([sum(b for _, b in z.gaps) * STEP / (z.times[-1] - z.times[0]) for z in with_gaps])
    print(f"Actual time without data: {missing_time:.1f} %\n")
    print(f"{'processing':42} {'remaining':>11} {'single sample':>15} {'empty field':>12}   where measured")
    for r in rows:
        empty_text = f"{r['percent_empty_field']}%" if r["percent_empty_field"] != "" else "-"
        print(f"{r['processing']:42} {r['percent_remaining']:10.1f}% {r['percent_single_sample']:14.1f}% {empty_text:>12}   {r['how']}")

    inserted = artificial(records)
    save("artificial.csv", inserted)
    print(f"\nArtificial gaps ({ARTIFICIAL_PER_LENGTH} per length); error in mmol/L")
    print(f"{'length':8} {'filling':20} {'mean':>7} {'95th percentile':>16} {'peak lost by >1':>18}")
    for r in inserted:
        print(f"{r['length']:8} {r['filling']:20} {r['mean_error']:7.2f} {r['error_p95']:16.2f} "
              f"{r['percent_lost_peaks']:17.1f}%")


if __name__ == "__main__":
    main()
