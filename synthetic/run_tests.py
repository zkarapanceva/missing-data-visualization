"""Main script of the synthetic tests."""
import csv
import statistics
import sys
import warnings
from pathlib import Path

import kaleido
import numpy as np

import downsampling
from rendering import LIBRARIES, WIDTH, limits_of
from image_metrics import blank_columns, differing_pixels, similarity
from gaps import RECORDS, positions, with_a_gap
from signals import SIGNALS

N_POSITIONS = 10
RESULTS_DIR = Path(__file__).parent / "results"
warnings.filterwarnings("ignore", message="The kopts argument is ignored")


def control_cases(name, draw):
    times, values = SIGNALS["glucose"][0]()
    limits = limits_of(times, values)
    full = draw(times, values, limits)
    rows = []

    def record_check(check, success, number, outcome=None):
        rows.append(dict(library=name, check=check,
                           outcome=outcome or ("yes" if success else "NO"), number=number))

    again = draw(times, values, limits)
    record_check("the same data give the same image", np.array_equal(full, again),
            differing_pixels(full, again))
    record_check("the image is exactly as wide as specified", full.shape[1] == WIDTH, full.shape[1])
    record_check("the complete signal has no blank columns", blank_columns(full) == 0, blank_columns(full))

    large = times.size // 5
    empty = draw(*with_a_gap(times, values, 2 * large, large, "empty"), limits)
    record_check("a gap of one fifth leaves about 200 blank columns",
            abs(blank_columns(empty) - WIDTH / 5) <= 5, blank_columns(empty))

    filled = draw(*with_a_gap(times, values, 2 * large, large, "filled"), limits)
    omitted = draw(*with_a_gap(times, values, 2 * large, large, "omitted"), limits)
    noise = differing_pixels(omitted, filled)
    record_check("an omitted row looks the same as a straight-line filling (noise up to 100 pixels)",
            noise <= 100 and blank_columns(omitted) == blank_columns(filled) == 0, noise)

    peak = int(np.argmax(values))
    without_peak = draw(*with_a_gap(times, values, peak - 20, 40, "empty"), limits)
    left_edge = int((times[peak - 20] - times[0]) / (times[-1] - times[0]) * WIDTH) - 3
    right_edge = int((times[peak + 20] - times[0]) / (times[-1] - times[0]) * WIDTH) + 3
    outside = (differing_pixels(full[:, :left_edge], without_peak[:, :left_edge])
              + differing_pixels(full[:, right_edge:], without_peak[:, right_edge:]))
    record_check("outside the gap the image does not change (the axes are fixed)", outside == 0, outside)

    middle = times.size // 2
    with_isolated = values.copy()
    with_isolated[middle - 100:middle + 100] = np.nan
    without_isolated = with_isolated.copy()
    with_isolated[middle] = values[middle]
    difference = differing_pixels(draw(times, with_isolated, limits), draw(times, without_isolated, limits))
    record_check("observation: a single sample between two empty segments", difference > 0, difference,
            outcome="drawn" if difference > 0 else "NOT drawn")
    return rows


def all_combinations(name, draw):
    rows = []
    for signal_label, (make, lengths) in SIGNALS.items():
        times, values = make()
        limits = limits_of(times, values)
        full = draw(times, values, limits)
        for length, description in lengths.items():
            for start in positions(times.size, length, N_POSITIONS):
                filled = draw(*with_a_gap(times, values, start, length, "filled"), limits)
                for record in RECORDS:
                    image = draw(*with_a_gap(times, values, start, length, record), limits)
                    rows.append(dict(
                        library=name, signal=signal_label, length=description, position=start, record=record,
                        diff_from_full=differing_pixels(image, full),
                        ssim_with_full=round(similarity(image, full), 5),
                        diff_from_filled=differing_pixels(image, filled),
                        blank_columns=blank_columns(image),
                    ))
            print(f"  {name}, {signal_label}, {description}: done", flush=True)
    return rows


def summary(rows, keys, summary_metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    out_file = []
    for group, members in groups.items():
        new = dict(zip(keys, group))
        for metric in summary_metrics:
            new[metric] = statistics.median(c[metric] for c in members)
        new["with_blank_column"] = f"{sum(c['blank_columns'] > 0 for c in members)}/{len(members)}"
        out_file.append(new)
    return out_file


def save(file_name, rows):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / file_name, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(title, rows):
    print(f"\n{title}")
    names = list(rows[0])
    widths = [max(len(str(i)), *(len(str(r[i])) for r in rows)) for i in names]
    print("  ".join(str(i).ljust(s) for i, s in zip(names, widths)))
    for row in rows:
        print("  ".join(str(row[i]).ljust(s) for i, s in zip(names, widths)))


def main():
    controls_only = "controls" in sys.argv[1:]
    kaleido.start_sync_server(silence_warnings=True)
    try:
        control_runs = [r for name, draw in LIBRARIES.items() for r in control_cases(name, draw)]
        save("control_cases.csv", control_runs)
        print_table("Control cases", control_runs)
        if controls_only:
            return

        rows = [r for name, draw in LIBRARIES.items() for r in all_combinations(name, draw)]
        save("combinations.csv", rows)
        overview = summary(rows, ["library", "signal", "length", "record"],
                         ["diff_from_full", "diff_from_filled", "blank_columns"])
        save("combinations_summary.csv", overview)
        print_table("Summary by library, signal, length and encoding (medians)", overview)

        times, values = SIGNALS["dense"][0]()
        downsampled = downsampling.examine(times, values, SIGNALS["dense"][1],
                                         limits_of(times, values), N_POSITIONS)
        save("downsampling.csv", downsampled)
        totals = summary(downsampled, ["procedure", "record", "length"],
                      ["blank_columns", "blank_without_downsampling", "diff_from_all_data"])
        save("downsampling_summary.csv", totals)
        print_table("By downsampling (dense signal, medians)", totals)

        by_columns = downsampling.m4_per_column(times, values, SIGNALS["dense"][1],
                                              limits_of(times, values), N_POSITIONS)
        save("m4_per_column.csv", by_columns)
        column_totals = summary(by_columns, ["procedure", "length"],
                             ["blank_columns", "blank_without_downsampling", "diff_from_all_data"])
        save("m4_per_column_summary.csv", column_totals)
        print_table("M4 when time is reduced to pixel columns (medians)", column_totals)
    finally:
        kaleido.stop_sync_server(silence_warnings=True)


if __name__ == "__main__":
    main()
