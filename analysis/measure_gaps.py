"""Real gaps in the BUT CGM glucose series: how many there are, how long they last and which are visible."""
import csv
import datetime as dt
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "synthetic"))

import kaleido

from rendering import WIDTH, draw_matplotlib, draw_plotly, limits_of
from image_metrics import DARK_THRESHOLD

warnings.filterwarnings("ignore", message="The kopts argument is ignored")

DATA_DIR = HERE.parent / "data" / "but_cgm"
RESULTS_DIR = HERE / "results"
STEP = 300
GAP_THRESHOLD = 450
DAY = 24 * 60 * 60
GROUPS = [(1, "1 sample (5 min)"), (3, "2 to 3 (up to 15 min)"), (12, "4 to 12 (up to 1 h)"),
         (72, "13 to 72 (1 to 6 h)"), (10 ** 9, "more than 6 h")]


def load(file):
    with open(file, encoding="utf-8-sig", newline="") as in_file:
        rows = list(csv.reader(in_file, delimiter=";"))[1:]
    time_list = [dt.datetime.fromisoformat(r[0]) for r in rows]
    seconds = np.array([(v - time_list[0]).total_seconds() for v in time_list])
    return time_list[0], seconds, np.array([float(r[1]) for r in rows])


def find_gaps(seconds, step=STEP):
    differences = np.diff(seconds)
    return [(int(i), max(1, int(round(differences[i] / step)) - 1)) for i in np.nonzero(differences > 1.5 * step)[0]]


def with_empties(seconds, values, gaps):
    places, new_times = [], []
    for i, count in gaps:
        for k in range(1, count + 1):
            places.append(i + 1)
            new_times.append(seconds[i] + k * (seconds[i + 1] - seconds[i]) / (count + 1))
    return np.insert(seconds, places, new_times), np.insert(values, places, np.nan)


def is_visible(image, start_time, end_time, left_limit, right_limit):
    column = lambda t: int(np.clip((t - left_limit) / (right_limit - left_limit) * WIDTH, 0, WIDTH - 1))
    share_of_image = image[:, column(start_time):column(end_time) + 1]
    return bool((~(share_of_image < DARK_THRESHOLD).any(axis=0)).any())


def save(name, rows):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / name, "w", newline="", encoding="utf-8") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_record(file):
    start, seconds, values = load(file)
    record = file.name.split("_")[0]
    gaps = find_gaps(seconds)
    duration = seconds[-1] - seconds[0]
    missing_time = sum(count * STEP for _, count in gaps)
    segment_bounds = [-1] + [i for i, _ in gaps] + [seconds.size - 1]
    segments = [seconds[b] - seconds[a + 1] for a, b in zip(segment_bounds, segment_bounds[1:])]
    per_record = dict(record=record, samples=seconds.size, days=round(duration / DAY, 2), gaps=len(gaps),
                    hours_without_data=round(missing_time / 3600, 2),
                    percent_missing=round(100 * missing_time / duration, 2),
                    longest_gap_min=max((b * STEP / 60 for _, b in gaps), default=0),
                    longest_complete_segment_h=round(max(segments) / 3600, 1))

    empty_x, empty_y = with_empties(seconds, values, gaps)
    limits = limits_of(seconds, values)
    full_mask = {("matplotlib", "omitted"): draw_matplotlib(seconds, values, limits),
            ("matplotlib", "empty"): draw_matplotlib(empty_x, empty_y, limits),
            ("plotly", "omitted"): draw_plotly(seconds, values, limits),
            ("plotly", "empty"): draw_plotly(empty_x, empty_y, limits)}

    per_gap = []
    for i, count in gaps:
        before, after = seconds[i], seconds[i + 1]
        row = dict(record=record, start=(start + dt.timedelta(seconds=float(before))).isoformat(sep=" "),
                   hour_of_day=(start + dt.timedelta(seconds=float(before))).hour,
                   missing_samples=count, minutes=count * STEP // 60)
        for (library, config), image in full_mask.items():
            row[f"whole_record_{library}_{config}"] = int(is_visible(image, before, after, *limits[0]))
        left_edge = (before + after) / 2 - DAY / 2
        window = ((left_edge, left_edge + DAY), limits[1])
        for config, x, y in (("omitted", seconds, values), ("empty", empty_x, empty_y)):
            row[f"day_matplotlib_{config}"] = int(is_visible(draw_matplotlib(x, y, window), before, after, *window[0]))
        per_gap.append(row)
    return per_record, per_gap


def main():
    files = sorted(DATA_DIR.glob("*_CGM.csv"))
    records, gaps = [], []
    kaleido.start_sync_server(silence_warnings=True)
    try:
        for file in files:
            per_record, per_gap = analyze_record(file)
            records.append(per_record)
            gaps.extend(per_gap)
    finally:
        kaleido.stop_sync_server(silence_warnings=True)
    save("per_record.csv", records)
    save("per_gap.csv", gaps)

    print(f"Records: {len(records)}; samples: {sum(z['samples'] for z in records)}; gaps: {len(gaps)}")
    print(f"Records without any gap: {sum(z['gaps'] == 0 for z in records)}")
    for key, description in (("gaps", "gaps per record"), ("percent_missing", "percent of time without data"),
                        ("longest_complete_segment_h", "longest complete segment (h)")):
        v = [z[key] for z in records]
        print(f"{description}: median {statistics.median(v)}, from {min(v)} to {max(v)}")

    print("\nGap length                  count  share | visible: whole record          | 24 h window")
    print("                                         | Matplotlib empty  Plotly empty | Matplotlib empty")
    lower = 0
    for upper, description in GROUPS:
        group = [p for p in gaps if lower < p["missing_samples"] <= upper]
        lower = upper
        if not group:
            print(f"{description:25} {0:5}")
            continue
        fraction_of = lambda key: f"{100 * sum(p[key] for p in group) / len(group):5.1f} %"
        print(f"{description:25} {len(group):5} {100 * len(group) / len(gaps):5.1f} % | "
              f"{fraction_of('whole_record_matplotlib_empty'):>17} {fraction_of('whole_record_plotly_empty'):>14} | "
              f"{fraction_of('day_matplotlib_empty'):>17}")
    print("\nVisible in total (of all gaps):")
    for key in [k for k in gaps[0] if k.startswith(("whole_record", "day_"))]:
        n = sum(p[key] for p in gaps)
        print(f"  {key:36} {n:5} ({100 * n / len(gaps):.1f} %)")


if __name__ == "__main__":
    main()
