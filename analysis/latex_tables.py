"""Assembles the LaTeX tables directly from the results."""
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from databases import DATABASES, eicu
from experiments import RESULTS_DIR, characteristics

DOCUMENT = HERE / "results" / "tables.tex"
NAMES = {"but_cgm": "BUT CGM", "big_ideas": "BIG IDEAs", "eicu": "eICU", "mimic3": "MIMIC-III",
          "vitaldb": "VitalDB", "ctu_ctg": "CTU-UHB"}
SIGNALS = {"but_cgm": "glucose", "big_ideas": "glucose", "eicu": "heart rate", "mimic3": "heart rate",
           "vitaldb": "heart rate", "ctu_ctg": "fetal HR"}
DISPLAYS = (("line_empty", "Line with break: blank column"), ("line_split", "Line with break: split ends"),
           ("highlighted", "Estimate drawn in red"), ("shade", "Shaded background"),
           ("matrix", r"\texttt{missingno} matrix, complete grid"),
           ("matrix_saved", r"\texttt{missingno} matrix, as stored"),
           ("strip_over_half", r"Presence strip, $>$half a column"),
           ("strip_25", r"Graded strip, shade $>$25\%"), ("strip_10", r"Graded strip, shade $>$10\%"),
           ("heatmap_record", "Value heatmap, one row"),
           ("heatmap_day", "Value heatmap, one row per day"), ("day_and_hour", "Presence, one row per day"))
PROCESSINGS = {"grid of 3 steps": "Grid, 3 steps", "grid of 12 steps": "Grid, 12 steps",
             "moving mean of 3 steps": "Moving mean, 3", "moving mean of 12 steps": "Moving mean, 12",
             "no downsampling": "No downsampling", "downsampling LTTB": "LTTB",
             "downsampling NaNM4": "NaNM4"}


def round_fmt(value):
    return int(math.floor(float(value) + 0.5))


def read_results(name, folder=RESULTS_DIR):
    with open(folder / name, encoding="utf-8") as in_file:
        return list(csv.DictReader(in_file))


def duration(seconds):
    if seconds < 120:
        return f"{round_fmt(seconds)}\\,s" if seconds >= 1 else f"{seconds:g}\\,s"
    if seconds < 7200:
        return f"{round_fmt(seconds / 60)}\\,min"
    return f"{round_fmt(seconds / 3600)}\\,h"


def characteristics_by_database():
    by_database = {}
    for b in DATABASES:
        records = eicu(10 ** 9) if b == "eicu" else DATABASES[b][0]()
        steps = dict.fromkeys(duration(c) for c in sorted(z.step for z in records))
        by_database[b] = dict(characteristics(records), steps=" or ".join(steps))
    return by_database


def table(environment, title, label, columns, header, table_rows, size=r"\footnotesize"):
    body = "\n".join(" & ".join(r) + r" \\" for r in table_rows)
    return (f"\\begin{{{environment}}}[t]\n\\centering\n\\caption{{{title}}}\n\\label{{{label}}}\n{size}\n"
            f"\\begin{{tabular}}{{{columns}}}\n\\hline\n" + " & ".join(header) + " \\\\\n\\hline\n" + body +
            f"\n\\hline\n\\end{{tabular}}\n\\end{{{environment}}}")


def for_gaps(all_items):
    table_rows = []
    for b, k in all_items.items():
        recorded = [f"{round_fmt(k[field])}\\% {description}" for field, description in
                     (("recorded_as_omitted_row", "omitted"), ("recorded_as_empty", "empty"),
                      ("recorded_as_sentinel", "zero")) if k[field] >= 0.5]
        table_rows.append([NAMES[b], f"{SIGNALS[b]}, {k['steps']}", f"{k['records']:,}", f"{k['gaps']:,}",
                       f"{k['percent_missing']:.1f}\\%", duration(k["gap_median_s"]),
                       duration(k["gap_p90_s"]), ", ".join(recorded)])
    return table("table*", "Gaps in the six databases (all downloaded records). A gap is a distance between "
                  "consecutive valid measurements of more than 1.5 sampling steps. Missing: share of expected samples.", "tab:gapstats", "llrrrrrl",
                  ["Database", "Signal, step", "Records", "Gaps", "Missing", "Median", "90th pct.", "Recorded as"],
                  table_rows)


def for_displays():
    r = {(x["method"], x["database"]): x for x in read_results("confidence.csv") + read_results("ends_display.csv") + read_results("strip_display.csv")}

    def cell(method, b):
        x = r.get((method, b))
        if x is None:
            return "--"
        return f"{round_fmt(x['percent'])} {{\\scriptsize({round_fmt(x['lower'])}--{round_fmt(x['upper'])})}}"

    table_rows = [[description] + [cell(method, b) for b in DATABASES] for method, description in DISPLAYS]
    return table("table*", "Percentage of real gaps that leave a trace on a chart of the whole record, 1,000 pixels "
                  "wide, with 95\\% bootstrap intervals over records. ``--'': record shorter than two days.",
                  "tab:displays", "l" + "r" * len(DATABASES), ["Display"] + [NAMES[b] for b in DATABASES], table_rows)


def for_processing():
    by_database = {b: {x["processing"]: x for x in read_results(f"{b}_processing.csv")} for b in DATABASES}
    ends = {(x["database"], x["processing"]): x["percent_split"] for x in read_results("ends_processing.csv")}

    def cell(b, name):
        if name not in by_database[b]:
            return "--"
        first_value = str(round_fmt(by_database[b][name]["percent_remaining"]))
        return f"{first_value}/{round_fmt(ends[(b, name)])}" if (b, name) in ends else first_value

    table_rows = [[description] + [cell(b, name) for b in DATABASES] for name, description in PROCESSINGS.items()]
    return table("table", "Percentage of gaps that survive processing (at most 100 records per database). Grid and "
                  "moving mean: in the data. Downsampling to 1,000 points: in the image, blank column/split ends, "
                  "records longer than 2,000 samples.", "tab:processing", "l" + "r" * len(DATABASES),
                  ["Processing", "BUT", "BIG", "eICU", "MIMIC", "Vital", "CTU"], table_rows,
                  size="\\scriptsize\n\\setlength{\\tabcolsep}{3pt}")


def for_m4():
    r = {x["database"]: x for x in read_results("m4_gaps.csv") if x["config"] == "mpl_1px" and x["width"] == "1000"}
    table_rows = []
    for b in DATABASES:
        if b in r and int(r[b]["records"]) >= 20:
            x = r[b]
            n = int(x["gaps"])
            table_rows.append([NAMES[b], x["records"], f"{n:,}"] + [str(round_fmt(100 * int(x[k]) / n)) for k in
                          ("column_all", "column_m4", "column_nanm4", "ends_all", "ends_m4", "ends_nanm4")])
    header = ["", "", "", "\\multicolumn{3}{c}{Blank column (\\%)}", "\\multicolumn{3}{c}{Split ends (\\%)}"]
    second_row = ["Database", "Rec.", "Gaps", "All", "M4", "NaNM4", "All", "M4", "NaNM4"]
    done = table("table", "Gaps visible with four points per pixel column, compared with all samples (records with "
                    "more than 4,000 samples; 1,000 pixels; 1-pixel Matplotlib line).", "tab:m4", "lrrrrrrrr",
                    header, table_rows, size="\\scriptsize\n\\setlength{\\tabcolsep}{3pt}")
    first_row = " & ".join(header) + " \\\\\n"
    return done.replace(first_row, first_row + " & ".join(second_row) + " \\\\\n")


def numbers():
    configs = ("mpl_1px", "mpl_default", "plotly_1px", "plotly_default", "altair_1px", "altair_default")
    p = {b: np.concatenate([np.load(d)["rows"] for d in sorted(RESULTS_DIR.glob(f"ends_*_{b}.npz"))]) for b in DATABASES}
    all_items = np.concatenate(list(p.values()))
    print("total gaps:", len(all_items) // (6 * 4))
    print("\nby drawing method, all databases and widths: blank column / split, in percent")
    for count, name in enumerate(configs):
        g = all_items[all_items[:, 1] == count]
        for description, m in (("below 1", g[:, 3] < 1), ("1 to 4", (g[:, 3] >= 1) & (g[:, 3] <= 4)), ("above 4", g[:, 3] > 4)):
            print(f"  {name:15} {description:7} {100 * g[m, 4].mean():6.2f} / {100 * g[m, 5].mean():6.2f}  ({int(m.sum())})")
    print("\nbelow 1 pixel, split by database (mpl_1px, all widths)")
    for b, g in p.items():
        g = g[g[:, 1] == 0]
        m = g[:, 3] < 1
        print(f"  {b:10} {100 * g[m, 5].mean():6.2f}  ({int(m.sum())})")

    print("\nfilling: error in standard deviations and lost peaks (%) by length")
    for b in DATABASES:
        g = read_results(f"{b}_fillings.csv")
        print(" ", b, "; ".join(f"{x['filling'][:3]} {x['length_samples']}: "
                              f"{float(x['mean_error_in_std']):.2f}/{float(x['percent_lost_peaks']):.0f}"
                              for x in g))

    print("\nM4 with 4 points per column, synthetic dense signal")
    g = read_results("m4_per_column.csv", HERE.parent / "synthetic" / "results")
    for name in ("M4", "NaNM4"):
        h = [x for x in g if x["procedure"] == name]
        same = sum((float(x["blank_columns"]) > 0) == (float(x["blank_without_downsampling"]) > 0) for x in h)
        no_gap = [float(x["diff_from_all_data"]) for x in h if x["length"] == "-"]
        with_gap = [float(x["diff_from_all_data"]) for x in h if x["length"] != "-"]
        print(f"  {name}: cases {len(h)}, same visibility {same}; pixel difference without a gap {max(no_gap):g}, "
              f"with a gap at most {max(with_gap):g}")

    print("\nshare of gaps shorter than one column (1000 pixels) and records with gaps")
    for b in DATABASES:
        g = p[b][(p[b][:, 1] == 0) & (p[b][:, 2] == 1000)]
        print(f"  {b:10} below 1 pixel {100 * np.mean(g[:, 3] < 1):5.1f} %, above 4 {100 * np.mean(g[:, 3] > 4):5.1f} %,"
              f" records with gaps {len(np.unique(g[:, 0]))}")


def main():
    if sys.argv[1:] == ["numbers"]:
        numbers()
        return
    tables = (for_gaps(characteristics_by_database()), for_displays(), for_processing(), for_m4())
    DOCUMENT.parent.mkdir(exist_ok=True)
    DOCUMENT.write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    print(f"tables written to {DOCUMENT.relative_to(HERE)}")


if __name__ == "__main__":
    main()
