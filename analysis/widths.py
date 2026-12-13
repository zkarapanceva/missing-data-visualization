"""Whether the pixel rule holds at other chart widths, for Plotly and Altair and with default settings."""
import io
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
from rendering import HEIGHT, altair_spec, draw_altair_spec, to_gray
from experiments import MAX_RECORDS, RESULTS_DIR, save
from visibility_curve import SHORT_NAMES

WIDTHS = (300, 600, 1000, 2000)
VARIANTS = {
    "mpl_1px": ("matplotlib", False, "Matplotlib, 1-pixel line"),
    "mpl_default": ("matplotlib", True, "Matplotlib, default settings"),
    "plotly_1px": ("plotly", False, "Plotly, 1-pixel line"),
    "plotly_default": ("plotly", True, "Plotly, default settings"),
    "altair_1px": ("altair", False, "Altair, 1-pixel line"),
    "altair_default": ("altair", True, "Altair, default settings"),
}
DARK_THRESHOLD = 200
WHITE = 250
BOUNDS = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, np.inf]
LABELS = ["below 0.5", "0,5–1", "1–1,5", "1,5–2", "2–3", "3–4", "4–5", "5–6", "above 6"]


def draw(x, y, limits, width, variant):
    library, basic, _ = VARIANTS[variant]
    if library == "matplotlib":
        with plt.style.context("default"):
            if not basic:
                plt.rcParams["path.simplify"] = False
            image = plt.figure(figsize=(width / 100, HEIGHT / 100), dpi=100)
            ax = image.add_axes((0, 0, 1, 1))
            ax.set_axis_off()
            config = {} if basic else dict(linewidth=0.72, antialiased=False, solid_capstyle="butt")
            ax.plot(x, y, color="black", **config)
            ax.set_xlim(*limits[0])
            ax.set_ylim(*limits[1])
            out_file = io.BytesIO()
            image.savefig(out_file, format="png", dpi=100)
            plt.close(image)
        gray = to_gray(out_file.getvalue())
    elif library == "plotly":
        import plotly.graph_objects as go

        line = dict(color="black") if basic else dict(color="black", width=1, simplify=False)
        image = go.Figure(go.Scatter(x=x, y=y, mode="lines", line=line))
        image.update_layout(template="none", width=width, height=HEIGHT, showlegend=False,
                            margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
        image.update_xaxes(visible=False, range=list(limits[0]))
        image.update_yaxes(visible=False, range=list(limits[1]))
        gray = to_gray(image.to_image(format="png", scale=1))
    else:
        line = {} if basic else dict(strokeWidth=1)
        gray = draw_altair_spec(altair_spec(limits, width, HEIGHT, **line), x, y)
    if gray.shape != (HEIGHT, width):
        raise ValueError(f"the image is {gray.shape[1]}x{gray.shape[0]}, expected {width}x{HEIGHT}")
    return gray


def no_line(gray, threshold):
    return ~(gray < threshold).any(axis=0)


def controls(variants):
    x = np.arange(5000, dtype=float)
    full_signal = 100 + 10 * np.sin(x / 80)
    broken = full_signal.copy()
    broken[2000:2500] = np.nan
    limits = ((0.0, 4999.0), (-6.0, 121.0))
    failed = 0
    for variant in variants:
        for width in WIDTHS:
            blank_full = int(no_line(draw(x, full_signal, limits, width, variant), DARK_THRESHOLD).sum())
            blank_broken = int(no_line(draw(x, broken, limits, width, variant), DARK_THRESHOLD).sum())
            ok = blank_full == 0 and abs(blank_broken - 0.1 * width) <= 4
            failed += not ok
            print(f"  control {variant:15} {width:5} px: full {blank_full}, with gap {blank_broken} "
                  f"(expected about {0.1 * width:.0f}) {'ok' if ok else 'NOT OK'}", flush=True)
    return failed


def samples(library):
    variants = [v for v, (b, _, _) in VARIANTS.items() if b == library]
    failed = controls(variants)
    if failed:
        sys.exit(f"{failed} controls did not pass; the measurement is not run")
    rows = []
    for database_index, (database, (load, _, _)) in enumerate(DATABASES.items()):
        records = load()
        if len(records) > MAX_RECORDS:
            records = random.Random(SEED).sample(records, MAX_RECORDS)
        for z in records:
            if not z.gaps:
                continue
            for variant in variants:
                for width in WIDTHS:
                    gray = draw(z.empty_x, z.empty_y, z.limits, width, variant)
                    dark, white = no_line(gray, DARK_THRESHOLD), no_line(gray, WHITE)
                    place = (z.times - z.times[0]) / (z.times[-1] - z.times[0]) * width
                    for i, _ in z.gaps:
                        lo, hi = min(int(place[i]), width - 1), min(int(place[i + 1]), width - 1)
                        rows.append((database_index, width, list(VARIANTS).index(variant),
                                       place[i + 1] - place[i], dark[lo:hi + 1].any(), white[lo:hi + 1].any()))
        print(f"  database done: {database}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS_DIR / f"widths_{library}.npz", rows=np.array(rows, dtype=float))


def percent(arr):
    return round(float(100 * np.mean(arr)), 1) if len(arr) else None


def summarize():
    files = sorted(RESULTS_DIR.glob("widths_*.npz"))
    if not files:
        sys.exit("no measured data; run with matplotlib, plotly or altair first")
    r = np.concatenate([np.load(d)["rows"] for d in files])
    database, width, variant, distance = r[:, 0], r[:, 1], r[:, 2], r[:, 3]
    visible, visible_strict = r[:, 4].astype(bool), r[:, 5].astype(bool)
    present = [(i, name) for i, name in enumerate(VARIANTS) if (variant == i).any()]

    bounds, by_database, curves = [], [], []
    for i, name in present:
        for sh in WIDTHS:
            m = (variant == i) & (width == sh)
            bounds.append(dict(
                variant=name, width=sh, gaps=int(m.sum()),
                percent_visible=percent(visible[m]), percent_visible_strict=percent(visible_strict[m]),
                min_distance_visible=round(float(distance[m & visible].min()), 2),
                max_distance_invisible=round(float(distance[m & ~visible].max()), 2),
            ))
            for count, database_name in enumerate(DATABASES):
                by_database.append(dict(database=database_name, variant=name, width=sh, gaps=int((m & (database == count)).sum()),
                                    percent_visible=percent(visible[m & (database == count)])))
            for lo, hi, description in zip(BOUNDS, BOUNDS[1:], LABELS):
                g = m & (distance >= lo) & (distance < hi)
                curves.append(dict(variant=name, width=sh, distance_pixels=description, gaps=int(g.sum()),
                                  percent_visible=percent(visible[g])))
    save("widths_bounds.csv", bounds)
    save("widths_by_database.csv", by_database)
    save("widths_curves.csv", curves)

    print("\nBounds of the rule (distance between neighbouring samples in pixels)")
    print(f"{'variant':16}{'width':>7}{'gaps':>9}{'visible':>9}{'strict':>8}{'first visible':>15}{'last invisible':>19}")
    for g in bounds:
        print(f"{g['variant']:16}{g['width']:7}{g['gaps']:9}{g['percent_visible']:8}%{g['percent_visible_strict']:7}%"
              f"{g['min_distance_visible']:15}{g['max_distance_invisible']:19}")

    print("\nShare visible by distance (all databases together)")
    print(f"{'variant':16}{'width':>7}" + "".join(f"{o:>9}" for o in LABELS))
    for i, name in present:
        for sh in WIDTHS:
            values = [k["percent_visible"] for k in curves if k["variant"] == name and k["width"] == sh]
            print(f"{name:16}{sh:7}" + "".join(f"{'-':>9}" if v is None else f"{v:8.0f}%" for v in values))

    print("\nShare of visible gaps by database")
    print(f"{'variant':16}{'width':>7}" + "".join(f"{SHORT_NAMES[b]:>11}" for b in DATABASES))
    for i, name in present:
        for sh in WIDTHS:
            values = [p["percent_visible"] for p in by_database if p["variant"] == name and p["width"] == sh]
            print(f"{name:16}{sh:7}" + "".join(f"{v:10.0f}%" for v in values))

    image, fields = plt.subplots(3, 2, figsize=(11, 11), dpi=110, sharex=True, sharey=True)
    for ax, (name, (_, _, description)) in zip(fields.flat, VARIANTS.items()):
        for sh in WIDTHS:
            values = [k["percent_visible"] if k["gaps"] >= 10 else np.nan
                         for k in curves if k["variant"] == name and k["width"] == sh]
            if values:
                ax.plot(range(len(values)), values, marker="o", linewidth=1.5, label=f"{sh} pixels")
        ax.set_title(description, fontsize=11)
        ax.set_xticks(range(len(LABELS)), LABELS, rotation=30, fontsize=9)
        ax.grid(alpha=0.3)
    for ax in fields[:, 0]:
        ax.set_ylabel("visible gaps (%)")
    for ax in fields[-1]:
        ax.set_xlabel("distance between neighbouring samples (pixels)")
    fields[0, 0].legend(title="chart width", fontsize=9)
    image.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    image.savefig(HERE / "figures" / "widths.png")
    print(f"\nFigure: {HERE / 'figures' / 'widths.png'}")


def main():
    for library in sys.argv[1:]:
        if library == "plotly":
            import kaleido

            kaleido.start_sync_server(silence_warnings=True)
            try:
                samples(library)
            finally:
                kaleido.stop_sync_server(silence_warnings=True)
        else:
            samples(library)
    summarize()


if __name__ == "__main__":
    main()
