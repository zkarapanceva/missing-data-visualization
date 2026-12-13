"""Draws the line only, in a plotting area of exactly the given width and with the same axes."""
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from PIL import Image

WIDTH = 1000
HEIGHT = 300
DPI = 100


def limits_of(times, values):
    largest_value = float(np.nanmax(values))
    return (float(times[0]), float(times[-1])), (-0.05 * largest_value, 1.1 * largest_value)


def to_gray(png_data):
    return np.asarray(Image.open(io.BytesIO(png_data)).convert("L"))


def draw_matplotlib(times, values, limits, simplification=False):
    with plt.rc_context({"path.simplify": simplification}):
        image = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI)
        ax = image.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.plot(times, values, color="black", linewidth=72 / DPI,
                  antialiased=False, solid_capstyle="butt")
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
        out_file = io.BytesIO()
        image.savefig(out_file, format="png", dpi=DPI)
        plt.close(image)
    return to_gray(out_file.getvalue())


def draw_plotly(times, values, limits, simplification=False):
    image = go.Figure(go.Scatter(x=times, y=values, mode="lines",
                                 line=dict(color="black", width=1, simplify=simplification)))
    image.update_layout(template="none", width=WIDTH, height=HEIGHT, showlegend=False,
                        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="white", plot_bgcolor="white")
    image.update_xaxes(visible=False, range=list(limits[0]))
    image.update_yaxes(visible=False, range=list(limits[1]))
    return to_gray(image.to_image(format="png", scale=1))


def altair_spec(limits, width, height, **line):
    import altair as alt

    chart = (alt.Chart(alt.Data(values=[])).mark_line(color="black", **line)
              .encode(x=alt.X("t:Q", scale=alt.Scale(domain=list(limits[0]), nice=False, zero=False), axis=None),
                      y=alt.Y("v:Q", scale=alt.Scale(domain=list(limits[1]), nice=False, zero=False), axis=None))
              .properties(width=width, height=height, autosize=alt.AutoSizeParams(type="none"), padding=0)
              .configure_view(stroke=None))
    description = chart.to_dict()
    description.pop("datasets", None)
    return description


def draw_altair_spec(description, times, values):
    import vl_convert

    description["data"] = {"values": [{"t": t, "v": v if v == v else None}
                               for t, v in zip(np.asarray(times).tolist(), np.asarray(values).tolist())]}
    version = description["$schema"].rsplit("/v", 1)[1].rsplit(".", 2)[0]
    return to_gray(vl_convert.vegalite_to_png(description, vl_version=version, scale=1))


def draw_altair(times, values, limits, simplification=False):
    return draw_altair_spec(altair_spec((limits[0], limits[1]), WIDTH, HEIGHT, strokeWidth=1), times, values)


LIBRARIES = {"matplotlib": draw_matplotlib, "plotly": draw_plotly, "altair": draw_altair}
