"""Whether a gap stays visible after downsampling (dense signal only, Matplotlib)."""
import numpy as np
import tsdownsample

from rendering import WIDTH, draw_matplotlib
from image_metrics import blank_columns, differing_pixels
from gaps import positions, with_a_gap

N_POINTS = 4 * WIDTH

PROCEDURES = {
    "M4": tsdownsample.M4Downsampler(),
    "NaNM4": tsdownsample.NaNM4Downsampler(),
    "MinMax": tsdownsample.MinMaxDownsampler(),
    "NaNMinMax": tsdownsample.NaNMinMaxDownsampler(),
    "LTTB": tsdownsample.LTTBDownsampler(),
    "EveryNth": tsdownsample.EveryNthDownsampler(),
}


def selected_places(procedure, times, values):
    in_file = (values,) if isinstance(procedure, tsdownsample.EveryNthDownsampler) else (times, values)
    places = procedure.downsample(*in_file, n_out=N_POINTS)
    return np.unique(np.asarray(places).astype(np.int64))


def reduce_points(procedure, times, values):
    places = selected_places(procedure, times, values)
    return times[places], values[places]


def m4_per_column(times, values, lengths, limits, n_positions):
    columns = np.minimum(((times - times[0]) / (times[-1] - times[0]) * WIDTH).astype(int), WIDTH - 1)
    x = columns + 0.5
    column_limits = ((0.0, float(WIDTH)), limits[1])
    cases = [("-", 0, 0)] + [(description, d, p) for d, description in lengths.items()
                               for p in positions(times.size, d, n_positions)]
    rows = []
    for description, length, start in cases:
        y = values if length == 0 else with_a_gap(times, values, start, length, "empty")[1]
        all_items = draw_matplotlib(x, y, column_limits)
        for name in ("M4", "NaNM4"):
            places = selected_places(PROCEDURES[name], times, y)
            reduced = draw_matplotlib(x[places], y[places], column_limits)
            rows.append(dict(procedure=name, length=description, position=start,
                               blank_columns=blank_columns(reduced),
                               blank_without_downsampling=blank_columns(all_items),
                               diff_from_all_data=differing_pixels(reduced, all_items)))
    return rows


def examine(times, values, lengths, limits, n_positions):
    rows = []
    full = draw_matplotlib(times, values, limits)
    for name, procedure in PROCEDURES.items():
        reduced = draw_matplotlib(*reduce_points(procedure, times, values), limits)
        rows.append(dict(procedure=name, record="no gap", length="-", position="-",
                           blank_columns=blank_columns(reduced),
                           blank_without_downsampling=blank_columns(full),
                           diff_from_all_data=differing_pixels(reduced, full)))
    for length, description in lengths.items():
        for start in positions(times.size, length, n_positions):
            for record in ("empty", "omitted"):
                x, y = with_a_gap(times, values, start, length, record)
                all_items = draw_matplotlib(x, y, limits)
                for name, procedure in PROCEDURES.items():
                    reduced = draw_matplotlib(*reduce_points(procedure, x, y), limits)
                    rows.append(dict(procedure=name, record=record, length=description, position=start,
                                       blank_columns=blank_columns(reduced),
                                       blank_without_downsampling=blank_columns(all_items),
                                       diff_from_all_data=differing_pixels(reduced, all_items)))
    return rows
