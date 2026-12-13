"""Artificial block gaps with known position and length."""
import numpy as np

RECORDS = ("empty", "omitted", "zero")


def positions(n_values, length, max_records, seed=11):
    generator = np.random.default_rng(seed + length)
    first_value = int(0.05 * n_values)
    last_value = int(0.95 * n_values) - length
    return [int(p) for p in generator.integers(first_value, last_value, size=max_records)]


def with_a_gap(times, values, start, length, record):
    end = start + length
    if record == "omitted":
        keep = np.ones(times.size, dtype=bool)
        keep[start:end] = False
        return times[keep], values[keep]

    new_ones = values.copy()
    if record == "empty":
        new_ones[start:end] = np.nan
    elif record == "zero":
        new_ones[start:end] = 0.0
    elif record == "filled":
        new_ones[start:end] = np.interp(
            times[start:end],
            [times[start - 1], times[end]],
            [values[start - 1], values[end]],
        )
    else:
        raise ValueError(f"Unknown encoding: {record}")
    return times, new_ones
