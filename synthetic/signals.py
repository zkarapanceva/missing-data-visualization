"""Two synthetic signals that are identical on every run (fixed seed)."""
import numpy as np

SEED = 7


def glucose_signal():
    generator = np.random.default_rng(SEED)
    times = np.arange(0, 10 * 24 * 60, 5, dtype=float)
    values = 5.5 + 0.4 * np.sin(2 * np.pi * times / (24 * 60))
    for day in range(10):
        for hour in (8, 13, 19):
            middle = day * 24 * 60 + hour * 60 + generator.normal(0, 30)
            height = generator.uniform(1.5, 4.0)
            values += height * np.exp(-0.5 * ((times - middle) / 40) ** 2)
    values += generator.normal(0, 0.12, times.size)
    return times, values


def dense_signal():
    generator = np.random.default_rng(SEED + 1)
    times = np.arange(0, 4 * 60 * 60, 1, dtype=float)
    slow_wave = np.convolve(generator.normal(0, 40, times.size), np.ones(600) / 600, mode="same")
    values = 75 + 6 * np.sin(2 * np.pi * times / 3600) + slow_wave + generator.normal(0, 1.2, times.size)
    for start in generator.integers(100, times.size - 100, size=40):
        duration = int(generator.integers(2, 5))
        values[start:start + duration] += generator.uniform(20, 35)
    return times, values


SIGNALS = {
    "glucose": (glucose_signal, {1: "5 min", 3: "15 min", 12: "1 h", 72: "6 h"}),
    "dense": (dense_signal, {5: "5 s", 30: "30 s", 300: "5 min", 1200: "20 min"}),
}
