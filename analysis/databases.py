"""Loads every selected database into the same form (`Record`)."""
import csv
import datetime as dt
import gzip
import random
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "synthetic"))

from compare_displays import Record

DATA_DIR = HERE.parent / "data"
SEED = 7


def but_cgm():
    return [Record(d) for d in sorted((DATA_DIR / "but_cgm").glob("*_CGM.csv"))]


def big_ideas():
    records = []
    for file in sorted((DATA_DIR / "big_ideas").glob("Dexcom_*.csv")):
        with open(file, encoding="utf-8-sig", newline="") as in_file:
            rows = list(csv.DictReader(in_file))
        time_column = next(k for k in rows[0] if k.startswith("Timestamp"))
        glucose_column = next(k for k in rows[0] if k.startswith(("Glucose Value", "Value")))
        pairs = []
        for r in rows:
            if not r[time_column] or r.get("Event Type", "EGV") != "EGV":
                continue
            try:
                value = float(r[glucose_column])
            except ValueError:
                value = np.nan
            pairs.append((dt.datetime.fromisoformat(r[time_column].replace("T", " ")), value))
        pairs.sort(key=lambda p: p[0])
        first_one = pairs[0][0]
        times = np.array([(t - first_one).total_seconds() for t, _ in pairs])
        midnight = -(first_one.hour * 3600 + first_one.minute * 60 + first_one.second)
        records.append(Record.from_arrays(file.stem, times, np.array([v for _, v in pairs]), 300, midnight))
    return records


def eicu(max_records=100):
    root = DATA_DIR / "eicu_demo"
    with gzip.open(root / "patient.csv.gz", "rt", encoding="utf-8") as in_file:
        admission = {r["patientunitstayid"]: r["unitadmittime24"] for r in csv.DictReader(in_file)}
    stays = defaultdict(dict)
    with gzip.open(root / "vitalPeriodic.csv.gz", "rt", encoding="utf-8") as in_file:
        for r in csv.DictReader(in_file):
            value = float(r["heartrate"]) if r["heartrate"] else np.nan
            stays[r["patientunitstayid"]].setdefault(int(r["observationoffset"]), value)
    suitable = []
    for stay, samples in stays.items():
        minutes = sorted(samples)
        measured = sum(np.isfinite(samples[m]) for m in minutes)
        if minutes[-1] - minutes[0] >= 24 * 60 and measured >= len(minutes) / 2:
            suitable.append(stay)
    selected = random.Random(SEED).sample(sorted(suitable), min(max_records, len(suitable)))
    records = []
    for stay in sorted(selected):
        minutes = sorted(stays[stay])
        times = (np.array(minutes, dtype=float) - minutes[0]) * 60
        hour, minute, second = (int(x) for x in admission[stay].split(":"))
        midnight = -((hour * 3600 + minute * 60 + second + minutes[0] * 60) % 86400)
        records.append(Record.from_arrays(stay, times, np.array([stays[stay][m] for m in minutes]), 300, midnight))
    return records


def wfdb_signal(header, signal_name):
    rows = [r for r in header.read_text(encoding="utf-8", errors="replace").splitlines()
              if r and not r.startswith("#")]
    header_line = rows[0].split()
    n_signals, frequency = int(header_line[1]), float(header_line[2].split("/")[0])
    descriptions = [r.split(maxsplit=8) for r in rows[1:1 + n_signals]]
    place = next(i for i, o in enumerate(descriptions) if o[-1].strip() == signal_name)
    description = descriptions[place]
    gain = description[2].split("/")[0]
    base = float(gain.split("(")[1].rstrip(")")) if "(" in gain else float(description[4])
    raw = np.fromfile(header.with_suffix(".dat"), dtype="<i2").reshape(-1, n_signals)[:, place]
    values = (raw.astype(float) - base) / (float(gain.split("(")[0]) or 200.0)
    values[raw == -32768] = np.nan
    midnight = 0.0
    if len(header_line) > 4 and ":" in header_line[4]:
        parts = [float(x) for x in header_line[4].split(":")]
        while len(parts) < 3:
            parts.insert(0, 0.0)
        midnight = -(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return np.arange(values.size) / frequency, values, 1 / frequency, midnight


def mimic3():
    records = []
    for header in sorted((DATA_DIR / "mimic3_numerics").glob("*.hea")):
        times, values, step, midnight = wfdb_signal(header, "HR")
        if np.isfinite(values[values != 0]).sum() > 100:
            records.append(Record.from_arrays(header.stem, times, values, step, midnight, sentinel=0.0))
    return records


def ctu_ctg():
    records = []
    for header in sorted((DATA_DIR / "ctu_ctg").glob("*.hea")):
        times, values, step, _ = wfdb_signal(header, "FHR")
        records.append(Record.from_arrays(header.stem, times, values, step, sentinel=0.0))
    return records


def vital_signal(file, signal_name):
    b = gzip.decompress(file.read_bytes())
    if b[:4] != b"VITA":
        raise ValueError(f"{file.name}: not a .vital file")
    place = 10 + struct.unpack_from("<H", b, 8)[0]

    def arr(lo):
        length = struct.unpack_from("<I", b, lo)[0]
        return b[lo + 4:lo + 4 + length].decode("utf-8", "replace"), lo + 4 + length

    devices, requested, kind, time_list, values = {}, None, None, [], []
    formats = {1: "<f", 2: "<d", 3: "<b", 4: "<B", 5: "<h", 6: "<H", 7: "<i", 8: "<I"}
    while place + 5 <= len(b):
        packet_type, length = b[place], struct.unpack_from("<I", b, place + 1)[0]
        start = place + 5
        place = start + length
        if place > len(b):
            break
        if packet_type == 9:
            device_id = struct.unpack_from("<I", b, start)[0]
            _, lo = arr(start + 4)
            devices[device_id] = arr(lo)[0]
        elif packet_type == 0:
            record_type, signal_kind, record_format = struct.unpack_from("<HBB", b, start)
            name, lo = arr(start + 4)
            _, lo = arr(lo)
            device_id = struct.unpack_from("<I", b, lo + 4 + 4 + 4 + 4 + 8 + 8 + 1)[0]
            if f"{devices.get(device_id, '')}/{name}" == signal_name:
                requested, kind = record_type, formats[record_format]
        elif packet_type == 1:
            info_length = struct.unpack_from("<H", b, start)[0]
            when, record_type = struct.unpack_from("<dH", b, start + 2)
            if record_type == requested:
                time_list.append(when)
                values.append(struct.unpack_from(kind, b, start + 2 + info_length)[0])
    order = np.argsort(time_list, kind="stable")
    return np.array(time_list)[order], np.array(values, dtype=float)[order]


def vitaldb():
    records = []
    for file in sorted((DATA_DIR / "vitaldb").glob("*.vital")):
        times, values = vital_signal(file, "Solar8000/HR")
        if times.size < 100:
            continue
        unique_values = np.concatenate(([True], np.diff(times) > 0))
        times, values = times[unique_values] - times[0], values[unique_values]
        step = float(np.median(np.diff(times)))
        records.append(Record.from_arrays(file.stem, times, values, step, sentinel=0.0))
    return records


DATABASES = {
    "but_cgm": (but_cgm, "BUT CGM: glucose, wearables", "mmol/L"),
    "big_ideas": (big_ideas, "BIG IDEAs: glucose, wearables", "mg/dL"),
    "eicu": (eicu, "eICU demo: heart rate, intensive care, every 5 min", "beats/min"),
    "mimic3": (mimic3, "MIMIC-III: heart rate, intensive care", "beats/min"),
    "vitaldb": (vitaldb, "VitalDB: heart rate, surgery", "beats/min"),
    "ctu_ctg": (ctu_ctg, "CTU-UHB: fetal heart rate, labour", "beats/min"),
}
