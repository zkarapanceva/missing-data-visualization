"""Downloads selected parts of the other databases (all open access)."""
import csv
import io
import random
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from download import fetch, listing

DATA_DIR = HERE.parent / "data"
FILES = "https://physionet.org/files/"
SEED = 7
N_MIMIC = 60
N_VITALDB = 60


def save(destination, data):
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def download_file(url, destination, size=None):
    if destination.exists() and (size is None or destination.stat().st_size == size):
        return destination.stat().st_size
    data = fetch(url)
    if size is not None and len(data) != size:
        raise RuntimeError(f"{destination.name}: expected {size} bytes, got {len(data)}")
    save(destination, data)
    return len(data)


def eicu():
    root = FILES + "eicu-crd-demo/2.0.1/"
    sizes = listing(root)
    return sum(download_file(root + name, DATA_DIR / "eicu_demo" / name, int(sizes[name]))
               for name in ("vitalPeriodic.csv.gz", "patient.csv.gz", "LICENSE.txt") if name in sizes)


def big_ideas():
    root = FILES + "big-ideas-glycemic-wearable/1.1.3/"
    total = 0
    for count in range(1, 17):
        folder = f"{count:03d}/"
        sizes = listing(root + folder)
        name = f"Dexcom_{count:03d}.csv"
        total += download_file(root + folder + name, DATA_DIR / "big_ideas" / name, int(sizes[name]))
    return total


def ctu():
    target_dir = DATA_DIR / "ctu_ctg"
    if len(list(target_dir.glob("*.dat"))) >= 552:
        return sum(f.stat().st_size for f in target_dir.iterdir())
    archive = zipfile.ZipFile(io.BytesIO(fetch("https://physionet.org/content/ctu-uhb-ctgdb/get-zip/1.0.0/")))
    for item in archive.namelist():
        name = item.rsplit("/", 1)[-1]
        if re.fullmatch(r"\d{4}\.(dat|hea)", name):
            save(target_dir / name, archive.read(item))
    return sum(f.stat().st_size for f in target_dir.iterdir())


def header(text):
    rows = [r for r in text.splitlines() if r and not r.startswith("#")]
    parts = rows[0].split()
    frequency = float(parts[2].split("/")[0])
    count = int(parts[3])
    signals = [r.split(maxsplit=8) for r in rows[1:1 + int(parts[1])]]
    return frequency, count, signals


def mimic():
    root = FILES + "mimic3wdb/1.0/"
    adults = {r.strip().rstrip("/") for r in fetch(root + "RECORDS-adults").decode().splitlines()}
    all_items = [r.strip() for r in fetch(root + "RECORDS-numerics").decode().splitlines() if r.strip()]
    all_items = [r for r in all_items if r.rsplit("/", 1)[0] in adults]
    random.Random(SEED).shuffle(all_items)
    target_dir, selected, total, inspected = DATA_DIR / "mimic3_numerics", [], 0, 0
    for path in all_items:
        if len(selected) == N_MIMIC:
            break
        inspected += 1
        name = path.rsplit("/", 1)[-1]
        header_line = fetch(root + path + ".hea").decode("utf-8", "replace")
        frequency, count, signals = header(header_line)
        formats = {s[1] for s in signals}
        names = {s[-1].strip() for s in signals}
        if count / frequency < 24 * 3600 or "HR" not in names or formats != {"16"}:
            continue
        save(target_dir / f"{name}.hea", header_line.encode())
        total += download_file(root + path + ".dat", target_dir / f"{name}.dat", count * len(signals) * 2)
        selected.append(name)
        print(f"  MIMIC-III: {len(selected)}/{N_MIMIC} ({name}, {count / frequency / 3600:.0f} h)", flush=True)
    print(f"  MIMIC-III: {inspected} records inspected to find {len(selected)} that meet the condition")
    return total


def vitaldb():
    root = FILES + "vitaldb/1.0.0/"
    sizes = listing(root)
    total = download_file(root + "clinical_data.csv", DATA_DIR / "vitaldb" / "clinical_data.csv",
                            int(sizes["clinical_data.csv"]))
    with open(DATA_DIR / "vitaldb" / "clinical_data.csv", encoding="utf-8-sig", newline="") as in_file:
        long_records = [int(r["caseid"]) for r in csv.DictReader(in_file)
                 if float(r["caseend"]) - float(r["casestart"]) >= 2 * 3600]
    selected = sorted(random.Random(SEED).sample(long_records, N_VITALDB))
    files = listing(root + "vital_files/")
    for index_no, case_id in enumerate(selected, 1):
        name = f"{case_id:04d}.vital"
        total += download_file(root + "vital_files/" + name, DATA_DIR / "vitaldb" / name, int(files[name]))
        print(f"  VitalDB: {index_no}/{len(selected)} ({name})", flush=True)
    return total


def main():
    selection = sys.argv[1:] or ["eicu", "big_ideas", "ctu", "mimic", "vitaldb"]
    procedures = {"eicu": eicu, "big_ideas": big_ideas, "ctu": ctu, "mimic": mimic, "vitaldb": vitaldb}
    for name in selection:
        print(f"{name}: starting", flush=True)
        try:
            print(f"{name}: done, {procedures[name]() / 1e6:.1f} MB", flush=True)
        except Exception as error:
            print(f"{name}: FAILED ({type(error).__name__}: {error})", flush=True)


if __name__ == "__main__":
    main()
