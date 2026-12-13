"""Downloads only the files of BUT CGM 1.0.0 needed here (open access, CC BY 4.0)."""
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://physionet.org/files/but-cgm/1.0.0/"
TARGET_DIR = Path(__file__).resolve().parent.parent / "data" / "but_cgm"
OVERVIEW_FILES = ["data_completness.csv", "data_completness_code.csv", "measurement_starts_and_ends.csv"]


def fetch(url, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as answer:
                return answer.read()
        except (urllib.error.URLError, TimeoutError) as error:
            temporary = not isinstance(error, urllib.error.HTTPError) or error.code in (429, 500, 502, 503, 504)
            if not temporary or attempt == attempts:
                raise
            print(f"  temporary error ({error}); retrying in {5 * attempt} s", flush=True)
            time.sleep(5 * attempt)


def listing(url):
    text = fetch(url).decode("utf-8", "replace")
    entries = re.findall(r'<a href="([^"?]+)">[^<]*</a>\s*([^\n<]*)', text)
    return {name: rest.split()[-1] for name, rest in entries if rest.split()}


def download(path, size):
    name = path.rsplit("/", 1)[-1]
    destination = TARGET_DIR / name
    if destination.exists() and destination.stat().st_size == size:
        return size
    data = fetch(BASE_URL + path)
    if len(data) != size:
        raise RuntimeError(f"{name}: expected {size} bytes, got {len(data)}")
    destination.write_bytes(data)
    return size


def main():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    root = listing(BASE_URL)
    total = sum(download(name, int(root[name])) for name in OVERVIEW_FILES)

    folders = sorted(name for name in root if re.fullmatch(r"\d{6}/", name))
    without_glucose = []
    for folder in folders:
        name = f"{folder[:-1]}_CGM.csv"
        files = listing(BASE_URL + folder)
        if name in files:
            total += download(folder + name, int(files[name]))
        else:
            without_glucose.append(folder[:-1])

    count = len(list(TARGET_DIR.glob("*_CGM.csv")))
    print(f"Records: {len(folders)}; glucose files: {count}; without glucose: {', '.join(without_glucose) or 'none'}")
    print(f"Downloaded {total / 1e6:.2f} MB in total into {TARGET_DIR}")


if __name__ == "__main__":
    main()
