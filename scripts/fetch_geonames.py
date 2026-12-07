"""Download the GeoNames dump for Germany (CC BY 4.0).

DE.zip contains one row per geographical feature (towns, villages, rivers, ...).
admin1CodesASCII.txt maps the first-level admin codes (e.g. "DE.02") to the
Bundesland names, so we do not have to hard-code that mapping.

Output: data/raw/geonames/DE.txt and data/raw/geonames/admin1CodesASCII.txt
"""
import zipfile
from pathlib import Path

import requests

OUT_DIR = Path("data/raw/geonames")
BASE = "https://download.geonames.org/export/dump/"


def download(name):
    path = OUT_DIR / name
    if not path.exists():
        r = requests.get(BASE + name, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"{name}: {len(r.content) // 1024} KB")
    return path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = download("DE.zip")
    download("admin1CodesASCII.txt")
    with zipfile.ZipFile(zip_path) as z:
        z.extract("DE.txt", OUT_DIR)  # extract only the data file, nothing else from the archive


if __name__ == "__main__":
    main()
