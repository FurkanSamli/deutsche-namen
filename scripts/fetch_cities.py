"""Download first-name statistics of newborns from city open-data portals.

These files contain real counts (how many babies got each name in a year),
so they complement Wikidata for recent decades. All of them come from
Bayern (München) or NRW (Köln, Bonn, Münster), which is a known limitation.

Licenses: München and Münster dl-by-de/2.0, Köln dl-zero-de/2.0, Bonn CC0.
Bonn 2010-2020 is published under a closed license, so only 2021+ is used.

Output: data/raw/cities/<city>/<original file name>.csv
"""
import time
from pathlib import Path
from urllib.parse import unquote

import requests

OUT_DIR = Path("data/raw/cities")
HEADERS = {"User-Agent": "deutsche-namen-data-fetch/0.1 (student ML project)"}

MUENCHEN = "https://opendata.muenchen.de/api/3/action/package_show"
OPEN_NRW = "https://ckan.open.nrw.de/api/3/action/package_show"

# (city, CKAN API, dataset ids)
DATASETS = [
    ("muenchen", MUENCHEN, ["vornamen-von-neugeborenen"]),
    ("koeln", OPEN_NRW, ["vornamen-2010-2018-k", "vornamen-2019-2022-k", "vornamen-2023-k"]),
    ("bonn", OPEN_NRW, [f"vornamen-von-neugeborenen-im-jahr-{y}-bn" for y in range(2021, 2026)]),
    ("muenster", OPEN_NRW, ["vornamenstatistik-fur-neugeborene-nach-geburtsjahr-in-munster-ms"]),
]


def csv_urls(api, dataset_id):
    """Ask the CKAN API for all CSV resources of one dataset."""
    r = requests.get(api, params={"id": dataset_id}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    resources = r.json()["result"]["resources"]
    return [res["url"] for res in resources if res["url"].lower().endswith(".csv")]


def main():
    for city, api, dataset_ids in DATASETS:
        city_dir = OUT_DIR / city
        city_dir.mkdir(parents=True, exist_ok=True)
        for dataset_id in dataset_ids:
            for url in csv_urls(api, dataset_id):
                path = city_dir / unquote(url.split("/")[-1])
                if path.exists():
                    continue
                r = requests.get(url, headers=HEADERS, timeout=60)
                r.raise_for_status()
                path.write_bytes(r.content)  # keep the original bytes; encodings differ per city
                print(f"{city}: {path.name} ({len(r.content) // 1024} KB)")
                time.sleep(0.5)


if __name__ == "__main__":
    main()
