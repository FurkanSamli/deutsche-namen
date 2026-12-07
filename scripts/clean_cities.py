"""Combine the city first-name files into one table.

Every city publishes a slightly different format (separator, column order,
year in a column or only in the file name, gender as m/w or Junge/Mädchen).
This script maps all of them to:

  name, gender (m/f), year, state, city, count

Köln (2019+) and Bonn also have a "position" column (1 = first given name,
2 = second given name, ...). We model the first given name, so only position 1
is kept there. Köln 2010-2018 and München do not say which position a name had.

Output: data/processed/city_first_names.csv
"""
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/cities")
OUT_PATH = Path("data/processed/city_first_names.csv")

STATE_OF_CITY = {
    "muenchen": "Bayern",
    "koeln": "Nordrhein-Westfalen",
    "bonn": "Nordrhein-Westfalen",
    "muenster": "Nordrhein-Westfalen",
}
GENDER = {"m": "m", "w": "f", "junge": "m", "mädchen": "f"}

# Latin letters only, optionally joined by hyphens ("Anna-Lena"). The ranges cover
# Latin-1 (äöüß, é, ç, ...) and Latin Extended-A (ğ, ş, ł, č, ...), so Turkish or
# Polish names stay in. Drops placeholders like "+", broken encodings like "Yi?it",
# names with apostrophes/spaces, and non-Latin scripts.
LETTER = "A-Za-zÀ-ÖØ-öø-ÿĀ-ž"
VALID_NAME = rf"[{LETTER}]+(?:-[{LETTER}]+)*"


def read_city_file(path):
    # sep=None lets pandas detect "," vs ";"; utf-8-sig removes the byte-order mark some files start with.
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]  # e.g. "Jahr " -> "jahr"
    df = df.rename(columns={"name": "vorname"})            # Münster calls the column "Name"

    if "jahr" not in df.columns:
        # The year is only in the file name, e.g. "vornamen_muenchen2024.csv".
        df["jahr"] = re.search(r"20\d\d", path.name).group()
    if "position" in df.columns:
        df = df[df["position"] == "1"]

    return pd.DataFrame({
        "name": df["vorname"].str.strip(),
        "gender": df["geschlecht"].str.strip().str.lower().map(GENDER),
        "year": pd.to_numeric(df["jahr"], errors="coerce"),
        "count": pd.to_numeric(df["anzahl"], errors="coerce"),
    })


def main():
    parts = []
    for city, state in STATE_OF_CITY.items():
        for path in sorted((RAW_DIR / city).glob("*.csv")):
            if "Anzahl" in path.name:  # Münster: counts of children per number of names, not names
                continue
            df = read_city_file(path)
            df["city"] = city
            df["state"] = state
            parts.append(df)

    names = pd.concat(parts, ignore_index=True).dropna()
    valid = names["name"].str.fullmatch(VALID_NAME)
    print(f"dropping {(~valid).sum()} rows with invalid names, e.g. {names.loc[~valid, 'name'].unique()[:8]}")
    names = names[valid]
    names["year"] = names["year"].astype(int)
    names["count"] = names["count"].astype(int)

    # Some files list the same name twice (e.g. different spellings mapped together); sum them.
    names = names.groupby(["name", "gender", "year", "state", "city"], as_index=False)["count"].sum()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    names.to_csv(OUT_PATH, index=False)

    print(f"{len(names)} rows, {names['count'].sum()} babies, {names['name'].nunique()} distinct names")
    print(names.groupby("city")["year"].agg(["min", "max"]))


if __name__ == "__main__":
    main()
