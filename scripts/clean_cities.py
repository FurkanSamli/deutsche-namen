"""Combine the city first-name files into one table.

Every city publishes a slightly different format (separator, column order,
year in a column or only in the file name). This script maps all of them to:

  name, gender (m/f), year, state, city, count

Which name positions are counted differs per source (important for the README):
- Köln 2019+ and Bonn have a "position" column (1 = first given name, 2 = second, ...).
  Only position 1 is kept, so these files count first given names only.
- Köln 2010-2018 and München have no position column: they count all given
  names of a child, including second and third names.

Output: data/processed/city_first_names.csv
"""
import re
from pathlib import Path

import pandas as pd

from name_rules import is_valid_name, normalize

RAW_DIR = Path("data/raw/cities")
OUT_PATH = Path("data/processed/city_first_names.csv")

STATE_OF_CITY = {
    "muenchen": "Bayern",
    "koeln": "Nordrhein-Westfalen",
    "bonn": "Nordrhein-Westfalen",
}
GENDER = {"m": "m", "w": "f"}

# For privacy, München does not publish small counts: rare names have
# "4 oder weniger" (2016-2019 misspelled "4 oder wenniger", 2025 "5 oder weniger")
# instead of a number. These are ~87% of all München rows, so dropping them would
# remove almost every rare name. We keep them with count 2, roughly the middle of
# the range 1-4 (also for 2025, where the range is 1-5).
CENSORED_COUNT = 2

# Placeholders written in the name column for a child without a (known) first name: Köln and München
# use "ohne" (10 rows), Köln once "Baby". They pass is_valid_name, so they are removed by this list
# (compared in lowercase). "unbekannt" does not occur yet but is the obvious next one.
PLACEHOLDERS = {"ohne", "baby", "unbekannt"}


def parse_count(value):
    """A count cell as a number; censored "N oder weniger" counts become CENSORED_COUNT, other text NaN."""
    if isinstance(value, str) and "oder we" in value:  # "4 oder weniger" / "4 oder wenniger" / "5 oder weniger"
        return CENSORED_COUNT
    return pd.to_numeric(value, errors="coerce")


def is_placeholder(names):
    """True for names like "ohne" or "Baby" that stand for a missing first name."""
    return names.str.lower().isin(PLACEHOLDERS)


def read_city_file(path):
    """One city CSV as (name, gender, year, count); if it lists given-name positions, only the first is kept."""
    # sep=None lets pandas detect "," vs ";"; utf-8-sig removes the byte-order mark some files start with.
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]  # e.g. "Jahr " -> "jahr"

    if "jahr" not in df.columns:
        # The year is only in the file name, e.g. "vornamen_muenchen2024.csv".
        df["jahr"] = re.search(r"20\d\d", path.name).group()
    if "position" in df.columns:
        df = df[df["position"] == "1"]

    return pd.DataFrame({
        "name": df["vorname"].map(normalize, na_action="ignore"),
        "gender": df["geschlecht"].str.strip().str.lower().map(GENDER),
        "year": pd.to_numeric(df["jahr"], errors="coerce"),
        "count": df["anzahl"].map(parse_count),
    })


def main():
    parts = []
    for city, state in STATE_OF_CITY.items():
        for path in sorted((RAW_DIR / city).glob("*.csv")):
            df = read_city_file(path)
            df["city"] = city
            df["state"] = state
            parts.append(df)
    names = pd.concat(parts, ignore_index=True)

    # Rows without gender/year/count are broken (e.g. a trailing "\x1a" end-of-file line).
    complete = names[["name", "gender", "year", "count"]].notna().all(axis=1)
    valid = complete & names["name"].map(is_valid_name)
    print(f"dropping {(~valid).sum()} broken rows, e.g. {names.loc[~valid, 'name'].unique()[:8].tolist()}")
    names = names[valid].astype({"year": int, "count": int})

    placeholder = is_placeholder(names["name"])
    print(f"dropping {placeholder.sum()} placeholder rows ({names.loc[placeholder, 'count'].sum()} babies): "
          f"{sorted(names.loc[placeholder, 'name'].unique())}")
    names = names[~placeholder]

    # A name can appear twice in one file (e.g. same name listed for two positions); sum them.
    names = names.groupby(["name", "gender", "year", "state", "city"], as_index=False)["count"].sum()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    names.to_csv(OUT_PATH, index=False)

    print(f"{len(names)} rows, {names['count'].sum()} babies, {names['name'].nunique()} distinct names")
    print(names.groupby("city").agg(first_year=("year", "min"), last_year=("year", "max"),
                                    distinct_names=("name", "nunique"), babies=("count", "sum")))


if __name__ == "__main__":
    main()
