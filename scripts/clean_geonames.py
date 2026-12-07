"""Extract village/town names per Bundesland from the GeoNames dump.

Decisions (based on the counts in data/raw/geonames/DE.txt):
- Keep feature class P (populated places), but drop historical, abandoned and
  destroyed places (PPLH, PPLQ, PPLW, PPLCH).
- Keep names with one or two words. Two-word names like "Groß Kreutz" or
  "Bad Tölz" are kept (the space becomes a character of the model), because
  such prefixes are typical for some regions. Names with 3+ words are mostly
  descriptive ("Bad Soden am Taunus", "Röthenbach bei Altdorf") and are dropped.
- Drop two-word names that describe a location rather than name a village
  ("Am Berg", "Siedlung Nord", "Bahnhof ...").
- Drop names with digits, brackets, dots, commas or slashes.
- Deduplicate (name, state): many states have several places called "Neudorf".
  Keeping duplicates would put the same name into train and test.

Output: data/processed/villages.csv with columns name, state
"""
from pathlib import Path

import pandas as pd

IN_PATH = Path("data/raw/geonames/DE.txt")
OUT_PATH = Path("data/processed/villages.csv")

# GeoNames admin1 code -> Bundesland (English names in admin1CodesASCII.txt)
STATES = {
    "01": "Baden-Württemberg",       # Baden-Wurttemberg
    "02": "Bayern",                  # Bavaria
    "03": "Bremen",                  # Bremen
    "04": "Hamburg",                 # Hamburg
    "05": "Hessen",                  # Hesse
    "06": "Niedersachsen",           # Lower Saxony
    "07": "Nordrhein-Westfalen",     # North Rhine-Westphalia
    "08": "Rheinland-Pfalz",         # Rheinland-Pfalz
    "09": "Saarland",                # Saarland
    "10": "Schleswig-Holstein",      # Schleswig-Holstein
    "11": "Brandenburg",             # Brandenburg
    "12": "Mecklenburg-Vorpommern",  # Mecklenburg-Vorpommern
    "13": "Sachsen",                 # Saxony
    "14": "Sachsen-Anhalt",          # Saxony-Anhalt
    "15": "Thüringen",               # Thuringia
    "16": "Berlin",                  # State of Berlin
}

# The dump has no header; these are the column names from the GeoNames readme.
COLUMNS = ["geonameid", "name", "asciiname", "alternatenames", "latitude", "longitude",
           "feature_class", "feature_code", "country_code", "cc2", "admin1", "admin2",
           "admin3", "admin4", "population", "elevation", "dem", "timezone", "modified"]

DROP_CODES = {"PPLH", "PPLQ", "PPLW", "PPLCH"}
DROP_FIRST_WORDS = {"Am", "An", "Auf", "Im", "In", "Siedlung", "Kolonie", "Bahnhof", "Ausbau", "Hof"}

# Same letters as for person names (see clean_cities.py), plus at most one space.
LETTER = "A-Za-zÀ-ÖØ-öø-ÿĀ-ž"
WORD = rf"[{LETTER}]+(?:-[{LETTER}]+)*"
VALID_VILLAGE = rf"{WORD}(?: {WORD})?"


def main():
    # quoting=3 (QUOTE_NONE): the file is tab-separated and quotes are part of some names.
    df = pd.read_csv(IN_PATH, sep="\t", names=COLUMNS, dtype=str, keep_default_na=False, quoting=3)
    df = df[(df["feature_class"] == "P") & ~df["feature_code"].isin(DROP_CODES)]
    df = df[df["admin1"].isin(STATES)]  # one row has no admin1 code
    print(f"populated places: {len(df)}")

    names = df["name"].str.strip()
    valid = names.str.fullmatch(VALID_VILLAGE)
    descriptive = names.str.split().str[0].isin(DROP_FIRST_WORDS) & names.str.contains(" ")
    keep = valid & ~descriptive
    print(f"dropped {(~valid).sum()} invalid (3+ words, digits, brackets, ...), "
          f"{(valid & descriptive).sum()} descriptive two-word names")

    villages = pd.DataFrame({"name": names[keep], "state": df.loc[keep, "admin1"].map(STATES)})
    villages = villages.drop_duplicates().sort_values(["state", "name"])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    villages.to_csv(OUT_PATH, index=False)
    print(f"{len(villages)} unique (name, state) pairs, {villages['name'].nunique()} distinct names")


if __name__ == "__main__":
    main()
