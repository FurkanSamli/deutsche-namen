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
- Drop the places in the city states Berlin, Hamburg and Bremen: they are city
  districts (e.g. "Siemensstadt"), not villages. Earlier they were merged into the
  surrounding state, which taught the model Berlin district names as Brandenburg
  villages. Sections of other cities (feature code PPLX) are kept for now; filtering
  them is future work (see README). (Person names keep the city states.)
- Deduplicate (name, state): many states have several places called "Neudorf".
- Split train/val/test by *name*, not by row: a name that occurs in several
  states always lands in the same split, so no test name is seen in training.

Output: data/processed/villages.csv with columns name, state, split
"""
from pathlib import Path

import pandas as pd

from name_rules import is_valid_name, normalize, split_of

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

CITY_STATES = {"Berlin", "Hamburg", "Bremen"}

DROP_CODES = {"PPLH", "PPLQ", "PPLW", "PPLCH"}
DROP_FIRST_WORDS = {"Am", "An", "Auf", "Im", "In", "Siedlung", "Kolonie", "Bahnhof", "Ausbau", "Hof"}



def main():
    # quoting=3 (QUOTE_NONE): the file is tab-separated and quotes are part of some names.
    df = pd.read_csv(IN_PATH, sep="\t", names=COLUMNS, dtype=str, keep_default_na=False, quoting=3)
    df = df[(df["feature_class"] == "P") & ~df["feature_code"].isin(DROP_CODES)]
    df = df[df["admin1"].isin(STATES)]  # one row has no admin1 code
    print(f"populated places: {len(df)}")

    names = df["name"].map(normalize)
    valid = names.map(is_valid_name) & (names.str.count(" ") <= 1)
    descriptive = names.str.split().str[0].isin(DROP_FIRST_WORDS) & names.str.contains(" ")
    keep = valid & ~descriptive
    print(f"dropped {(~valid).sum()} invalid (3+ words, digits, brackets, ...), "
          f"{(valid & descriptive).sum()} descriptive two-word names")

    villages = pd.DataFrame({"name": names[keep], "state": df.loc[keep, "admin1"].map(STATES)})
    city = villages["state"].isin(CITY_STATES)
    print(f"dropped {city.sum()} places in the city states {sorted(CITY_STATES)} "
          f"({villages.loc[city, 'name'].nunique()} distinct names), e.g. "
          f"{villages.loc[city, 'name'].sample(5, random_state=0).tolist()}")
    villages = villages[~city]
    n_places = len(villages)
    # Each (name, state) counts once: the model learns naming patterns, not how often
    # a hamlet name like "Ried" repeats (see README).
    villages = villages.drop_duplicates().sort_values(["state", "name"])
    print(f"dropped {n_places - len(villages)} repeated (name, state) pairs of {n_places} places")
    villages["split"] = villages["name"].map(split_of)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    villages.to_csv(OUT_PATH, index=False)
    print(f"{len(villages)} unique (name, state) pairs, {villages['name'].nunique()} distinct names")
    print(villages["split"].value_counts(normalize=True).round(3).to_dict())
    # Sanity check: no name (ignoring case) may appear in more than one split.
    assert (villages.groupby(villages["name"].str.lower())["split"].nunique() == 1).all()


if __name__ == "__main__":
    main()
