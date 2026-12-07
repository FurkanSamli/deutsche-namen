"""Turn the raw Wikidata download into one clean row per person.

The raw files have one row per combination of a person's statements (two given
names x two birth dates = four rows), with names as QIDs. A person is kept only
if the data is unambiguous:

- gender is male or female, and the birth year is valid and not in the future,
- the person appears in exactly one state file,
- the first given name is clear: the one with series ordinal 1, or the only one.

Nobility particles are stripped from family names ("von Weizsäcker" -> "Weizsäcker"),
and broken names are dropped with the shared rule in name_rules.py. There is no
filtering by origin. Pseudonyms are excluded by construction: Wikidata stores
them in P742, which we never query; P735/P734 are meant for the legal name.

Output: data/processed/wikidata_persons.csv
        columns first_name, surname, gender, birth_year, state
"""
import datetime
from pathlib import Path

import pandas as pd

from name_rules import is_valid_name, normalize

RAW_DIR = Path("data/raw/wikidata")
OUT_PATH = Path("data/processed/wikidata_persons.csv")

GENDER = {"Q6581097": "m", "Q6581072": "f"}  # male, female

# Nobility particles ("von Goethe", "zu Guttenberg", "von der Leyen", "van Beethoven", "de Maizière").
# Words like "ter" (ter Horst) or "Di" (Di Stefano) are part of the surname itself and stay.
PARTICLES = {"von", "vom", "zu", "zum", "zur", "van", "de", "der", "den", "dem"}


def strip_particles(name):
    """Remove leading nobility particles: 'von der Leyen' -> 'Leyen'."""
    words = name.split()
    while len(words) > 1 and words[0].lower() in PARTICLES:
        words = words[1:]
    return " ".join(words)


def drop(persons, mask, reason):
    """Remove the persons where mask is True and print how many."""
    print(f"dropped {mask.sum():6d} persons: {reason}")
    return persons[~mask]


def main():
    raw = pd.concat(pd.read_csv(path, dtype=str).assign(state=path.stem.removeprefix("persons_"))
                    for path in sorted(RAW_DIR.glob("persons_*.csv")))
    raw["gender"] = raw["gender"].map(GENDER)  # anything else becomes NaN
    raw["birth_year"] = pd.to_numeric(raw["birth"].str.extract(r"^(\d{4})-")[0], errors="coerce")
    print(f"raw: {len(raw)} rows, {raw['person'].nunique()} persons")

    # One row per person. nunique() counts distinct values and ignores NaN.
    by_person = raw.groupby("person")
    persons = pd.DataFrame({
        "n_genders": by_person["gender"].nunique(),
        "gender": by_person["gender"].first(),
        "birth_year": by_person["birth_year"].min(),  # several birth dates: take the earliest
        "n_states": by_person["state"].nunique(),
        "state": by_person["state"].first(),
        "n_given": by_person["given"].nunique(),
        "any_given": by_person["given"].first(),
        "ordinal_1_given": raw[raw["ord"] == "1"].groupby("person")["given"].first(),
        # Several family names are usually birth name + married name. We keep the
        # smallest QID: arbitrary but deterministic, and every person counts once.
        "family_qid": by_person["family"].min(),
    })

    persons = drop(persons, persons["n_genders"] != 1, "gender not male/female, or conflicting")
    this_year = datetime.date.today().year
    persons = drop(persons, persons["birth_year"].isna() | (persons["birth_year"] > this_year),
                   "no valid birth year, or born in the future")
    persons = drop(persons, persons["n_states"] > 1, "found in several states")
    persons = drop(persons, persons["ordinal_1_given"].isna() & (persons["n_given"] > 1),
                   "several given names in unknown order")
    # Now every person has either an ordinal-1 given name or exactly one given name.
    persons["given_qid"] = persons["ordinal_1_given"].fillna(persons["any_given"])

    labels = pd.read_csv(RAW_DIR / "name_labels.csv", dtype=str).set_index("item")["label"]
    persons["first_name"] = persons["given_qid"].map(labels).map(normalize, na_action="ignore")
    persons["surname"] = (persons["family_qid"].map(labels)
                          .map(normalize, na_action="ignore")
                          .map(strip_particles, na_action="ignore"))
    persons = drop(persons, persons["first_name"].isna() | persons["surname"].isna(),
                   "name without label (e.g. 'unknown value')")

    broken = ~(persons["first_name"].map(is_valid_name) & persons["surname"].map(is_valid_name))
    examples = (persons.loc[broken, "first_name"] + " " + persons.loc[broken, "surname"]).head(6).to_list()
    persons = drop(persons, broken, f"broken name, e.g. {examples}")

    out = persons[["first_name", "surname", "gender", "birth_year", "state"]].astype({"birth_year": int})
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(f"{len(out)} persons saved")


if __name__ == "__main__":
    main()
