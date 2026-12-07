"""Merge the cleaned sources into training tables and apply a frequency threshold.

First names come from Wikidata (one row per person) and from the city
statistics (counts per name, year and gender). Each row gets a count: a
Wikidata person counts 1, a city row counts its number of babies.

Frequency threshold: a name is kept if its TOTAL count over all sources and
years is at least the threshold. This removes typos and one-off spellings. It
is the same rule for every name, independent of where a name comes from.
The thresholds below were chosen from the distribution this script prints:
- First names >= 3: München stores its censored counts ("4 oder weniger") as 2,
  so with a threshold of 2 every München name would pass automatically and the
  threshold would not filter München at all. With 3, a name must be seen more
  than once: e.g. in two München years, or in München and in another source.
  Names seen only once are a mix of rare names and typos ("Celiè", patronymics
  like "Sergeyova").
- Surnames >= 1 (no threshold): single surnames on Wikidata look like real
  surnames ("Hedtmann", "Dovenmühle"), since every spelling is a shared name
  item; a threshold of 2 would drop half of all surnames.

Outputs:
  data/processed/first_names.csv  name, gender, year, state, source, count
  data/processed/surnames.csv     name, gender, year, state, count
"""
from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed")

MIN_FIRST_NAME_COUNT = 3
MIN_SURNAME_COUNT = 1


def show_distribution(df, label):
    """How many distinct names have a total count of 1, 2, 3, ..., with random examples."""
    totals = df.groupby("name")["count"].sum()
    print(f"\n{label}: {len(totals)} distinct names, {totals.sum()} occurrences")
    for k in range(1, 6):
        names = totals[totals == k]
        sample = names.sample(min(12, len(names)), random_state=0).index.tolist()
        print(f"  total = {k}: {len(names):6d} names ({len(names) / len(totals):5.1%})  e.g. {sample}")
    print(f"  total > 5: {(totals > 5).sum():6d} names")
    return totals


def apply_threshold(df, totals, min_count, label):
    keep = df["name"].map(totals) >= min_count
    dropped = totals[totals < min_count]
    print(f"{label}: threshold {min_count} drops {len(dropped)} of {len(totals)} distinct names "
          f"({len(dropped) / len(totals):.1%}) = {df.loc[~keep, 'count'].sum()} of {df['count'].sum()} "
          f"occurrences ({df.loc[~keep, 'count'].sum() / df['count'].sum():.2%})")
    return df[keep]


def main():
    wd = pd.read_csv(PROCESSED / "wikidata_persons.csv")
    city = pd.read_csv(PROCESSED / "city_first_names.csv")

    # Wikidata: count persons per (name, gender, year, state) so both sources have the same shape.
    wd_first = (wd.rename(columns={"first_name": "name", "birth_year": "year"})
                  .groupby(["name", "gender", "year", "state"]).size().reset_index(name="count"))
    wd_first["source"] = "wikidata"
    city_first = city.rename(columns={"city": "source"})[["name", "gender", "year", "state", "source", "count"]]
    first = pd.concat([wd_first, city_first], ignore_index=True)

    surnames = (wd.rename(columns={"surname": "name", "birth_year": "year"})
                  .groupby(["name", "gender", "year", "state"]).size().reset_index(name="count"))

    first_totals = show_distribution(first, "FIRST NAMES (Wikidata + cities)")
    surname_totals = show_distribution(surnames, "SURNAMES (Wikidata)")
    print()
    first = apply_threshold(first, first_totals, MIN_FIRST_NAME_COUNT, "first names")
    surnames = apply_threshold(surnames, surname_totals, MIN_SURNAME_COUNT, "surnames")

    first.to_csv(PROCESSED / "first_names.csv", index=False)
    surnames.to_csv(PROCESSED / "surnames.csv", index=False)


if __name__ == "__main__":
    main()
