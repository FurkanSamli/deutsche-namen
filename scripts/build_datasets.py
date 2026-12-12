"""Merge the cleaned sources into training tables and apply a frequency threshold.

First names come from Wikidata (one row per person) and from the city
statistics (counts per name, year and gender). Each row gets a count: a
Wikidata person counts 1, a city row counts its number of babies.

Frequency threshold: a name is kept if its TOTAL count over all sources and
years is at least the threshold. This removes typos and one-off spellings. It
is the same rule for every name, independent of where a name comes from.
The thresholds below were chosen from the distribution this script prints:
- First names >= 3: München stores its censored counts ("4 oder weniger", 2025 "5 oder weniger") as 2,
  so with a threshold of 2 every München name would pass automatically and the
  threshold would not filter München at all. With 3, a name must be seen more
  than once: e.g. in two München years, or in München and in another source.
  Names seen only once are a mix of rare names and typos ("Celiè", patronymics
  like "Sergeyova").
- Surnames >= 1 (no threshold): every Wikidata person counts once, and single
  surnames look like real surnames ("Hedtmann", "Dovenmühle"), since every
  spelling is a shared name item; a threshold of 2 would drop half of all surnames.

Conditions (bins), chosen from the counts printed by stats.py:
- First names: gender x period x 16 states. Period = "vor 1900" (one bin, few
  persons per state and decade before 1900) or the decade from "1900er" to "2020er".
- Surnames: state only (surnames change little over time).
- Villages: 13 states (see clean_geonames.py), not handled here.

Training weight of first names: the city data is 83% of all Bayern examples,
so the shared Bayern embedding would mostly learn 2010-2025 München names,
and modern names could leak into e.g. "Bayern x 1950er". Therefore each city
period is scaled so that it weighs as much as an average Wikidata decade
(1900er-1990er). All rows of a period get the same factor, so the name
distribution within a period does not change. The real counts stay in "count".

Train/val/test split by name (hash of the lowercased name, see name_rules.py):
a name is in exactly one split, so test names are never seen in training.

Outputs:
  data/processed/first_names.csv  name, gender, period, state, year, source, count, weight, split
  data/processed/surnames.csv     name, state, count, split
"""
from pathlib import Path

import pandas as pd

from name_rules import split_of

PROCESSED = Path("data/processed")

MIN_FIRST_NAME_COUNT = 3
MIN_SURNAME_COUNT = 1


def period_of(year):
    """Birth year -> period bin: 1957 -> "1950er", 1873 -> "vor 1900".

    The German "1950er" (= 1950s) keeps every label a string; with plain "1950"
    pandas would read some labels back as numbers and others as text.
    """
    return "vor 1900" if year < 1900 else f"{year // 10 * 10}er"


def add_weights(first):
    """weight = count for Wikidata; for city rows count x (mean Wikidata decade / city total of the period)."""
    wikidata = first["source"] == "wikidata"
    decades = first["period"].str.fullmatch(r"19\d0er")  # 1900er ... 1990er
    target = first[wikidata & decades].groupby("period")["count"].sum().mean()
    factor = target / first[~wikidata].groupby("period")["count"].sum()
    print(f"city weight factors per period: {factor.round(3).to_dict()} (target {target:.0f} per period)")
    first["weight"] = first["count"].astype(float)
    first.loc[~wikidata, "weight"] = first.loc[~wikidata, "count"] * first.loc[~wikidata, "period"].map(factor)
    return first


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
    """Keep rows whose name's total count across all bins is >= min_count, and print what is dropped."""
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

    first["period"] = first["year"].map(period_of)
    first = first[["name", "gender", "period", "state", "year", "source", "count"]]

    # Surnames are conditioned on the state only: count persons per (surname, state).
    surnames = wd.rename(columns={"surname": "name"}).groupby(["name", "state"]).size().reset_index(name="count")

    first_totals = show_distribution(first, "FIRST NAMES (Wikidata + cities)")
    surname_totals = show_distribution(surnames, "SURNAMES (Wikidata)")
    print()
    first = apply_threshold(first, first_totals, MIN_FIRST_NAME_COUNT, "first names")
    surnames = apply_threshold(surnames, surname_totals, MIN_SURNAME_COUNT, "surnames")

    first = add_weights(first)
    by = first[first["state"] == "Bayern"]
    city_share = by.loc[by["source"] != "wikidata", "weight"].sum() / by["weight"].sum()
    print(f"Bayern: city share of the training weight {city_share:.1%} (of the real counts: "
          f"{by.loc[by['source'] != 'wikidata', 'count'].sum() / by['count'].sum():.1%})")

    for df, label in ((first, "first names"), (surnames, "surnames")):
        df["split"] = df["name"].map(split_of)
        assert (df.groupby(df["name"].str.lower())["split"].nunique() == 1).all()
        shares = df.groupby("split")["name"].nunique() / df["name"].nunique()
        print(f"{label}: distinct names per split {shares.round(3).to_dict()}")

    first.to_csv(PROCESSED / "first_names.csv", index=False)
    surnames.to_csv(PROCESSED / "surnames.csv", index=False)


if __name__ == "__main__":
    main()
