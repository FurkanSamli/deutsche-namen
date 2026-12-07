"""Count examples per condition, to choose the bins (decade/era, state/region).

Run after build_datasets.py. One example = one Wikidata person or one baby in
the city statistics. Prints:
1. first-name examples per decade and gender (time coverage, gender skew)
2. Wikidata persons per gender x decade x state (city data shown separately:
   it only covers München, Köln and Bonn from 2010)
3. how full the gender x period x place cells are for different binnings
4. surnames and villages per state
"""
from pathlib import Path

import pandas as pd

PROCESSED = Path("data/processed")

ABBR = {
    "Baden-Württemberg": "BW", "Bayern": "BY", "Berlin": "BE", "Brandenburg": "BB",
    "Bremen": "HB", "Hamburg": "HH", "Hessen": "HE", "Mecklenburg-Vorpommern": "MV",
    "Niedersachsen": "NI", "Nordrhein-Westfalen": "NW", "Rheinland-Pfalz": "RP",
    "Saarland": "SL", "Sachsen": "SN", "Sachsen-Anhalt": "ST", "Schleswig-Holstein": "SH",
    "Thüringen": "TH",
}

# Fallback grouping if 16 states are too sparse.
REGION = {
    "Schleswig-Holstein": "Nord", "Hamburg": "Nord", "Bremen": "Nord",
    "Niedersachsen": "Nord", "Mecklenburg-Vorpommern": "Nord",
    "Berlin": "Ost", "Brandenburg": "Ost", "Sachsen": "Ost",
    "Sachsen-Anhalt": "Ost", "Thüringen": "Ost",
    "Nordrhein-Westfalen": "West", "Hessen": "West",
    "Rheinland-Pfalz": "Südwest", "Saarland": "Südwest", "Baden-Württemberg": "Südwest",
    "Bayern": "Bayern",
}

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)


def cell_summary(df, period_col, place_col):
    """Min / median / share of small cells over all gender x period x place combinations."""
    counts = df.groupby(["gender", period_col, place_col])["count"].sum()
    # reindex so that empty cells show up as 0 instead of being missing
    full = pd.MultiIndex.from_product([df["gender"].unique(), df[period_col].unique(), df[place_col].unique()])
    counts = counts.reindex(full, fill_value=0)
    return (f"{len(counts):4d} cells | empty {(counts == 0).sum():3d} | min {counts.min():6d} | "
            f"median {int(counts.median()):6d} | < 50: {(counts < 50).mean():5.1%} | < 10: {(counts < 10).mean():5.1%}")


def main():
    first = pd.read_csv(PROCESSED / "first_names.csv")
    first["decade"] = first["year"] // 10 * 10
    first["era"] = first["year"] // 20 * 20
    first["region"] = first["state"].map(REGION)
    first["is_city"] = first["source"] != "wikidata"
    wd = first[~first["is_city"]]

    print("=" * 100)
    print("1. FIRST-NAME EXAMPLES PER DECADE (from 1800)")
    per_decade = first[first["decade"] >= 1800].pivot_table(
        index="decade", columns=["is_city", "gender"], values="count", aggfunc="sum", fill_value=0)
    per_decade.columns = [f"{'city' if c else 'wikidata'}_{g}" for c, g in per_decade.columns]
    per_decade["wikidata_share_f"] = (per_decade["wikidata_f"] /
                                      (per_decade["wikidata_f"] + per_decade["wikidata_m"])).round(2)
    print(per_decade.to_string())
    print(f"Wikidata persons born before 1800: {wd.loc[wd['year'] < 1800, 'count'].sum()}")

    print("=" * 100)
    print("2. WIKIDATA PERSONS PER GENDER x DECADE x STATE (from 1850)")
    for gender in ("m", "f"):
        table = wd[(wd["gender"] == gender) & (wd["decade"] >= 1850)].pivot_table(
            index="decade", columns="state", values="count", aggfunc="sum", fill_value=0)
        table = table.rename(columns=ABBR)
        table["all"] = table.sum(axis=1)
        print(f"\ngender = {gender}")
        print(table.to_string())
    print("\nCity babies per decade x state x gender:")
    print(first[first["is_city"]].pivot_table(index=["decade", "state"], columns="gender",
                                              values="count", aggfunc="sum").to_string())

    print("=" * 100)
    print("3. CELL FILL (gender x period x place), examples = Wikidata persons + city babies")
    for start, end in ((1850, 2029), (1900, 2029), (1900, 1999)):
        sub = first[(first["year"] >= start) & (first["year"] <= end)]
        print(f"  years {start}-{end}:")
        print("    decade x 16 states :", cell_summary(sub, "decade", "state"))
        print("    era    x 16 states :", cell_summary(sub, "era", "state"))
        print("    decade x 5 regions :", cell_summary(sub, "decade", "region"))
        print("    era    x 5 regions :", cell_summary(sub, "era", "region"))

    print("  CHOSEN BINS, all years: gender x period ('vor 1900' + decades) x 16 states:")
    print("    ", cell_summary(first, "period", "state"))
    empty = first.groupby(["period", "state"])["count"].sum().unstack(fill_value=0)
    print("    examples per period x state in the last three periods:")
    print(empty.loc[["2000er", "2010er", "2020er"]].rename(columns=ABBR).to_string())

    print("=" * 100)
    print("4. SURNAMES AND VILLAGES PER STATE")
    surnames = pd.read_csv(PROCESSED / "surnames.csv")  # name, state, count
    villages = pd.read_csv(PROCESSED / "villages.csv")
    per_state = pd.DataFrame({
        "surname persons": surnames.groupby("state")["count"].sum(),
        "distinct surnames": surnames.groupby("state")["name"].nunique(),
        "villages (merged)": villages.groupby("state").size(),
    })
    print(per_state.fillna(0).astype(int).sort_values("surname persons").to_string())


if __name__ == "__main__":
    main()
