"""List every number in the README, docs/DETAILS.md and the website texts, and find where it comes from.

A number in a text is matched if a source value rounds to it with the same number of decimals; a share
between 0 and 1 may also appear as a percentage (x 100). Sources:
  - every numeric cell of results/*.csv,
  - counts from the data snapshot (rows, distinct names, people per source, ...),
  - DERIVED: values computed from those (differences, ratios), each with a name that says how.
Numbers that cannot be checked this way are listed as unmatched: years and decades, settings written in
the text (512 units, 5 characters), link targets. Small integers (<= 20) usually match something by chance,
so they are reported as "small" and not counted as checked. A number with more than 3 candidate sources is
reported as "ambiguous": the match may be chance, so it needs a look at the context.

Usage (from the model repo root): python tools/check_numbers.py [path of the site repo]
Writes logs/numbers.md.
"""
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SITE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "deutsche-namen-site"
OUT = ROOT / "logs" / "numbers.md"
MAX_DECIMALS = 4

# English: "303,222" and "2.157"; German: "303.222" and "2,157". A number may start with a minus sign.
NUMBER = {"en": re.compile(r"(?<![\w.,])-?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?![\w])"),
          "de": re.compile(r"(?<![\w.,])-?(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(?![\w])")}


# ---------- sources ----------

def results_values():
    """(value, "file:column") for every numeric cell of results/*.csv."""
    out = []
    for path in sorted((ROOT / "results").glob("*.csv")):
        df = pd.read_csv(path)
        for col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").dropna().unique()
            out += [(float(v), f"{path.stem}:{col}") for v in values]
    return out


def data_values():
    """Counts from the data snapshot, as quoted in the README (same definitions as notebooks/01_data)."""
    d = ROOT / "data" / "processed"
    first = pd.read_csv(d / "first_names.csv", keep_default_na=False)
    surnames = pd.read_csv(d / "surnames.csv", keep_default_na=False)
    villages = pd.read_csv(d / "villages.csv", keep_default_na=False)
    population = pd.read_csv(ROOT / "data" / "population.csv")
    persons = pd.read_csv(d / "wikidata_persons.csv")
    wikidata = first["source"] == "wikidata"
    out = [
        (len(first), "data: first-name rows"), (first["name"].str.lower().nunique(), "data: distinct first names"),
        (first.loc[wikidata, "count"].sum(), "data: Wikidata people (first names)"),
        (first.loc[~wikidata, "count"].sum(), "data: city newborns"),
        (len(surnames), "data: surname rows"), (surnames["name"].str.lower().nunique(), "data: distinct surnames"),
        (surnames["count"].sum(), "data: surname people"),
        (len(villages), "data: (place, state) pairs"), (villages["name"].str.lower().nunique(), "data: distinct places"),
    ]
    year = persons["birth_year"]
    out += [(year.between(1900, 1989).mean(), "data: Wikidata people born 1900-1989"),
            ((year < 1900).mean(), "data: Wikidata people born before 1900"),
            ((persons["gender"] == "m").mean(), "data: Wikidata people male")]
    out += [(v, "data: Wikidata people share per state") for v in persons["state"].value_counts(normalize=True)]
    # share of each state among the place names and among the surname people; population shares
    out += [(v, "data: place share per state") for v in villages["state"].value_counts(normalize=True)]
    out += [(v, "data: surname people share per state")
            for v in surnames.groupby("state")["count"].sum() / surnames["count"].sum()]
    out += [(float(v), f"data: population.csv {c}") for c in population.columns
            for v in pd.to_numeric(population[c], errors="coerce").dropna()]
    # city weighting factors (scripts/build_datasets.py): weight / count of the city rows per period
    city = first[~wikidata]
    out += [(v, "data: city weight factor per period")
            for v in (city.groupby("period")["weight"].sum() / city.groupby("period")["count"].sum())]
    return [(float(v), label) for v, label in out]


def derived_values():
    """Values that the texts compute from the results, each with how it is computed."""
    out = []
    mlp = pd.read_csv(ROOT / "results" / "mlp.csv").set_index(["task", "model"])
    bigram = pd.read_csv(ROOT / "results" / "bigram.csv").set_index(["task", "model"])
    tasks = ["first_names", "surnames", "villages"]
    for task in tasks:
        cond, plain = mlp.loc[(task, "MLP conditional")], mlp.loc[(task, "MLP unconditional")]
        best_bigram = bigram.loc[task, "test_unw"].min()
        out.append((best_bigram - cond["test_unw"], f"derived: {task} best bigram - MLP (test)"))
        out.append((plain["val_unw_seed_mean"] - cond["val_unw_seed_mean"], f"derived: {task} condition gain (val, 3 seeds)"))
        out.append((cond["val_unw_seed_std"], f"derived: {task} seed std"))
        gain = plain["val_unw_seed_mean"] - cond["val_unw_seed_mean"]
        out.append((gain / cond["val_unw_seed_std"], f"derived: {task} condition gain / seed std"))
    novelty = pd.read_csv(ROOT / "results" / "novelty.csv")
    for _, row in novelty.iterrows():
        known = row["in train"] + row["only in val/test"]
        out.append((known, f"derived: novelty {row['task']} T={row['T']} real (any split)"))
        if row["only in val/test"] > 0:
            # train : val+test, divided by the 4:1 ratio of names in the splits
            out.append((row["in train"] / row["only in val/test"] / 4, f"derived: novelty {row['task']} T={row['T']} train:valtest / 4"))
    reverse = pd.read_csv(ROOT / "results" / "reverse.csv")
    for _, row in reverse.iterrows():
        out.append((row["model"] - row["baseline"], f"derived: reverse {row['task']} {row['metric']} model - baseline"))
        if row["oracle"] != row["baseline"]:
            out.append(((row["model"] - row["baseline"]) / (row["oracle"] - row["baseline"]),
                        f"derived: reverse {row['task']} {row['metric']} share of the gap to the oracle closed"))
    return [(float(v), label) for v, label in out if pd.notna(v)]


def build_index(sources):
    """{decimals: {rounded value: [source labels]}}, with shares also as percentages. The sources are added
    in the order data, derived, results, so the more specific ones are listed first."""
    index = {d: {} for d in range(MAX_DECIMALS + 1)}
    for value, label in sources:
        for scaled, suffix in ((value, ""), (value * 100, " (x100)")):
            if suffix and not 0 <= value <= 1:
                continue
            for d in index:
                labels = index[d].setdefault(round(scaled, d), [])
                if label + suffix not in labels:
                    labels.append(label + suffix)
    return index


# ---------- texts ----------

def strip_markup(text):
    """Remove link targets, image paths and HTML tags; keep link texts and readable attributes."""
    text = re.sub(r"\]\([^)]*\)", "]", text)                       # markdown link and image targets
    text = re.sub(r"<(script|link|style)[^>]*>(.*?</\1>)?", " ", text, flags=re.S)
    def tag(m):
        attrs = re.findall(r'(?:aria-label|placeholder|content)="([^"]*)"', m.group())
        return " " + " ".join(attrs) + " "
    return re.sub(r"<[^>]+>", tag, text)


def site_texts():
    """{name: (language, text)} of the website: index.html split by language, and the two i18n blocks."""
    html = (SITE / "index.html").read_text()
    en_blocks = re.findall(r'<(div|p)[^>]*data-only-lang="en"[^>]*>.*?</\1>', html, flags=re.S)
    en_html = "\n".join(m.group() for m in re.finditer(r'<(div|p)[^>]*data-only-lang="en"[^>]*>.*?</\1>', html, flags=re.S))
    de_html = re.sub(r'<(div|p)[^>]*data-only-lang="en"[^>]*>.*?</\1>', " ", html, flags=re.S)
    assert len(en_blocks) == html.count('data-only-lang="en"')
    i18n = (SITE / "js" / "i18n.js").read_text()
    de_js = i18n[i18n.index("  de: {"):i18n.index("  en: {")]
    en_js = i18n[i18n.index("  en: {"):i18n.index("\n};")]
    return {"site index.html (DE)": ("de", de_html), "site index.html (EN blocks)": ("en", en_html),
            "site i18n.js (DE)": ("de", de_js), "site i18n.js (EN)": ("en", en_js)}


def numbers_in(text, lang):
    """[(line number, value, decimals, context)] for every number of a text."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        clean = strip_markup(line)
        for m in NUMBER[lang].finditer(clean):
            whole, frac = m.group(1), m.group(2) or ""
            sep = "," if lang == "en" else "."
            value = float(whole.replace(sep, "") + ("." + frac if frac else ""))
            if m.group().startswith("-"):
                value = -value
            context = clean[max(0, m.start() - 45):m.end() + 25].replace("|", "/").strip()
            out.append((i, value, len(frac), context))
    return out


def classify(value, decimals, context, index):
    """Source label, or "year", "small" or "UNMATCHED"."""
    if decimals == 0 and 1800 <= value <= 2030:
        return "year"
    if decimals <= MAX_DECIMALS and round(value, decimals) in index[decimals]:
        labels = index[decimals][round(value, decimals)]
        # with many candidate sources a match can be chance; the reviewer checks these by context
        label = "; ".join(labels[:3]) + (f" (+{len(labels) - 3} more: ambiguous)" if len(labels) > 3 else "")
        return f"small ({label})" if decimals == 0 and abs(value) <= 20 else label
    if decimals == 0 and abs(value) <= 20:
        return "small"
    return "UNMATCHED"


def main():
    index = build_index(data_values() + derived_values() + results_values())
    docs = {"README.md": ("en", (ROOT / "README.md").read_text())}
    if (ROOT / "docs" / "DETAILS.md").exists():
        docs["docs/DETAILS.md"] = ("en", (ROOT / "docs" / "DETAILS.md").read_text())
    docs.update(site_texts())

    lines, summary = ["# Numbers in the texts and their sources", ""], []
    for name, (lang, text) in docs.items():
        rows = [(i, v, d, ctx, classify(v, d, ctx, index)) for i, v, d, ctx in numbers_in(text, lang)]
        unmatched = [r for r in rows if r[4] == "UNMATCHED"]
        checked = [r for r in rows if r[4] not in ("UNMATCHED", "year") and not r[4].startswith("small")]
        ambiguous = [r for r in checked if "ambiguous" in r[4]]
        summary.append(f"| {name} | {len(rows)} | {len(checked) - len(ambiguous)} | {len(ambiguous)} | {len(unmatched)} |")
        lines += [f"## {name}", "", "| line | number | context | source |", "|---|---|---|---|"]
        lines += [f"| {i} | {v:g} | {ctx} | {src} |" for i, v, d, ctx, src in rows]
        lines.append("")
    lines[2:2] = ["| document | numbers | matched (1-3 sources) | ambiguous (> 3 sources) | unmatched |",
                  "|---|---|---|---|---|", *summary, ""]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(summary))
    print(f"written: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
