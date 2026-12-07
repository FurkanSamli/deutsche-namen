"""Download people born in Germany from Wikidata (CC0).

For every person we get: given name(s), family name, birth date, gender and the
Bundesland of the birthplace. We send one query per Bundesland to keep each
query small. The queries only return Wikidata IDs (QIDs) for names; the actual
spellings (labels) are fetched afterwards in batches, which keeps the big
queries light.

Endpoint: QLever (University of Freiburg), a fast SPARQL engine over the
Wikidata data. The official endpoint (query.wikidata.org) gives the same result
but allows only ~60 s of query time per minute, so one state can take minutes
there instead of seconds. The queries declare their prefixes, so they run on
both endpoints: just change ENDPOINT.

Outputs (raw, cleaned later by scripts/clean_wikidata.py):
  data/raw/wikidata/persons_<state>.csv  one row per (person, birthplace, given name, family name, ...) combination
  data/raw/wikidata/name_labels.csv      QID -> spelling of every given/family name
"""
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ENDPOINT = "https://qlever.dev/api/wikidata"  # alternative: "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "deutsche-namen-data-fetch/0.1 (student ML project)", "Accept": "text/csv"}
OUT_DIR = Path("data/raw/wikidata")
ENTITY_PREFIX = "http://www.wikidata.org/entity/"

# QIDs of the 16 Bundesländer (looked up with: ?state wdt:P31 wd:Q1221156)
STATES = {
    "Baden-Württemberg": "Q985",
    "Bayern": "Q980",
    "Berlin": "Q64",
    "Brandenburg": "Q1208",
    "Bremen": "Q1209",
    "Hamburg": "Q1055",
    "Hessen": "Q1199",
    "Mecklenburg-Vorpommern": "Q1196",
    "Niedersachsen": "Q1197",
    "Nordrhein-Westfalen": "Q1198",
    "Rheinland-Pfalz": "Q1200",
    "Saarland": "Q1201",
    "Sachsen": "Q1202",
    "Sachsen-Anhalt": "Q1206",
    "Schleswig-Holstein": "Q1194",
    "Thüringen": "Q1205",
}

PREFIXES = """
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX ps: <http://www.wikidata.org/prop/statement/>
PREFIX pq: <http://www.wikidata.org/prop/qualifier/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

# {state} and {year_filter} are filled in with str.format, so literal braces are doubled.
PERSON_QUERY = PREFIXES + """
SELECT ?person ?place ?birth ?gender ?given ?ord ?family WHERE {{
  ?place wdt:P131* wd:{state} .      # birthplace lies (transitively) inside the state
  ?person wdt:P19 ?place ;           # place of birth
          wdt:P31 wd:Q5 ;            # instance of: human
          wdt:P569 ?birth ;          # date of birth
          wdt:P21 ?gender ;          # sex or gender
          wdt:P734 ?family ;         # family name
          p:P735 ?gs .               # given name *statement*, so we can read its qualifier
  ?gs ps:P735 ?given .
  OPTIONAL {{ ?gs pq:P1545 ?ord }}   # series ordinal: "1" marks the first given name
  {year_filter}
}}
"""

# Used only if the query for a whole state times out.
YEAR_SPLITS = [
    "FILTER(YEAR(?birth) < 1900)",
    "FILTER(YEAR(?birth) >= 1900 && YEAR(?birth) < 1950)",
    "FILTER(YEAR(?birth) >= 1950)",
]

# {items} is a list like "wd:Q1 wd:Q2 ...".
LABEL_QUERY = PREFIXES + """
SELECT ?item ?lang ?label WHERE {{
  VALUES ?item {{ {items} }}
  ?item rdfs:label ?label .
  BIND(LANG(?label) AS ?lang)
  FILTER(?lang IN ("mul", "de", "en"))
}}
"""


def run_query(query, retries=3):
    """Send a SPARQL query and return the result as a DataFrame of strings."""
    attempt = 0
    while attempt < retries:
        try:
            # POST instead of GET: the label queries are too long for a URL.
            r = requests.post(ENDPOINT, data={"query": query}, headers=HEADERS, timeout=150)
        except requests.RequestException as e:
            attempt += 1
            print(f"    attempt {attempt}: {type(e).__name__}")
            time.sleep(15 * attempt)
            continue

        if r.status_code == 429:
            # Rate limit, not a failure: each client gets ~60 s of query time per
            # minute. Wait as long as the server asks and send the same query again.
            wait = int(r.headers.get("Retry-After", 60))
            print(f"    rate limited, waiting {wait} s")
            time.sleep(wait)
            continue

        # SPARQL CSV results are always UTF-8, but the server sends no charset,
        # and then requests would guess ISO-8859-1 ("Rösch" -> "RÃ¶sch"). Decode explicitly.
        text = r.content.decode("utf-8")
        # On a timeout the server may stream a Java stack trace into the CSV,
        # so a 200 status alone does not guarantee a complete result.
        if r.status_code == 200 and "java." not in text[-3000:]:
            df = pd.read_csv(StringIO(text), dtype=str)
            # Turn "http://www.wikidata.org/entity/Q123" into "Q123".
            return df.apply(lambda col: col.str.replace(ENTITY_PREFIX, "", regex=False))

        attempt += 1
        print(f"    attempt {attempt}: HTTP {r.status_code}")
        time.sleep(15 * attempt)
    raise RuntimeError("query failed after retries")


def fetch_state(qid):
    """All persons born in one state; falls back to three birth-year slices on timeout."""
    try:
        return run_query(PERSON_QUERY.format(state=qid, year_filter=""), retries=2)
    except RuntimeError:
        print("    whole state failed, splitting by birth year")
        parts = [run_query(PERSON_QUERY.format(state=qid, year_filter=f)) for f in YEAR_SPLITS]
        return pd.concat(parts, ignore_index=True)


def fetch_labels(qids, batch_size=2000):
    """Spellings of name items, preferring the language-neutral 'mul' label, then German, then English."""
    # "Unknown value" statements come back as blank nodes instead of QIDs; skip them.
    qids = sorted(q for q in qids if q.startswith("Q"))
    rows = []
    for i in range(0, len(qids), batch_size):
        items = " ".join("wd:" + q for q in qids[i : i + batch_size])
        rows.append(run_query(LABEL_QUERY.format(items=items)))
        print(f"  labels {min(i + batch_size, len(qids))}/{len(qids)}")
        time.sleep(1)
    labels = pd.concat(rows, ignore_index=True)
    # Sort by language preference and keep the best label per item.
    labels["rank"] = labels["lang"].map({"mul": 0, "de": 1, "en": 2})
    labels = labels.sort_values(["item", "rank"]).drop_duplicates("item")
    return labels[["item", "label", "lang"]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, qid in STATES.items():
        path = OUT_DIR / f"persons_{name}.csv"
        if path.exists():  # makes the script resumable
            print(f"{name}: already downloaded")
            continue
        start = time.time()
        df = fetch_state(qid)
        df.to_csv(path, index=False)
        print(f"{name}: {len(df)} rows, {df['person'].nunique()} persons ({time.time() - start:.0f} s)")
        time.sleep(2)  # be polite to the public endpoint

    # "mul" is the language-neutral label that Wikidata uses for names since 2024.
    label_path = OUT_DIR / "name_labels.csv"
    if not label_path.exists():
        persons = pd.concat(pd.read_csv(p, dtype=str) for p in OUT_DIR.glob("persons_*.csv"))
        qids = set(persons["given"]) | set(persons["family"])
        print(f"fetching labels for {len(qids)} name items")
        fetch_labels(qids).to_csv(label_path, index=False)


if __name__ == "__main__":
    main()
