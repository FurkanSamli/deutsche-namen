"""Load a task and encode names as characters, as in makemore.

Names are lowercased. Index 0 is the special token "." that marks both the
start and the end of a name, so a model can learn which characters names
start and end with.
"""
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"

# Condition columns and the column used as training weight, per task
# (see scripts/build_datasets.py and scripts/clean_geonames.py).
TASKS = {
    "first_names": {"conditions": ["gender", "period", "state"], "weight": "weight"},
    "surnames": {"conditions": ["state"], "weight": "count"},
    "villages": {"conditions": ["state"], "weight": None},  # every (name, state) counts once
}


def to_lower(name):
    """Lowercase; Turkish 'İ' becomes 'i' (plain .lower() would give 'i' + a combining dot)."""
    return name.replace("İ", "i").lower()


def load_task(task):
    """Load one task and turn conditions into integer indices.

    Returns
      data        DataFrame with columns name, <condition columns as integers>, weight, split
      stoi, itos  character vocabulary, built from the names of all splits
                  (only the set of characters is shared, not the names)
      cond_vocab  {condition column: {value: index}}, e.g. {"gender": {"f": 0, "m": 1}}
    """
    spec = TASKS[task]
    conds = spec["conditions"]
    # keep_default_na=False: otherwise pandas would read a name like "None" as a missing value.
    df = pd.read_csv(PROCESSED / f"{task}.csv", dtype=str, keep_default_na=False)
    df["name"] = df["name"].map(to_lower)
    df["weight"] = df[spec["weight"]].astype(float) if spec["weight"] else 1.0

    # Merge rows with the same (name, conditions); first names have one row per year and source.
    data = df.groupby(["name", *conds, "split"], as_index=False)["weight"].sum()
    if spec["weight"] is None:
        # Villages: each (name, state) counts once, also when "Sinning" and "sinning" were merged.
        data["weight"] = 1.0
    # The split is a hash of the lowercased name, so a name can never be in two splits.
    assert (data.groupby("name")["split"].nunique() == 1).all()

    cond_vocab = {c: {value: i for i, value in enumerate(sorted(data[c].unique()))} for c in conds}
    for c in conds:
        data[c] = data[c].map(cond_vocab[c])

    stoi, itos = build_vocab(data["name"].unique())
    return data, stoi, itos, cond_vocab


def build_vocab(names):
    """Map every character that occurs in names to an integer; 0 is reserved for '.'."""
    chars = sorted(set("".join(names)))
    assert "." not in chars, "'.' is the start/end token and must not occur in names"
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # characters get 1, 2, 3, ...
    stoi["."] = 0
    itos = {i: ch for ch, i in stoi.items()}           # the reverse mapping
    return stoi, itos


def encode(name, stoi):
    """'anna' -> list of integers, one per character."""
    return [stoi[ch] for ch in name]


def decode(ids, itos):
    """List of integers -> string."""
    return "".join(itos[i] for i in ids)
