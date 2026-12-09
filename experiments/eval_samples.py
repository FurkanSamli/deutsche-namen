"""Evaluate generated names: novelty, gender consistency and leakage of modern names.

The samples come from the conditional MLPs in checkpoints/ (run train_mlp.py first).
Every allowed condition cell gets the same number of samples (about 7,000 per task and temperature):
  first names  (gender, period, state) cells with >= 50 real examples, the support mask of the
               profile generator (353 of 448 cells), 20 samples each
  surnames     16 states x 440
  villages     13 states x 540
Writes
  results/novelty.csv             share of samples in train / only in val or test / nowhere
  results/gender_consistency.csv  first names: share of known samples that the data has only
                                  for the other gender
  results/leakage.csv             first names in Bayern x 1950er vs Hessen x 1950er (and Bayern x 2020er):
                                  share of samples that occur only in the city data (2010-2025)
  results/novel_examples.csv      40 samples per task that occur nowhere in the data (T = 1)
  results/village_examples.csv    5 such village names per state (T = 1), for the notebook
  results/human_eval.csv          50 other such samples per task with an empty "plausible" column,
                                  rated by hand (1 = plausible name, 0 = not); never overwritten.
                                  Only the villages were rated (the other rows were removed); the 5 real
                                  names mixed in as controls are in results/human_eval_controls.csv

Run from the project root: python -m experiments.eval_samples
"""
from pathlib import Path

import pandas as pd
import torch

from src.dataset import PROCESSED, TASKS, load_task, to_lower
from src.mlp import load_checkpoint, sample

TEMPERATURES = [0.5, 1.0, 1.2]
SAMPLES_PER_CELL = {"first_names": 20, "surnames": 440, "villages": 540}
MIN_CELL_COUNT = 50   # the same support mask as the profile generator
FOCUS_PERIODS = [f"{decade}er" for decade in range(1900, 2000, 10)]  # 1900er ... 1990er
LEAKAGE_CELLS = [("1950er", "Bayern"), ("1950er", "Hessen"), ("2020er", "Bayern")]
# per gender and cell. With 500 the standard error of a ~2% share was ~0.6 points, as large as
# the Bayern-Hessen difference; 2,500 brings it to ~0.25 points.
LEAKAGE_SAMPLES = 2_500
N_EXAMPLES = 40
N_PER_STATE = 5
N_HUMAN = 50
HUMAN_EVAL = Path("results/human_eval.csv")
SEED = 0
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")
GROUPS = ["in train", "only in val/test", "nowhere"]


def load_model(task):
    """The conditional MLP saved by train_mlp.py, with its character and condition vocabularies."""
    model, itos, ckpt = load_checkpoint(CHECKPOINTS / f"{task}.pt")
    return model, itos, ckpt["cond_vocab"]


def allowed_cells(task, cond_vocab):
    """The condition cells to sample from, as dicts of labels, e.g. {"gender": "f", "period": "1950er", "state": "Bayern"}."""
    if task != "first_names":
        return [{"state": state} for state in cond_vocab["state"]]
    raw = pd.read_csv(PROCESSED / "first_names.csv", keep_default_na=False)
    counts = raw.groupby(["gender", "period", "state"])["count"].sum()  # real counts, not weights
    return [{"gender": g, "period": p, "state": s} for (g, p, s), n in counts.items() if n >= MIN_CELL_COUNT]


def generate(model, itos, cond_vocab, cells, n, temperature):
    """n names for every cell -> DataFrame with the condition labels and the name."""
    generator = torch.Generator().manual_seed(SEED)
    rows = []
    for cell in cells:
        cond = [cond_vocab[c][value] for c, value in cell.items()]
        for name in sample(model, itos, cond, n, temperature=temperature, generator=generator):
            rows.append({**cell, "name": name})
    return pd.DataFrame(rows)


def novelty_group(names, data):
    """For each name: "in train", "only in val/test" (real but never seen in training) or "nowhere".

    The split is a hash of the name, so a name is in exactly one split and the groups do not overlap.
    """
    split = data.drop_duplicates("name").set_index("name")["split"]
    group = names.map(split).map({"train": "in train", "val": "only in val/test", "test": "only in val/test"})
    return group.fillna("nowhere")


def shares(groups, labels):
    """Share of each label, in a fixed order (0 for labels that do not occur)."""
    return groups.value_counts(normalize=True).reindex(labels, fill_value=0.0).to_dict()


def gender_consistency(samples, data, cond_vocab):
    """Per sampled gender: of the samples that occur in the data, the share whose name the data
    has only for the other gender (e.g. "josef" sampled as f), with the most frequent such names."""
    label = {i: g for g, i in cond_vocab["gender"].items()}
    genders = data.groupby("name")["gender"].agg(lambda s: "".join(sorted({label[i] for i in s})))  # "f", "m" or "fm"
    rows = []
    for gender, other in (("f", "m"), ("m", "f")):
        known = samples[(samples["gender"] == gender) & samples["name"].isin(genders.index)]
        wrong = known[known["name"].map(genders) == other]
        top = wrong["name"].value_counts().head(5)
        rows.append({"gender": gender, "known_samples": len(known), "only_other_gender": len(wrong) / len(known),
                     "most_frequent": ", ".join(f"{name} ({k})" for name, k in top.items())})
    return rows


def source_group(names, raw):
    """For each name: "in Wikidata", "only city data" (München, Köln, Bonn 2010-2025) or "nowhere"."""
    raw_names = raw["name"].map(to_lower)
    wikidata = set(raw_names[raw["source"] == "wikidata"])
    city = set(raw_names[raw["source"] != "wikidata"])
    return names.map(lambda n: "in Wikidata" if n in wikidata else "only city data" if n in city else "nowhere")


def main():
    novelty, gender_rows, leakage, examples, human, per_state = [], [], [], [], [], []
    for task in TASKS:
        data, _, _, _ = load_task(task)
        model, itos, cond_vocab = load_model(task)
        cells = allowed_cells(task, cond_vocab)
        print(f"=== {task}: {len(cells)} cells x {SAMPLES_PER_CELL[task]} samples")
        for T in TEMPERATURES:
            samples = generate(model, itos, cond_vocab, cells, SAMPLES_PER_CELL[task], T)
            samples["group"] = novelty_group(samples["name"], data)
            novelty.append({"task": task, "subset": "all cells", "T": T, "samples": len(samples),
                            **shares(samples["group"], GROUPS)})
            if task == "first_names":
                focus = samples[samples["period"].isin(FOCUS_PERIODS)]
                novelty.append({"task": task, "subset": "1900er-1990er", "T": T, "samples": len(focus),
                                **shares(focus["group"], GROUPS)})
                gender_rows += [{"T": T, **row} for row in gender_consistency(samples, data, cond_vocab)]
            if T == 1.0:
                nowhere = samples[samples["group"] == "nowhere"]
                shown = nowhere.sample(N_EXAMPLES, random_state=SEED)
                examples.append(shown.assign(task=task))
                if task == "villages":  # the first new names of every state (samples are in random order)
                    per_state.append(nowhere.drop_duplicates("name").groupby("state").head(N_PER_STATE))
                # For the human rating: other names than the 40 shown in the notebook, each name once.
                rest = nowhere[~nowhere["name"].isin(shown["name"])].drop_duplicates("name")
                human.append(rest.sample(N_HUMAN, random_state=SEED).assign(task=task))

    # Leakage: do modern names from the city data (only Bayern and NRW, 2010-2025) leak into old periods
    # through the shared Bayern state embedding? Hessen has no city data and serves as the baseline.
    raw = pd.read_csv(PROCESSED / "first_names.csv", keep_default_na=False)
    model, itos, cond_vocab = load_model("first_names")
    cells = [{"gender": g, "period": p, "state": s} for p, s in LEAKAGE_CELLS for g in ("f", "m")]
    for T in TEMPERATURES:
        samples = generate(model, itos, cond_vocab, cells, LEAKAGE_SAMPLES, T)
        samples["source"] = source_group(samples["name"], raw)
        for (period, state), part in samples.groupby(["period", "state"], sort=False):
            row = shares(part["source"], ["in Wikidata", "only city data", "nowhere"])
            p = row["only city data"]
            city_names = part.loc[part["source"] == "only city data", "name"].value_counts().head(8)
            leakage.append({"period": period, "state": state, "T": T, "samples": len(part), **row,
                            "only_city_se": (p * (1 - p) / len(part)) ** 0.5,  # standard error of the share
                            "most_frequent_city": ", ".join(f"{name} ({k})" for name, k in city_names.items())})

    RESULTS.mkdir(exist_ok=True)
    tables = {"novelty": pd.DataFrame(novelty), "gender_consistency": pd.DataFrame(gender_rows),
              "leakage": pd.DataFrame(leakage)}
    for name, table in tables.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n{name}\n" + table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    cols = ["task", "name", "gender", "period", "state"]
    pd.concat(examples)[cols].to_csv(RESULTS / "novel_examples.csv", index=False)
    pd.concat(per_state)[["state", "name"]].to_csv(RESULTS / "village_examples.csv", index=False)
    # The human evaluation file is filled in by hand, so a rerun must never overwrite it.
    if HUMAN_EVAL.exists():
        print(f"\n{HUMAN_EVAL} exists (it may already be rated): not overwritten")
    else:
        pd.concat(human)[cols].assign(plausible="").to_csv(HUMAN_EVAL, index=False)
        print(f"\nwrote {HUMAN_EVAL}: fill in the plausible column with 1 or 0")


if __name__ == "__main__":
    main()
