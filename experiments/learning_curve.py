"""Learning curve: would more training data help?

For each task, the chosen model (settings from checkpoints/<task>.pt) is trained again on 25%, 50% and 75% of
the training names, with the same training procedure and the same validation set. The names are subsampled,
not the rows, because the split is by name; the subsets are nested (the 25% names are part of the 50% names).
The 100% point is the model of train_mlp.py itself (results/mlp.csv). If the validation NLL still falls
clearly from 75% to 100%, more data of the same kind would probably help.

Writes results/learning_curve.csv. Run from the project root after train_mlp: python -m experiments.learning_curve
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset import TASKS, load_task
from src.mlp import build_dataset, evaluate
from experiments.train_mlp import train, train_args

SEED = 42
FRACTIONS = [0.25, 0.5, 0.75]
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def subsample(data, fraction):
    """Keep a random fraction of the training names (all their rows); val and test stay complete."""
    train_names = np.sort(data.loc[data["split"] == "train", "name"].unique())
    order = np.random.default_rng(SEED).permutation(train_names)  # the same order for every fraction
    keep = set(order[:round(fraction * len(order))])
    return data[(data["split"] != "train") | data["name"].isin(keep)]


def main():
    mlp = pd.read_csv(RESULTS / "mlp.csv").set_index(["task", "model"])
    rows = []
    for task in TASKS:
        data, stoi, itos, cond_vocab = load_task(task)
        conds = list(cond_vocab)
        cond_sizes = [len(cond_vocab[c]) for c in conds]
        ckpt = torch.load(CHECKPOINTS / f"{task}.pt")
        settings = {k: ckpt[k] for k in ("block_size", "n_hidden", "weight_decay", "n_cond_embd", "balance_states")}
        print(f"=== {task} {settings}")
        for fraction in FRACTIONS:
            part = subsample(data, fraction)
            datasets = {split: build_dataset(part, stoi, cond_vocab, split, settings["block_size"])
                        for split in ("train", "val")}
            model, _, steps = train(datasets, len(stoi), cond_sizes, settings["block_size"],
                                    **train_args(settings, datasets, conds))
            rows.append({"task": task, "fraction": fraction,
                         "train_names": part.loc[part["split"] == "train", "name"].nunique(),
                         "best_step": steps["best_step"],
                         "train_unw": evaluate(model, *datasets["train"], weighted=False),
                         "val_unw": evaluate(model, *datasets["val"], weighted=False),
                         "val_w": evaluate(model, *datasets["val"])})
        full = mlp.loc[(task, "MLP conditional")]  # the 100% point: the model of train_mlp.py
        rows.append({"task": task, "fraction": 1.0,
                     "train_names": data.loc[data["split"] == "train", "name"].nunique(),
                     "best_step": full["best_step"], "train_unw": full["train_unw"],
                     "val_unw": full["val_unw"], "val_w": full["val_w"]})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "learning_curve.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
