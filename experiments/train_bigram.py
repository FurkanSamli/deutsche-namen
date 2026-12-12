"""Bigram baselines for the three tasks: unconditional, per cell, and interpolated.

k (add-k smoothing) and lambda (interpolation weight) are chosen on the unweighted
validation NLL (every (name, conditions) row once), the main metric, as for the MLP.
Prints a results table per task and writes
  results/bigram.csv       final models with train/val NLL (+ test NLL with --test)
  results/bigram_grid.csv  val NLL of every (k, lambda) of the interpolation, for the notebook

Run from the project root: python -m experiments.train_bigram
The test split is used only with --test, once at the very end; nothing is chosen with it.
"""
import math
import sys
from pathlib import Path

import pandas as pd

from src.bigram import bigram_probs, count_bigrams, interpolate, nll, pairs_of
from src.dataset import TASKS, load_task

K_GRID = [0.001, 0.01, 0.1, 0.5, 1, 2]
LAMBDA_GRID = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1]
RESULTS = Path("results")


def show_heaviest_test_names(data, n=10):
    """The test names with the largest total weight: they dominate the weighted test NLL."""
    per_name = data[data["split"] == "test"].groupby("name")["weight"].sum()
    share = per_name.nlargest(n) / per_name.sum()
    print(f"{n} heaviest test names ({share.sum():.1%} of the test weight): "
          + ", ".join(f"{name} {s:.1%}" for name, s in share.items()))


def run(task, splits):
    """Fit the three bigram baselines for one task, choosing k and lambda on the unweighted val NLL; return the NLL tables."""
    data, stoi, itos, cond_vocab = load_task(task)
    N = count_bigrams(data, stoi, cond_vocab)     # one count table per cell
    U = N.sum(dim=tuple(range(len(cond_vocab))))  # unconditional counts: summed over all cells
    pairs = {split: pairs_of(data, stoi, cond_vocab, split) for split in splits}

    # 1. Unconditional: the same (V, V) table for every cell (expand is a view, no copy).
    def P_unconditional(k):
        return bigram_probs(U, k).expand_as(N)

    # 2. Per cell: a separate table for every combination of conditions.
    def P_cell(k):
        return bigram_probs(N, k)

    val_u = {k: nll(P_unconditional(k), pairs["val"], weighted=False) for k in K_GRID}
    val_c = {k: nll(P_cell(k), pairs["val"], weighted=False) for k in K_GRID}
    k_u = min(val_u, key=val_u.get)
    k_c = min(val_c, key=val_c.get)

    # 3. Interpolation of the two; the unconditional part keeps its best k.
    def P_mix(k, lam):
        return interpolate(N, U, k, k_u, lam)

    settings = [(k, lam) for k in K_GRID for lam in LAMBDA_GRID]
    val_mix = {s: nll(P_mix(*s), pairs["val"], weighted=False) for s in settings}
    val_mix_w = {s: nll(P_mix(*s), pairs["val"]) for s in settings}
    k_i, lam = min(val_mix, key=val_mix.get)

    # The interpolation must contain both models as its end points.
    assert all(math.isclose(val_mix[(k, 0)], val_u[k_u], rel_tol=1e-12) for k in K_GRID), "lambda=0 != unconditional"
    assert math.isclose(val_mix[(k_c, 1)], val_c[k_c], rel_tol=1e-12), "lambda=1 != per cell"

    models = {
        "unconditional": (k_u, None, P_unconditional(k_u)),
        "per cell": (k_c, None, P_cell(k_c)),
        "interpolated": (k_i, lam, P_mix(k_i, lam)),
    }
    rows = []
    for model, (k, lam_, P) in models.items():
        row = {"task": task, "model": model, "k": k, "lambda": lam_}
        for split in splits:
            row[f"{split}_w"] = nll(P, pairs[split])
        for split in splits:
            row[f"{split}_unw"] = nll(P, pairs[split], weighted=False)
        rows.append(row)
    table = pd.DataFrame(rows)

    print(f"\n=== {task}: {len(stoi)} characters | reference: uniform NLL = ln {len(stoi)} = {math.log(len(stoi)):.4f}")
    print("NLL per character in nats; _w = weighted (training objective), _unw = every (name, conditions) row once")
    print(table.drop(columns="task").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    k_w, lam_w = min(val_mix_w, key=val_mix_w.get)
    print(f"(choosing on the weighted val NLL would give k={k_w}, lambda={lam_w})")
    if "test" in splits and TASKS[task]["weight"]:  # villages: every row has weight 1
        show_heaviest_test_names(data)

    grid = pd.DataFrame([{"task": task, "k": k, "lambda": l, "val_w": val_mix_w[(k, l)], "val_unw": val_mix[(k, l)]}
                         for k, l in settings])
    return table, grid


def main():
    RESULTS.mkdir(exist_ok=True)
    splits = ("train", "val", "test") if "--test" in sys.argv else ("train", "val")
    tables, grids = zip(*(run(task, splits) for task in TASKS))
    pd.concat(tables).to_csv(RESULTS / "bigram.csv", index=False, float_format="%.4f")
    pd.concat(grids).to_csv(RESULTS / "bigram_grid.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
