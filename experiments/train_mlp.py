"""Train the conditional MLP for the three tasks.

For each task: train with every block_size in BLOCK_SIZES and keep the one with the best weighted
val NLL; then try the task's settings in GRIDS at that block_size (first names: regularization,
chosen on the unweighted val NLL; villages: state-balanced batches and a larger condition embedding,
chosen on the val NLL averaged over states); then train the same model without condition embeddings
(ablation), to separate the effect of the longer context from that of the conditions.
Writes
  results/mlp.csv                 final models with train/val/test NLL (same columns as bigram.csv)
  results/mlp_curves.csv          train and val NLL every EVAL_EVERY steps, for the notebook
  results/mlp_tuning.csv          train and val NLL of every GRIDS setting (no test)
  results/mlp_tuning_states.csv   the same per state (unweighted)
  checkpoints/<task>.pt           the chosen conditional model (checkpoints/ is not committed)
  checkpoints/<task>_unconditional.pt  the ablation model without conditions
  checkpoints/tuning/<task>_<run>.pt   the model of every GRIDS setting, for eval_detail.py
The website model is trained later on all splits with the chosen settings (see the export step).

Run from the project root: python -m experiments.train_mlp
"""
import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from src.dataset import TASKS, load_task
from src.mlp import ConditionalMLP, build_dataset, char_nll, evaluate

# Reproducible training: PyTorch raises an error instead of silently using an operation whose result
# can change between runs (matters on GPUs; on the CPU the ops used here are deterministic anyway).
torch.use_deterministic_algorithms(True)

SEED = 42
BLOCK_SIZES = [3, 5, 8]
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_STEPS = 100_000
EVAL_EVERY = 1_000
PATIENCE = 5             # evaluations without a better val NLL before the lr is lowered
CHUNK_STEPS = 1_000      # batch indices are sampled for this many steps at once
TRAIN_EVAL_SIZE = 60_000 # fixed train subset (about the size of val) for the train curve
DEFAULTS = {"n_hidden": 256, "weight_decay": 0.01, "n_cond_embd": 8, "balance_states": False}
# Extra settings per task, tried at the chosen block_size: (selection metric, changes to DEFAULTS).
# The empty change {} is the default model of the block_size search.
GRIDS = {
    # First names overfit (unweighted NLL train 1.66 vs val 2.29; the other tasks have a gap of ~0.08):
    # stronger weight decay or a smaller hidden layer, chosen on the unweighted val NLL.
    "first_names": ("val_unw", [{}, {"weight_decay": 0.1}, {"weight_decay": 0.3},
                                {"n_hidden": 128}, {"n_hidden": 128, "weight_decay": 0.1}]),
    # The village model reproduces regional suffixes only partly, least in small states (-weiler:
    # 14.2% of the Saarland names, 2.0% of the samples): batches with every state equally often
    # and/or a larger state embedding. Chosen on the val NLL averaged over states (each state counts
    # once), because the val NLL over all rows is dominated by the large states.
    "villages": ("val_state_mean", [{}, {"balance_states": True}, {"n_cond_embd": 32},
                                    {"balance_states": True, "n_cond_embd": 32}]),
}
SPLITS = ("train", "val", "test")
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def train(datasets, vocab_size, cond_sizes, block_size, n_hidden=256, weight_decay=0.01, n_cond_embd=8,
          sample_weights=None):
    """Train one model with weighted batch sampling; lr x0.1 at a val plateau, stop at the second.

    datasets: {split: (X, C, Y, W)} built with this block_size.
    sample_weights: weights for drawing the batches; default: the row weights W of the train split.
    Returns the model with the weights of its best val NLL, the loss curve, and the steps
    of the lr drop and of the best val NLL (needed to retrain on all splits later).
    """
    torch.manual_seed(SEED)
    model = ConditionalMLP(vocab_size, cond_sizes, block_size, n_cond_embd=n_cond_embd, n_hidden=n_hidden)
    # AdamW weight decay shrinks every weight by lr * weight_decay per step (decoupled from Adam).
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    # With a constant lr the val NLL jumped by +-0.04 between evaluations (measured);
    # lowering it at a plateau makes the weights settle. patience=4: lower on the 5th bad evaluation.
    # threshold=1e-4 (the default, written out): the scheduler counts only improvements of more
    # than 0.01% as better, while best_val below takes any improvement. So the best weights can
    # come from the very step where training stops (villages, block 3: 1.7383 vs 1.7384).
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=PATIENCE - 1,
                                                           threshold=1e-4)
    X, C, Y, W = datasets["train"]
    draw_weights = W if sample_weights is None else sample_weights
    sub = torch.randperm(len(Y))[:TRAIN_EVAL_SIZE]
    train_sub = (X[sub], C[sub], Y[sub], W[sub])

    best_val, best_step, best_state, drop_step, curve = float("inf"), 0, None, None, []
    for step in range(MAX_STEPS):
        if step % CHUNK_STEPS == 0:
            # Batches are drawn with probability proportional to the weights, so the loss below
            # needs no weights (same expected gradient as a weighted loss, much lower variance).
            # One multinomial call per 1000 steps: a call per step would cost 0.55 ms each.
            batches = torch.multinomial(draw_weights, CHUNK_STEPS * BATCH_SIZE, replacement=True).view(CHUNK_STEPS, BATCH_SIZE)
        ix = batches[step % CHUNK_STEPS]
        loss = F.cross_entropy(model(X[ix], C[ix]), Y[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (step + 1) % EVAL_EVERY == 0:
            val_nll = evaluate(model, *datasets["val"])
            lr = optimizer.param_groups[0]["lr"]
            curve.append({"step": step + 1, "lr": lr, "train": evaluate(model, *train_sub), "val": val_nll})
            if val_nll < best_val:
                best_val, best_step, best_state = val_nll, step + 1, copy.deepcopy(model.state_dict())
            scheduler.step(val_nll)
            if optimizer.param_groups[0]["lr"] < lr:  # plateau: the scheduler lowered the lr
                if drop_step is not None:
                    break  # second plateau: early stopping
                drop_step = step + 1
    model.load_state_dict(best_state)  # back to the best val weights
    batches_note = ", custom batch weights" if sample_weights is not None else ""
    print(f"  block {block_size}, {len(cond_sizes)} conditions, hidden {n_hidden}, wd {weight_decay}, "
          f"cond emb {n_cond_embd}{batches_note}: best val {best_val:.4f} "
          f"(unweighted {evaluate(model, *datasets['val'], weighted=False):.4f}) at step {best_step}, "
          f"lr drop at {drop_step}, stopped at {curve[-1]['step']}")
    return model, curve, {"best_step": best_step, "drop_step": drop_step}


def state_balanced(C, W, col):
    """Batch weights that give every state the same total weight; within a state the rows keep their
    ratios. col: the column of the state in C. For a conditional model this does not change the target
    P(name | state), only how many updates each state gets."""
    state = C[:, col]
    total = torch.zeros(int(state.max()) + 1, dtype=W.dtype).index_add_(0, state, W)
    return W / total[state]


def train_args(settings, datasets, conds):
    """Keyword arguments of train() for a settings dict."""
    _, C, _, W = datasets["train"]
    weights = state_balanced(C, W, conds.index("state")) if settings["balance_states"] else None
    return {"n_hidden": settings["n_hidden"], "weight_decay": settings["weight_decay"],
            "n_cond_embd": settings["n_cond_embd"], "sample_weights": weights}


def state_nll(model, dataset, col):
    """Unweighted NLL per character for each state: {state index: NLL}."""
    X, C, Y, _ = dataset
    nll = char_nll(model, X, C, Y)
    state = C[:, col]
    return {i: nll[state == i].mean().item() for i in state.unique().tolist()}


def tuning_scores(model, datasets, col):
    """Train and val NLL of one setting, overall and per state (no test)."""
    train_states, val_states = state_nll(model, datasets["train"], col), state_nll(model, datasets["val"], col)
    scores = {"train_unw": evaluate(model, *datasets["train"], weighted=False),
              "val_unw": evaluate(model, *datasets["val"], weighted=False),
              "val_w": evaluate(model, *datasets["val"]),
              "val_state_mean": sum(val_states.values()) / len(val_states)}  # each state counts once
    return scores, train_states, val_states


def save(path, model, settings, cond_sizes, stoi, cond_vocab, steps):
    torch.save({"state_dict": model.state_dict(), **settings, "cond_sizes": cond_sizes,
                "stoi": stoi, "cond_vocab": cond_vocab, **steps}, path)


def results_row(task, name, settings, steps, model, datasets):
    row = {"task": task, "model": name, **settings, **steps}
    for split in SPLITS:
        row[f"{split}_w"] = evaluate(model, *datasets[split])
    for split in SPLITS:
        row[f"{split}_unw"] = evaluate(model, *datasets[split], weighted=False)
    return row


def main():
    RESULTS.mkdir(exist_ok=True)
    (CHECKPOINTS / "tuning").mkdir(parents=True, exist_ok=True)
    rows, curves, tuning, tuning_states = [], [], [], []
    for task in TASKS:
        t0 = time.time()
        data, stoi, itos, cond_vocab = load_task(task)
        conds = list(cond_vocab)
        cond_sizes = [len(cond_vocab[c]) for c in conds]
        print(f"=== {task}")

        # 1. choose block_size with the default settings on the weighted val NLL (test is not looked at)
        best = None
        for block_size in BLOCK_SIZES:
            datasets = {split: build_dataset(data, stoi, cond_vocab, split, block_size) for split in SPLITS}
            model, curve, steps = train(datasets, len(stoi), cond_sizes, block_size)
            curves += [{"task": task, "model": "conditional", "block_size": block_size, **DEFAULTS, **c}
                       for c in curve]
            val_nll = evaluate(model, *datasets["val"])
            if best is None or val_nll < best[0]:
                best = (val_nll, block_size, model, steps, datasets)
        _, block_size, model, steps, datasets = best
        settings = {"block_size": block_size, **DEFAULTS}

        # 2. the task's extra settings at this block_size, chosen on the task's metric (no test)
        if task in GRIDS:
            metric, grid = GRIDS[task]
            col = conds.index("state")
            state_name = {i: state for state, i in cond_vocab["state"].items()}
            candidates = []
            for run, change in enumerate(grid):
                s = {"block_size": block_size, **DEFAULTS, **change}
                if change:
                    m, curve, st = train(datasets, len(stoi), cond_sizes, block_size, **train_args(s, datasets, conds))
                    curves += [{"task": task, "model": "conditional", **s, **c} for c in curve]
                else:
                    m, st = model, steps  # the default model of step 1
                scores, train_states, val_states = tuning_scores(m, datasets, col)
                tuning.append({"task": task, "run": run, **s, **st, **scores})
                tuning_states += [{"task": task, "run": run, "state": state_name[i],
                                   "train_unw": train_states[i], "val_unw": val} for i, val in val_states.items()]
                save(CHECKPOINTS / "tuning" / f"{task}_{run}.pt", m, s, cond_sizes, stoi, cond_vocab, st)
                candidates.append((scores[metric], run, s, m, st))
            _, chosen_run, settings, model, steps = min(candidates, key=lambda c: c[0])
            for row in tuning:
                if row["task"] == task:
                    row["chosen"] = row["run"] == chosen_run
            print(f"  chosen run {chosen_run} on {metric}: {settings}")

        # 3. ablation: the same settings without condition embeddings, batches by the row weights
        # (without conditions, balancing the states would change the distribution the model learns)
        plain_settings = {**settings, "balance_states": False}
        plain, curve, plain_steps = train(datasets, len(stoi), [], block_size,
                                          **train_args(plain_settings, datasets, conds))
        curves += [{"task": task, "model": "unconditional", **plain_settings, **c} for c in curve]

        rows.append(results_row(task, "MLP unconditional", plain_settings, plain_steps, plain, datasets))
        rows.append(results_row(task, "MLP conditional", settings, steps, model, datasets))
        save(CHECKPOINTS / f"{task}.pt", model, settings, cond_sizes, stoi, cond_vocab, steps)
        # the ablation model too, for the NLL breakdown per condition in eval_detail.py
        save(CHECKPOINTS / f"{task}_unconditional.pt", plain, plain_settings, [], stoi, cond_vocab, plain_steps)
        print(f"  chosen block_size {block_size} ({time.time() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "mlp.csv", index=False, float_format="%.4f")
    pd.DataFrame(curves).to_csv(RESULTS / "mlp_curves.csv", index=False, float_format="%.4f")
    pd.DataFrame(tuning).to_csv(RESULTS / "mlp_tuning.csv", index=False, float_format="%.4f")
    pd.DataFrame(tuning_states).to_csv(RESULTS / "mlp_tuning_states.csv", index=False, float_format="%.4f")

    # comparison with the bigram baselines (test NLL is only reported, never used for choices)
    bigram = pd.read_csv(RESULTS / "bigram.csv")
    bigram["model"] = "bigram " + bigram["model"]
    # Main metric: unweighted (every name-condition row once). The weighted val/test NLL depends
    # on a few frequent names (first-name val: werner, fritz, christoph, alfred = 33% of the weight).
    cols = ["task", "model", "test_unw", "val_unw", "test_w", "val_w"]
    print("\nNLL per character (nats). Main metric: _unw = every (name, conditions) row once; "
          "_w = weighted (training objective)")
    print(pd.concat([bigram[cols], table[cols]]).sort_values("task", kind="stable")
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
