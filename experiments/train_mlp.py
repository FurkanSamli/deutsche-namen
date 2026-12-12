"""Train the conditional MLP for the three tasks.

Every choice uses the unweighted val NLL (every (name, conditions) row counts once), the main metric;
the test split is not used here. For each task:
1. block_size: train with every block_size in BLOCK_SIZES (default settings); keep the smallest one
   within MIN_GAIN of the best (a longer context must beat the seed noise);
2. the task's extra settings in GRIDS at that block_size (first names: weight decay; villages:
   state-balanced batches and a larger condition embedding, chosen on the val NLL averaged over states);
   the first setting of the list (the default comes first) within MIN_GAIN of the best;
3. model size: every n_hidden in SIZES, each trained with every seed in SEEDS; the smallest size whose
   mean val NLL is within one seed standard deviation of the best size (1-SE rule);
4. ablation: the chosen model without condition embeddings, also with every seed, to separate the effect
   of the longer context from that of the conditions and to compare the difference with the seed noise.
The reported model of each kind is the one trained with seed 42.
Since v1.2 the kept settings are frozen to the v1.1 choices (FROZEN); the rules above still run and print
their choice next to the kept one.
Writes
  results/mlp.csv                 the chosen models with train/val NLL and the mean/std over the seeds
  results/mlp_seeds.csv           train/val NLL of every size and seed, and of every ablation seed
  results/mlp_curves.csv          train and val NLL every EVAL_EVERY steps, for the notebook
  results/mlp_tuning.csv          train and val NLL of every GRIDS setting
  results/mlp_tuning_states.csv   the same per state (unweighted)
  checkpoints/<task>.pt           the chosen conditional model (checkpoints/ is not committed)
  checkpoints/<task>_unconditional.pt  the ablation model without conditions
  checkpoints/tuning/<task>_<run>.pt   the model of every GRIDS setting, for eval_detail.py
The website model is trained later on all splits with the chosen settings (see the export step).

Run from the project root: python -m experiments.train_mlp
At the very end, once: python -m experiments.train_mlp --test adds the test NLL of the saved models
to results/mlp.csv (run experiments.train_bigram --test first, for the comparison table).
"""
import copy
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from src.dataset import TASKS, load_task
from src.mlp import ConditionalMLP, build_dataset, char_nll, evaluate, load_checkpoint

# Reproducible training: PyTorch raises an error instead of silently using an operation whose result
# can change between runs (matters on GPUs; on the CPU the ops used here are deterministic anyway).
torch.use_deterministic_algorithms(True)

SEED = 42                  # the seed of every reported model
SEEDS = [42, 43, 44]       # the model size and the ablation are trained with each, to measure the seed noise
SIZES = [64, 128, 256, 512]  # n_hidden candidates of step 3
# Steps 1 and 2 train one seed per setting. Differences below the seed noise are not counted: about
# 0.005 nats, the median standard deviation over 3 seeds of the 15 v1.1 size and ablation groups
# (0.0045 with ddof=0; 0.0055 with ddof=1, the definition used in step 3). The first-name runs are
# noisier (std 0.008-0.017 over the sizes), so for first names a single-seed difference of up to ~0.015
# is still within the noise.
MIN_GAIN = 0.005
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
    # First names overfit (unweighted NLL train ~1.7 vs val ~2.3 with the defaults; the other tasks have a
    # gap of ~0.08):
    # stronger weight decay, chosen on the unweighted val NLL. (Smaller hidden layers are compared
    # for every task in step 3.)
    "first_names": ("val_unw", [{}, {"weight_decay": 0.1}, {"weight_decay": 0.3}]),
    # The village model reproduces regional suffixes only partly, least in small states (-weiler:
    # 14.2% of the Saarland names, 2.0% of the samples): batches with every state equally often
    # and/or a larger state embedding. Chosen on the val NLL averaged over states (each state counts
    # once), because the val NLL over all rows is dominated by the large states.
    "villages": ("val_state_mean", [{}, {"balance_states": True}, {"n_cond_embd": 32},
                                    {"balance_states": True, "n_cond_embd": 32}]),
}
# v1.2 fixed a data bug (Köln encodings, placeholders); the model settings stay those chosen in v1.1, so the
# new numbers measure the data fix, not a new tuning. The selection steps below still run and print what
# their rule would choose now; the model that is kept uses these settings. (On the v1.2 data the rule would
# pick block size 8 for first names: val 2.3013 vs 2.3163 with one seed, about one seed standard deviation.)
FROZEN = {
    "first_names": {"block_size": 5, "grid_run": 1, "n_hidden": 512},  # grid run 1 = weight decay 0.1
    "surnames": {"block_size": 5, "n_hidden": 512},
    "villages": {"block_size": 5, "grid_run": 0, "n_hidden": 512},     # grid run 0 = the default settings
}
SPLITS = ("train", "val")  # the test split is only built with --test
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def train(datasets, vocab_size, cond_sizes, block_size, n_hidden=256, weight_decay=0.01, n_cond_embd=8,
          sample_weights=None, seed=SEED):
    """Train one model with weighted batch sampling; lr x0.1 at a val plateau, stop at the second.

    datasets: {split: (X, C, Y, W)} built with this block_size.
    sample_weights: weights for drawing the batches; default: the row weights W of the train split.
    Returns the model with the weights of its best unweighted val NLL, the loss curve, and the steps
    of the lr drop and of the best val NLL (needed to retrain on all splits later).
    """
    torch.manual_seed(seed)  # initial weights, train subset and batches
    model = ConditionalMLP(vocab_size, cond_sizes, block_size, n_cond_embd=n_cond_embd, n_hidden=n_hidden)
    # AdamW weight decay shrinks every weight by lr * weight_decay per step (decoupled from Adam).
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=weight_decay)
    # With a constant lr the val NLL jumped by +-0.04 between evaluations (measured);
    # lowering it at a plateau makes the weights settle. patience=4: lower on the 5th bad evaluation.
    # threshold=1e-4 (the default, written out): the scheduler counts only improvements of more
    # than 0.01% as better, while best_val below takes any improvement. So the best weights can
    # come from the very step where training stops (this happened in a v1.1 village run).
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
            # Early stopping, lr drops and the best weights use the unweighted val NLL, the main metric.
            # The weighted one depends on a few frequent names (first-name val: werner, fritz,
            # christoph, alfred = 33% of the weight) and is reported only.
            val_nll = evaluate(model, *datasets["val"], weighted=False)
            lr = optimizer.param_groups[0]["lr"]
            curve.append({"step": step + 1, "lr": lr, "train": evaluate(model, *train_sub, weighted=False),
                          "val": val_nll})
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
          f"cond emb {n_cond_embd}{batches_note}, seed {seed}: best val {best_val:.4f} "
          f"(weighted {evaluate(model, *datasets['val']):.4f}) at step {best_step}, "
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


def seed_row(task, kind, settings, seed, steps, model, datasets):
    """One line of results/mlp_seeds.csv."""
    return {"task": task, "model": kind, "n_hidden": settings["n_hidden"], "seed": seed, **steps,
            "train_unw": evaluate(model, *datasets["train"], weighted=False),
            "val_unw": evaluate(model, *datasets["val"], weighted=False),
            "val_w": evaluate(model, *datasets["val"])}


def smallest_good_size(runs):
    """1-SE rule with the seed noise: the smallest n_hidden whose mean val NLL is at most the best mean
    plus the standard deviation over the seeds of the best size. A larger model is only chosen if it is
    better by more than the seed noise. runs: DataFrame with columns n_hidden, val_unw (one row per seed).
    """
    stats = runs.groupby("n_hidden")["val_unw"].agg(["mean", "std"])  # std over the seeds (ddof=1)
    best = stats["mean"].idxmin()
    limit = stats.loc[best, "mean"] + stats.loc[best, "std"]
    print(stats.assign(within=stats["mean"] <= limit).to_string(float_format=lambda x: f"{x:.4f}"))
    return int(stats.index[stats["mean"] <= limit].min())


def results_row(task, name, settings, steps, model, datasets, seed_runs):
    """One line of results/mlp.csv: the seed-42 model and the mean/std of its settings over the seeds."""
    row = {"task": task, "model": name, **settings, **steps}
    for split in SPLITS:
        row[f"{split}_w"] = evaluate(model, *datasets[split])
        row[f"{split}_unw"] = evaluate(model, *datasets[split], weighted=False)
    row["val_unw_seed_mean"] = seed_runs["val_unw"].mean()
    row["val_unw_seed_std"] = seed_runs["val_unw"].std()
    return row


def print_comparison(table, split):
    """NLL of the MLPs next to the bigram baselines on one split."""
    bigram = pd.read_csv(RESULTS / "bigram.csv")
    bigram["model"] = "bigram " + bigram["model"]
    cols = ["task", "model", f"{split}_unw", f"{split}_w"]
    print(f"\n{split} NLL per character (nats). Main metric: _unw = every (name, conditions) row once; "
          "_w = weighted (training objective)")
    print(pd.concat([bigram[cols], table[cols]]).sort_values("task", kind="stable")
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))


def main():
    RESULTS.mkdir(exist_ok=True)
    (CHECKPOINTS / "tuning").mkdir(parents=True, exist_ok=True)
    rows, curves, tuning, tuning_states, seed_runs = [], [], [], [], []
    for task in TASKS:
        t0 = time.time()
        data, stoi, itos, cond_vocab = load_task(task)
        conds = list(cond_vocab)
        cond_sizes = [len(cond_vocab[c]) for c in conds]
        print(f"=== {task}")

        # 1. choose block_size with the default settings: the smallest within MIN_GAIN of the best
        results = []
        for block_size in BLOCK_SIZES:  # in increasing order
            datasets = {split: build_dataset(data, stoi, cond_vocab, split, block_size) for split in SPLITS}
            model, curve, steps = train(datasets, len(stoi), cond_sizes, block_size)
            curves += [{"task": task, "model": "conditional", "block_size": block_size, **DEFAULTS, "seed": SEED,
                        **c} for c in curve]
            results.append((evaluate(model, *datasets["val"], weighted=False), block_size, model, steps, datasets))
        best_val = min(r[0] for r in results)
        rule_block = next(r for r in results if r[0] <= best_val + MIN_GAIN)[1]
        _, block_size, model, steps, datasets = next(r for r in results if r[1] == FROZEN[task]["block_size"])
        settings = {"block_size": block_size, **DEFAULTS}
        print(f"  block_size by the rule: {rule_block}; kept (frozen): {block_size}")

        # 2. the task's extra settings at this block_size, chosen on the task's metric
        if task in GRIDS:
            metric, grid = GRIDS[task]
            col = conds.index("state")
            state_name = {i: state for state, i in cond_vocab["state"].items()}
            candidates = []
            for run, change in enumerate(grid):
                s = {"block_size": block_size, **DEFAULTS, **change}
                if change:
                    m, curve, st = train(datasets, len(stoi), cond_sizes, block_size, **train_args(s, datasets, conds))
                    curves += [{"task": task, "model": "conditional", **s, "seed": SEED, **c} for c in curve]
                else:
                    m, st = model, steps  # the default model of step 1
                scores, train_states, val_states = tuning_scores(m, datasets, col)
                tuning.append({"task": task, "run": run, **s, **st, **scores})
                tuning_states += [{"task": task, "run": run, "state": state_name[i],
                                   "train_unw": train_states[i], "val_unw": val} for i, val in val_states.items()]
                save(CHECKPOINTS / "tuning" / f"{task}_{run}.pt", m, s, cond_sizes, stoi, cond_vocab, st)
                candidates.append((scores[metric], run, s, m, st))
            # the first setting of the list (the default comes first) within MIN_GAIN of the best
            best_score = min(c[0] for c in candidates)
            rule_run = next(c for c in candidates if c[0] <= best_score + MIN_GAIN)[1]
            _, chosen_run, settings, model, steps = candidates[FROZEN[task]["grid_run"]]
            for row in tuning:
                if row["task"] == task:
                    row["chosen"] = row["run"] == chosen_run
            print(f"  run by the rule on {metric}: {rule_run}; kept (frozen): {chosen_run} {settings}")

        # 3. model size: every n_hidden with every seed, the other settings fixed
        size_models = {}
        for n_hidden in SIZES:
            s = {**settings, "n_hidden": n_hidden}
            for seed in SEEDS:
                if n_hidden == settings["n_hidden"] and seed == SEED:
                    m, st = model, steps  # already trained in step 1 or 2
                else:
                    m, curve, st = train(datasets, len(stoi), cond_sizes, block_size,
                                         **train_args(s, datasets, conds), seed=seed)
                    curves += [{"task": task, "model": "conditional", **s, "seed": seed, **c} for c in curve]
                size_models[n_hidden, seed] = (m, st)
                seed_runs.append(seed_row(task, "conditional", s, seed, st, m, datasets))
        runs = pd.DataFrame(seed_runs)
        runs = runs[runs["task"] == task]
        rule_size = smallest_good_size(runs)
        settings["n_hidden"] = FROZEN[task]["n_hidden"]
        model, steps = size_models[settings["n_hidden"], SEED]
        print(f"  n_hidden by the rule: {rule_size}; kept (frozen): {settings['n_hidden']}")

        # 4. ablation: the same settings without condition embeddings, batches by the row weights
        # (without conditions, balancing the states would change the distribution the model learns)
        plain_settings = {**settings, "balance_states": False}
        for seed in SEEDS:
            m, curve, st = train(datasets, len(stoi), [], block_size,
                                 **train_args(plain_settings, datasets, conds), seed=seed)
            curves += [{"task": task, "model": "unconditional", **plain_settings, "seed": seed, **c} for c in curve]
            seed_runs.append(seed_row(task, "unconditional", plain_settings, seed, st, m, datasets))
            if seed == SEED:
                plain, plain_steps = m, st

        runs = pd.DataFrame(seed_runs)
        runs = runs[runs["task"] == task]
        cond_runs = runs[(runs["model"] == "conditional") & (runs["n_hidden"] == settings["n_hidden"])]
        plain_runs = runs[runs["model"] == "unconditional"]
        rows.append(results_row(task, "MLP unconditional", plain_settings, plain_steps, plain, datasets, plain_runs))
        rows.append(results_row(task, "MLP conditional", settings, steps, model, datasets, cond_runs))
        save(CHECKPOINTS / f"{task}.pt", model, settings, cond_sizes, stoi, cond_vocab, steps)
        # the ablation model too, for the NLL breakdown per condition in eval_detail.py
        save(CHECKPOINTS / f"{task}_unconditional.pt", plain, plain_settings, [], stoi, cond_vocab, plain_steps)
        gain = plain_runs["val_unw"].mean() - cond_runs["val_unw"].mean()
        print(f"  val NLL over seeds {SEEDS}: conditional {cond_runs['val_unw'].mean():.4f} "
              f"± {cond_runs['val_unw'].std():.4f}, unconditional {plain_runs['val_unw'].mean():.4f} "
              f"± {plain_runs['val_unw'].std():.4f}, gain of the conditions {gain:.4f} ({time.time() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "mlp.csv", index=False, float_format="%.4f")
    pd.DataFrame(seed_runs).to_csv(RESULTS / "mlp_seeds.csv", index=False, float_format="%.4f")
    pd.DataFrame(curves).to_csv(RESULTS / "mlp_curves.csv", index=False, float_format="%.4f")
    pd.DataFrame(tuning).to_csv(RESULTS / "mlp_tuning.csv", index=False, float_format="%.4f")
    pd.DataFrame(tuning_states).to_csv(RESULTS / "mlp_tuning_states.csv", index=False, float_format="%.4f")
    print_comparison(table, "val")


def add_test_columns():
    """Test NLL of the saved final models (seed 42), added to results/mlp.csv.

    Run once at the very end (python -m experiments.train_mlp --test); nothing is chosen with it.
    Loads the checkpoints instead of training again.
    """
    table = pd.read_csv(RESULTS / "mlp.csv")
    for i, row in table.iterrows():
        suffix = "" if row["model"] == "MLP conditional" else "_unconditional"
        model, _, ckpt = load_checkpoint(CHECKPOINTS / f"{row['task']}{suffix}.pt")
        data, _, _, _ = load_task(row["task"])
        test = build_dataset(data, ckpt["stoi"], ckpt["cond_vocab"], "test", ckpt["block_size"])
        table.loc[i, "test_w"] = evaluate(model, *test)
        table.loc[i, "test_unw"] = evaluate(model, *test, weighted=False)
    table.to_csv(RESULTS / "mlp.csv", index=False, float_format="%.4f")
    print_comparison(table, "test")


if __name__ == "__main__":
    if "--test" in sys.argv:
        add_test_columns()
    else:
        main()
