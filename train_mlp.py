"""Train the conditional MLP for the three tasks.

For each task: train with every block_size in BLOCK_SIZES and keep the one with the
best weighted val NLL; for first names, also try the settings in REG_GRID (chosen on the
unweighted val NLL); then train the same model without condition embeddings
(ablation), to separate the effect of the longer context from that of the conditions.
Writes
  results/mlp.csv          final models with train/val/test NLL (same columns as bigram.csv)
  results/mlp_curves.csv   train and val NLL every EVAL_EVERY steps, for the notebook
  results/mlp_regularization.csv  train and val NLL of every REG_GRID setting (no test)
  checkpoints/<task>.pt    the chosen conditional model (checkpoints/ is not committed)
  checkpoints/<task>_unconditional.pt  the ablation model without conditions
The website model is trained later on all splits with the chosen settings (see the export step).

Run from the project root: python train_mlp.py
"""
import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from src.dataset import TASKS, load_task
from src.mlp import ConditionalMLP, build_dataset, evaluate

SEED = 42
BLOCK_SIZES = [3, 5, 8]
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
MAX_STEPS = 100_000
EVAL_EVERY = 1_000
PATIENCE = 5             # evaluations without a better val NLL before the lr is lowered
CHUNK_STEPS = 1_000      # batch indices are sampled for this many steps at once
TRAIN_EVAL_SIZE = 60_000 # fixed train subset (about the size of val) for the train curve
DEFAULT_REG = (256, 0.01)  # (n_hidden, weight_decay); 0.01 is the AdamW default
# First names overfit (unweighted NLL train 1.66 vs val 2.29; surnames and villages ~0.08 gap),
# so only they get a small regularization grid at the chosen block_size.
REG_GRID = {"first_names": [(256, 0.01), (256, 0.1), (256, 0.3), (128, 0.01), (128, 0.1)]}
SPLITS = ("train", "val", "test")
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def train(datasets, vocab_size, cond_sizes, block_size, n_hidden=256, weight_decay=0.01):
    """Train one model with weighted batch sampling; lr x0.1 at a val plateau, stop at the second.

    datasets: {split: (X, C, Y, W)} built with this block_size.
    Returns the model with the weights of its best val NLL, the loss curve, and the steps
    of the lr drop and of the best val NLL (needed to retrain on all splits later).
    """
    torch.manual_seed(SEED)
    model = ConditionalMLP(vocab_size, cond_sizes, block_size, n_hidden=n_hidden)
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
    sub = torch.randperm(len(Y))[:TRAIN_EVAL_SIZE]
    train_sub = (X[sub], C[sub], Y[sub], W[sub])

    best_val, best_step, best_state, drop_step, curve = float("inf"), 0, None, None, []
    for step in range(MAX_STEPS):
        if step % CHUNK_STEPS == 0:
            # Batches are drawn with probability proportional to the weights, so the loss below
            # needs no weights (same expected gradient as a weighted loss, much lower variance).
            # One multinomial call per 1000 steps: a call per step would cost 0.55 ms each.
            batches = torch.multinomial(W, CHUNK_STEPS * BATCH_SIZE, replacement=True).view(CHUNK_STEPS, BATCH_SIZE)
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
    print(f"  block {block_size}, {len(cond_sizes)} conditions, hidden {n_hidden}, wd {weight_decay}: best val {best_val:.4f} "
          f"(unweighted {evaluate(model, *datasets['val'], weighted=False):.4f}) at step {best_step}, "
          f"lr drop at {drop_step}, stopped at {curve[-1]['step']}")
    return model, curve, {"best_step": best_step, "drop_step": drop_step}


def results_row(task, name, settings, steps, model, datasets):
    row = {"task": task, "model": name, **settings, **steps}
    for split in SPLITS:
        row[f"{split}_w"] = evaluate(model, *datasets[split])
    for split in SPLITS:
        row[f"{split}_unw"] = evaluate(model, *datasets[split], weighted=False)
    return row


def main():
    RESULTS.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    rows, curves, reg_rows = [], [], []
    for task in TASKS:
        t0 = time.time()
        data, stoi, itos, cond_vocab = load_task(task)
        cond_sizes = [len(cond_vocab[c]) for c in cond_vocab]
        print(f"=== {task}")

        # 1. choose block_size on the weighted val NLL (test is not looked at)
        best = None
        for block_size in BLOCK_SIZES:
            datasets = {split: build_dataset(data, stoi, cond_vocab, split, block_size) for split in SPLITS}
            model, curve, steps = train(datasets, len(stoi), cond_sizes, block_size)
            curves += [{"task": task, "model": "conditional", "block_size": block_size,
                        "n_hidden": DEFAULT_REG[0], "weight_decay": DEFAULT_REG[1], **c} for c in curve]
            val_nll = evaluate(model, *datasets["val"])
            if best is None or val_nll < best[0]:
                best = (val_nll, block_size, model, steps, datasets)
        _, block_size, model, steps, datasets = best
        n_hidden, weight_decay = DEFAULT_REG

        # 2. first names only: regularization grid, chosen on the UNWEIGHTED val NLL (main metric).
        # Test is not looked at; results/mlp_regularization.csv has train and val only.
        if task in REG_GRID:
            candidates = {}
            for setting in REG_GRID[task]:
                if setting == DEFAULT_REG:
                    m, s = model, steps  # already trained in step 1
                else:
                    m, curve, s = train(datasets, len(stoi), cond_sizes, block_size, *setting)
                    curves += [{"task": task, "model": "conditional", "block_size": block_size,
                                "n_hidden": setting[0], "weight_decay": setting[1], **c} for c in curve]
                val_unw = evaluate(m, *datasets["val"], weighted=False)
                candidates[setting] = (val_unw, m, s)
                reg_rows.append({"task": task, "block_size": block_size, "n_hidden": setting[0],
                                 "weight_decay": setting[1], **s,
                                 "train_unw": evaluate(m, *datasets["train"], weighted=False),
                                 "val_unw": val_unw, "val_w": evaluate(m, *datasets["val"])})
            n_hidden, weight_decay = min(candidates, key=lambda setting: candidates[setting][0])
            _, model, steps = candidates[(n_hidden, weight_decay)]
            print(f"  chosen n_hidden {n_hidden}, weight_decay {weight_decay}")
        settings = {"block_size": block_size, "n_hidden": n_hidden, "weight_decay": weight_decay}

        # 3. ablation: the same model and settings without condition embeddings
        plain, curve, plain_steps = train(datasets, len(stoi), [], block_size, n_hidden, weight_decay)
        curves += [{"task": task, "model": "unconditional", **settings, **c} for c in curve]

        rows.append(results_row(task, "MLP unconditional", settings, plain_steps, plain, datasets))
        rows.append(results_row(task, "MLP conditional", settings, steps, model, datasets))
        torch.save({"state_dict": model.state_dict(), **settings, "cond_sizes": cond_sizes,
                    "stoi": stoi, "cond_vocab": cond_vocab, **steps}, CHECKPOINTS / f"{task}.pt")
        # the ablation model too, for the NLL breakdown per condition in eval_detail.py
        torch.save({"state_dict": plain.state_dict(), **settings, "cond_sizes": [],
                    "stoi": stoi, "cond_vocab": cond_vocab, **plain_steps}, CHECKPOINTS / f"{task}_unconditional.pt")
        print(f"  chosen block_size {block_size} ({time.time() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "mlp.csv", index=False, float_format="%.4f")
    pd.DataFrame(curves).to_csv(RESULTS / "mlp_curves.csv", index=False, float_format="%.4f")
    pd.DataFrame(reg_rows).to_csv(RESULTS / "mlp_regularization.csv", index=False, float_format="%.4f")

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
