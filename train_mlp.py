"""Train the conditional MLP for the three tasks.

For each task: train with every block_size in BLOCK_SIZES and keep the one with the
best weighted val NLL; then train the same model without condition embeddings
(ablation), to separate the effect of the longer context from that of the conditions.
Writes
  results/mlp.csv          final models with train/val/test NLL (same columns as bigram.csv)
  results/mlp_curves.csv   train and val NLL every EVAL_EVERY steps, for the notebook
  checkpoints/<task>.pt    the chosen conditional model (checkpoints/ is not committed)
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
SPLITS = ("train", "val", "test")
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def train(datasets, vocab_size, cond_sizes, block_size):
    """Train one model with weighted batch sampling; lr x0.1 at a val plateau, stop at the second.

    datasets: {split: (X, C, Y, W)} built with this block_size.
    Returns the model with the weights of its best val NLL, the loss curve, and the steps
    of the lr drop and of the best val NLL (needed to retrain on all splits later).
    """
    torch.manual_seed(SEED)
    model = ConditionalMLP(vocab_size, cond_sizes, block_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    # With a constant lr the val NLL jumps by +-0.04 between evaluations (KARARLAR 2.14);
    # lowering it at a plateau makes the weights settle. patience=4: lower on the 5th bad evaluation.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=PATIENCE - 1)
    X, C, Y, W = datasets["train"]
    sub = torch.randperm(len(Y))[:TRAIN_EVAL_SIZE]
    train_sub = (X[sub], C[sub], Y[sub], W[sub])

    best_val, best_step, best_state, drop_step, curve = float("inf"), 0, None, None, []
    for step in range(MAX_STEPS):
        if step % CHUNK_STEPS == 0:
            # Batches are drawn with probability proportional to the weights (KARARLAR 2.9),
            # so the loss below needs no weights. One multinomial call per 1000 steps (2.13).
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
    print(f"  block {block_size}, {len(cond_sizes)} conditions: best val {best_val:.4f} "
          f"(unweighted {evaluate(model, *datasets['val'], weighted=False):.4f}) at step {best_step}, "
          f"lr drop at {drop_step}, stopped at {curve[-1]['step']}")
    return model, curve, {"best_step": best_step, "drop_step": drop_step}


def results_row(task, name, block_size, steps, model, datasets):
    row = {"task": task, "model": name, "block_size": block_size, **steps}
    for split in SPLITS:
        row[f"{split}_w"] = evaluate(model, *datasets[split])
    for split in SPLITS:
        row[f"{split}_unw"] = evaluate(model, *datasets[split], weighted=False)
    return row


def main():
    RESULTS.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    rows, curves = [], []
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
            curves += [{"task": task, "model": "conditional", "block_size": block_size, **c} for c in curve]
            val_nll = evaluate(model, *datasets["val"])
            if best is None or val_nll < best[0]:
                best = (val_nll, block_size, model, steps, datasets)
        _, block_size, model, steps, datasets = best

        # 2. ablation: the same model without condition embeddings
        plain, curve, plain_steps = train(datasets, len(stoi), [], block_size)
        curves += [{"task": task, "model": "unconditional", "block_size": block_size, **c} for c in curve]

        rows.append(results_row(task, "MLP unconditional", block_size, plain_steps, plain, datasets))
        rows.append(results_row(task, "MLP conditional", block_size, steps, model, datasets))
        torch.save({"state_dict": model.state_dict(), "block_size": block_size, "cond_sizes": cond_sizes,
                    "stoi": stoi, "cond_vocab": cond_vocab, **steps}, CHECKPOINTS / f"{task}.pt")
        print(f"  chosen block_size {block_size} ({time.time() - t0:.0f} s)")

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "mlp.csv", index=False, float_format="%.4f")
    pd.DataFrame(curves).to_csv(RESULTS / "mlp_curves.csv", index=False, float_format="%.4f")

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
