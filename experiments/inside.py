"""Inside the village model: what did it learn about the states, and how does the state change a name?

1. State map: what each state adds to the input of the hidden layer, projected to 2D with PCA.
   Are bordering states closer than other pairs? (distances in the full space, permutation test)
2. Same seed, different state: one name per state, all generated with the same random numbers
   (inverse-CDF sampling), so the differences between the states come only from the condition.
3. Letter by letter: P(state | the letters typed so far), with the prior of the reverse inference.
   The example names are from the validation split (not seen in training).
Writes results/state_map.csv (+ state_map_stats.csv), results/same_seed.csv, results/prefix_posteriors.csv.

Run from the project root after train_mlp: python -m experiments.inside
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.eval_states import NEIGHBORS
from src.dataset import load_task
from src.mlp import char_nll, load_checkpoint
from src.reverse import encode_names, posterior

SEED = 0
N_PERMUTATIONS = 10_000
N_SEEDS = 10          # rows of the same-seed table
MAX_LEN = 50
EXAMPLES = ["dietraching", "drauschkowitz", "dersekow", "kleinottweiler"]  # val names, one state each
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def state_effects(model):
    """(n_states, n_hidden): what each state adds to the input of the hidden layer.

    The hidden layer sees the state only through lin1, so we compare W_state @ e_s instead of the raw
    embedding e_s: two embeddings that lin1 maps to the same input would act the same.
    The village model has a single condition, so its columns come right after the characters.
    """
    n_chars = model.block_size * model.wte.embedding_dim
    W_state = model.lin1.weight[:, n_chars:]                  # (n_hidden, n_cond_embd)
    return (model.cond_emb[0].weight @ W_state.T).detach().numpy()


def pca_2d(vectors):
    """First two principal components (via SVD of the centered vectors) and their share of the variance."""
    centered = vectors - vectors.mean(axis=0)
    _, S, Vt = np.linalg.svd(centered, full_matrices=False)
    return centered @ Vt[:2].T, S[:2] ** 2 / (S ** 2).sum()


def neighbor_test(vectors, labels, rng):
    """Mean distance between bordering states and between the other pairs, and a permutation p-value:
    the share of random relabelings of the states whose bordering pairs are at least as close."""
    D = np.linalg.norm(vectors[:, None] - vectors[None], axis=2)
    border = np.array([[b in NEIGHBORS[a] for b in labels] for a in labels])
    pairs = np.triu(np.ones_like(border), k=1)              # every pair once
    near, far = D[border & pairs].mean(), D[~border & pairs].mean()
    hits = 0
    for _ in range(N_PERMUTATIONS):
        p = rng.permutation(len(labels))
        hits += D[np.ix_(p, p)][border & pairs].mean() <= near
    return near, far, (hits + 1) / (N_PERMUTATIONS + 1)


@torch.no_grad()
def same_seed_names(model, itos, n_states, u):
    """One name per state, driven by the same uniform numbers u (one per position).

    At position t every state takes the first character whose cumulative probability exceeds u[t]
    (inverse-CDF sampling; ordinary sampling with a fixed random number). The characters are sorted
    alphabetically, so a small change of the probabilities gives a nearby letter.
    """
    C = torch.arange(n_states).view(-1, 1)
    context = torch.zeros(n_states, model.block_size, dtype=torch.long)
    out = torch.zeros(n_states, len(u), dtype=torch.long)
    for t in range(len(u)):
        probs = F.softmax(model(context, C), dim=1)
        ix = (probs.cumsum(dim=1) < u[t]).sum(dim=1).clamp(max=probs.shape[1] - 1)
        out[:, t] = ix
        context = torch.cat([context[:, 1:], ix[:, None]], dim=1)
    return ["".join(itos[i] for i in row).split(".")[0] for row in out.tolist()]


def prefix_posteriors(model, stoi, name, log_prior):
    """(len(name) + 1, n_states): P(state | first k letters) for k = 1 .. len(name), then for the
    complete name (with the end "."), which is the answer of the reverse inference."""
    X, Y, _ = encode_names([name], stoi, model.block_size)
    n_states = len(log_prior)
    logp = torch.stack([-char_nll(model, X, torch.full((len(Y), 1), s), Y) for s in range(n_states)], dim=1)
    return posterior(logp.double().cumsum(dim=0), log_prior)  # row k: the first k+1 characters


def main():
    data, stoi, itos, cond_vocab = load_task("villages")
    model, _, ckpt = load_checkpoint(CHECKPOINTS / "villages.pt")
    assert ckpt["stoi"] == stoi, "the checkpoint must use the vocabulary of the current data"
    labels = sorted(cond_vocab["state"], key=cond_vocab["state"].get)
    rng = np.random.default_rng(SEED)

    # 1. state map
    effects = state_effects(model)
    xy, explained = pca_2d(effects)
    pd.DataFrame({"state": labels, "pc1": xy[:, 0], "pc2": xy[:, 1]}).to_csv(
        RESULTS / "state_map.csv", index=False, float_format="%.4f")
    near, far, p = neighbor_test(effects, labels, rng)
    pd.DataFrame([{"explained_2d": explained.sum(), "distance_bordering": near, "distance_other": far,
                   "p_value": p, "permutations": N_PERMUTATIONS}]).to_csv(
        RESULTS / "state_map_stats.csv", index=False, float_format="%.4f")
    print(f"PCA: the first two components explain {explained.sum():.0%} of the variance")
    print(f"mean distance: bordering states {near:.3f}, other pairs {far:.3f} "
          f"(permutation p = {p:.4f}, {N_PERMUTATIONS} relabelings)")

    # 2. same seed, different state
    rows = []
    for seed in range(N_SEEDS):
        u = torch.rand(MAX_LEN, generator=torch.Generator().manual_seed(seed))
        rows += [{"seed": seed, "state": state, "name": name}
                 for state, name in zip(labels, same_seed_names(model, itos, len(labels), u))]
    same = pd.DataFrame(rows)
    same.to_csv(RESULTS / "same_seed.csv", index=False)
    print(same.pivot(index="seed", columns="state", values="name").to_string())

    # 3. letter by letter, with the prior of the reverse inference (share of the training pairs)
    train_states = data.loc[data["split"] == "train", "state"]
    prior = torch.tensor(np.bincount(train_states, minlength=len(labels)) / len(train_states))
    rows = []
    for name in EXAMPLES:
        assert data.loc[data["name"] == name, "split"].eq("val").all(), f"{name} must be a validation name"
        probs = prefix_posteriors(model, stoi, name, prior.log())
        for k in range(len(name) + 1):
            typed = name[:k + 1] if k < len(name) else name + "."
            rows += [{"name": name, "step": k + 1, "typed": typed, "state": state, "prob": probs[k, j].item()}
                     for j, state in enumerate(labels)]
    prefix = pd.DataFrame(rows)
    prefix.to_csv(RESULTS / "prefix_posteriors.csv", index=False, float_format="%.4f")
    final = prefix[prefix["typed"].str.endswith(".")].sort_values("prob", ascending=False).groupby("name").head(1)
    print(final.to_string(index=False))


if __name__ == "__main__":
    main()
