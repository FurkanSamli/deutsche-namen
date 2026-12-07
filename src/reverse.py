"""Reverse inference with the trained MLPs: P(condition | name) by Bayes' rule.

P(c | name) = P(name | c) · P(c) / Σ_c' P(name | c') · P(c')

P(name | c) is the product of the next-character probabilities of the generative model (the end "."
included), the same quantity whose average negative log is the NLL. No separate classifier is trained.
"""
from pathlib import Path

import pandas as pd
import torch

from src.mlp import char_nll

POPULATION = Path(__file__).resolve().parent.parent / "data" / "population.csv"


def encode_names(names, stoi, block_size):
    """All (context, next character) examples of a list of names, as in build_dataset, without conditions.

    Returns X (M, block_size), Y (M,) and owner (M,): owner[j] is the index in names of example j.
    """
    X, Y, owner = [], [], []
    for i, name in enumerate(names):
        context = [0] * block_size
        for ch in name + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            owner.append(i)
            context = context[1:] + [ix]  # crop and append
    return torch.tensor(X), torch.tensor(Y), torch.tensor(owner)


@torch.no_grad()
def log_likelihood(model, stoi, names, cond_grid):
    """log P(name | c) for every name and every condition row c of cond_grid.

    names: list of N lowercased names; cond_grid: (K, n_conds) condition indices, e.g. all 16 states
    as [[0], [1], ..., [15]]. Returns an (N, K) float64 tensor: the sum of the log-probabilities of
    each name's characters under condition k.
    """
    X, Y, owner = encode_names(names, stoi, model.block_size)
    out = torch.zeros(len(names), len(cond_grid), dtype=torch.float64)
    for k, cond in enumerate(cond_grid.tolist()):
        C = torch.tensor(cond).expand(len(Y), len(cond))  # the same condition for every example
        logp = -char_nll(model, X, C, Y).double()         # log P(next character), one per example
        out[:, k].index_add_(0, owner, logp)              # sum over the characters of each name
    return out


def posterior(loglik, log_prior):
    """(N, K) log P(name | c) and (K,) log P(c) -> (N, K) P(c | name); every row sums to 1.

    Computed in log space with logsumexp: the likelihood of a whole name is tiny (e^-15 for 8
    characters at 1.8 nats each), so the product of probabilities would lose precision.
    """
    log_joint = loglik + log_prior
    return torch.exp(log_joint - torch.logsumexp(log_joint, dim=1, keepdim=True))


def population_prior(cond_vocab):
    """P(state) proportional to the population (Destatis, data/population.csv), in the order of cond_vocab."""
    pop = pd.read_csv(POPULATION).set_index("state")["population"]
    states = sorted(cond_vocab["state"], key=cond_vocab["state"].get)  # labels by index
    shares = torch.tensor(pop[states].to_numpy(), dtype=torch.float64)
    return shares / shares.sum()


def period_weights(cond_vocab, allowed):
    """Weights w[g, p, s] = P(g) · P(s | g, p) to marginalize gender and state for the period inference.

    P(g) = 0.5 for each gender (Wikidata is 80% men; the question is the period, not the gender).
    P(s | g, p) = population share among the states allowed for (g, p), 0 for the others.
    allowed: cells with enough data, as dicts {"gender", "period", "state"} (support mask).
    For every period the weights sum to 1 over (g, s).
    """
    gv, pv, sv = cond_vocab["gender"], cond_vocab["period"], cond_vocab["state"]
    pop = population_prior(cond_vocab)
    mask = torch.zeros(len(gv), len(pv), len(sv), dtype=torch.float64)
    for cell in allowed:
        mask[gv[cell["gender"]], pv[cell["period"]], sv[cell["state"]]] = 1.0
    w = mask * pop                         # population of the allowed states
    w = w / w.sum(dim=2, keepdim=True)     # P(s | g, p)
    return w / len(gv)                     # times P(g) = 0.5


def period_loglik(loglik_cells, weights):
    """log P(name | p) = log Σ_g Σ_s w[g, p, s] · P(name | g, p, s).

    loglik_cells: (N, G, P, S) log P(name | g, p, s); weights from period_weights (zeros outside the
    mask give log 0 = -inf, which logsumexp ignores). Returns (N, P).
    """
    return torch.logsumexp(loglik_cells + weights.log(), dim=(1, 3))


def topk_correct(probs, truth, k):
    """For each row: is one of the k most probable classes a correct one?

    probs: (N, K) posteriors; truth: (N, K) bool, True for the correct classes (several for a village
    name that exists in several states). Returns an (N,) bool tensor, so the caller can average it
    over any group or weight it.
    """
    top = probs.topk(k, dim=1).indices
    return truth.gather(1, top).any(dim=1)
