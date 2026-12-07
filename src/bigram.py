"""Conditional bigram baseline, as in makemore part 1, with one count table per condition cell.

A cell is one combination of conditions, e.g. (f, 1950er, Bayern) for first names.
"""
import torch


def count_bigrams(data, stoi, cond_vocab):
    """Weighted bigram counts per condition cell, from the training rows.

    N[c1, c2, ..., ix1, ix2] = summed weight of the training names with conditions
    (c1, c2, ...) in which character ix2 follows character ix1. "." marks the start
    and the end, so "anna" gives the pairs .a an nn na a.
    Shape: first names (2 genders, 14 periods, 16 states, V, V); surnames (16, V, V).
    """
    conds = list(cond_vocab)
    V = len(stoi)
    # float64: the weights are fractional (city data x 0.069), and float32 sums
    # of ~800k small numbers lose precision.
    N = torch.zeros(*[len(cond_vocab[c]) for c in conds], V, V, dtype=torch.float64)
    train = data[data["split"] == "train"]
    for row in train.itertuples(index=False):
        cell = tuple(getattr(row, c) for c in conds)  # e.g. (0, 5, 1) = (f, 1950er, Bayern)
        chs = ["."] + list(row.name) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            N[cell + (stoi[ch1], stoi[ch2])] += row.weight  # makemore: += 1
    return N


def pairs_of(data, stoi, cond_vocab, split):
    """All character pairs of one split as tensors, so that the NLL is one tensor operation.

    Returns (cells, ix1, ix2, w) with one entry per pair j: character ix2[j] follows
    ix1[j] in a name with conditions cells[0][j], cells[1][j], ...; w[j] is the
    weight of that name's row. Same pairs as in count_bigrams, but not summed.
    """
    conds = list(cond_vocab)
    cells = {c: [] for c in conds}
    ix1, ix2, w = [], [], []
    for row in data[data["split"] == split].itertuples(index=False):
        chs = ["."] + list(row.name) + ["."]
        for ch1, ch2 in zip(chs, chs[1:]):
            for c in conds:
                cells[c].append(getattr(row, c))
            ix1.append(stoi[ch1])
            ix2.append(stoi[ch2])
            w.append(row.weight)
    cells = tuple(torch.tensor(cells[c]) for c in conds)
    return cells, torch.tensor(ix1), torch.tensor(ix2), torch.tensor(w, dtype=torch.float64)


def bigram_probs(N, k):
    """Add-k smoothing: P[..., ix1, :] = (N[..., ix1, :] + k) / row sum. makemore uses k = 1.

    Works for the per-cell counts and for the unconditional (V, V) counts alike,
    because each row (the last axis) is normalized on its own.
    """
    P = (N + k) / (N + k).sum(-1, keepdim=True)
    assert torch.allclose(P.sum(-1), torch.ones(1, dtype=P.dtype)), "every row must sum to 1"
    return P


def interpolate(N, U, k, k_uncond, lam):
    """lam * P_cell + (1 - lam) * P_unconditional: the interpolated bigram of train_bigram.py.

    N: per-cell counts, U: unconditional (V, V) counts; each part has its own add-k.
    """
    return lam * bigram_probs(N, k) + (1 - lam) * bigram_probs(U, k_uncond).expand_as(N)


@torch.no_grad()
def sample(P, itos, n, generator=None, max_len=50):
    """Generate n names from one cell's (V, V) table, as in makemore part 1 (batched).

    Start with "." (index 0), draw the next character from the row of the current one,
    stop at ".". Returns a list of n strings without the end "."; a name of length
    max_len was cut off.
    """
    ix = torch.zeros(n, dtype=torch.long)
    out = torch.zeros(n, max_len, dtype=torch.long)
    done = torch.zeros(n, dtype=torch.bool)
    for t in range(max_len):
        ix = torch.multinomial(P[ix], num_samples=1, generator=generator).squeeze(1)
        ix[done] = 0
        out[:, t] = ix
        done |= ix == 0
        if done.all():
            break
    return ["".join(itos[i] for i in row).split(".")[0] for row in out.tolist()]


def nll(P, pairs, weighted=True):
    """Average negative log-likelihood per predicted character (the end "." included).

    P must have the full cell shape (use P.expand for the unconditional table).
    weighted=True: each pair counts with its row's weight (the training objective);
    weighted=False: every (name, conditions) row counts once.
    """
    cells, ix1, ix2, w = pairs
    if not weighted:
        w = torch.ones_like(w)
    logp = torch.log(P[cells + (ix1, ix2)])  # probability of each actual next character
    return (-(w * logp).sum() / w.sum()).item()
