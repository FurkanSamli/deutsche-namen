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
