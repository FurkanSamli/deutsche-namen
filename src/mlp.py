"""Conditional character-level MLP (Bengio et al. 2003), as in makemore part 2."""
import torch


def build_dataset(data, stoi, cond_vocab, split, block_size):
    """Training examples for the MLP, one per predicted character.

    For "anna" with block_size=3:  ... -> a,  ..a -> n,  .an -> n,  ann -> a,  nna -> .
    Returns
      X  (n, block_size)  the previous characters, padded with "." (0) at the start
      C  (n, n_conds)     the condition indices of the name, e.g. (gender, period, state)
      Y  (n,)             the next character
      W  (n,)             the weight of the name's row: batches are sampled with
                          these weights, and val/test NLL is weighted with them
    """
    conds = list(cond_vocab)
    X, C, Y, W = [], [], [], []
    for row in data[data["split"] == split].itertuples(index=False):
        cond = [getattr(row, c) for c in conds]
        context = [0] * block_size
        for ch in row.name + ".":
            ix = stoi[ch]
            X.append(context)
            C.append(cond)
            Y.append(ix)
            W.append(row.weight)
            context = context[1:] + [ix]  # crop and append
    return torch.tensor(X), torch.tensor(C), torch.tensor(Y), torch.tensor(W, dtype=torch.float64)
