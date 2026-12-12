"""Conditional character-level MLP (Bengio et al. 2003), as in makemore part 2."""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalMLP(nn.Module):
    """Context characters + condition embeddings -> hidden tanh layer -> next-character logits.

    Like the MLP in makemore, plus one embedding table per condition. No BatchNorm,
    so that the forward pass on the website stays two matrix multiplications.
    """

    def __init__(self, vocab_size, cond_sizes, block_size, n_embd=16, n_cond_embd=8, n_hidden=256):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)  # one vector per character (C in makemore part 2)
        # one table per condition, e.g. sizes [2, 14, 16] for (gender, period, state)
        self.cond_emb = nn.ModuleList(nn.Embedding(size, n_cond_embd) for size in cond_sizes)
        n_in = block_size * n_embd + len(cond_sizes) * n_cond_embd
        self.lin1 = nn.Linear(n_in, n_hidden)
        self.lin2 = nn.Linear(n_hidden, vocab_size)
        with torch.no_grad():
            # makemore part 3: a small last layer makes the first predictions almost
            # uniform, so training starts at a loss of about ln(vocab_size).
            self.lin2.weight *= 0.1
            self.lin2.bias.zero_()

    def hidden(self, X, C):
        """Hidden-layer activations (B, n_hidden); also used for the tanh histogram."""
        emb = self.wte(X).view(X.shape[0], -1)                             # (B, block_size * n_embd)
        conds = [table(C[:, j]) for j, table in enumerate(self.cond_emb)]  # each (B, n_cond_embd)
        x = torch.cat([emb, *conds], dim=1)                                # (B, n_in)
        return torch.tanh(self.lin1(x))

    def forward(self, X, C):
        """X (B, block_size) character indices, C (B, n_conds) condition indices -> logits (B, V)."""
        return self.lin2(self.hidden(X, C))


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


@torch.no_grad()
def sample_raw(model, itos, cond, n, temperature=1.0, generator=None, max_len=50):
    """Generate n strings for one condition, character by character (the makemore sampling loop).

    cond: condition indices, e.g. [gender, period, state]; [] for the unconditional model.
    temperature: the logits are divided by it before the softmax. 1 = the model's own
      distribution; < 1 sharper (common names more often); > 1 flatter (more unusual names).
    max_len: safety limit (longest training name: 41 characters). A returned string of
      length max_len never sampled "." and was cut off.
    Returns a list of n strings without the end ".", including broken ones (see sample()).
    """
    C = torch.tensor([cond] * n, dtype=torch.long).view(n, len(cond))  # the same condition for every row
    context = torch.zeros(n, model.block_size, dtype=torch.long)       # start: "...", all "."
    out = torch.zeros(n, max_len, dtype=torch.long)
    done = torch.zeros(n, dtype=torch.bool)
    for t in range(max_len):
        logits = model(context, C)
        probs = F.softmax(logits / temperature, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(1)
        ix[done] = 0                     # finished names only get more "." (ignored below)
        out[:, t] = ix
        done |= ix == 0                  # "." (index 0) ends a name
        if done.all():
            break
        context = torch.cat([context[:, 1:], ix[:, None]], dim=1)  # crop and append
    # decode and cut at the first "." (names contain no other dots)
    return ["".join(itos[ix] for ix in row).split(".")[0] for row in out.tolist()]


# A generated string counts as a name if it is not empty, ended with "." before max_len, and has
# letters joined by single "-", "'" or " " (none at the start or end, never two in a row): the
# shape of every training name. The same rule is isClean() in web/model.js, so the evaluation
# here and the website show the same kind of names.
NAME_SHAPE = re.compile(r"[^-' ]+(?:[-' ][^-' ]+)*")
MAX_ROUNDS = 20  # broken strings are <= 0.1% at T = 1 and 0.1-0.3% at T = 1.2, so one extra round is almost always enough


def is_clean(name, max_len=50):
    """True if a generated string is a well-formed name (see NAME_SHAPE)."""
    return len(name) < max_len and NAME_SHAPE.fullmatch(name) is not None


def sample(model, itos, cond, n, temperature=1.0, generator=None, max_len=50):
    """n well-formed names for one condition: sample_raw(), broken strings rejected and redrawn.

    Rejection changes the sampling distribution only by leaving out the broken strings; the
    likelihoods (and the reverse inference) are not affected.
    """
    names = []
    for _ in range(MAX_ROUNDS):
        names += [name for name in sample_raw(model, itos, cond, n - len(names), temperature, generator, max_len)
                  if is_clean(name, max_len)]
        if len(names) == n:
            return names
    raise RuntimeError(f"only {len(names)} of {n} well-formed names after {MAX_ROUNDS} rounds")


def load_checkpoint(path):
    """A model saved by train_mlp.py -> (model, itos, checkpoint dict with settings and vocabularies)."""
    ckpt = torch.load(path)
    model = ConditionalMLP(len(ckpt["stoi"]), ckpt["cond_sizes"], ckpt["block_size"],
                           n_cond_embd=ckpt["n_cond_embd"], n_hidden=ckpt["n_hidden"])
    model.load_state_dict(ckpt["state_dict"])
    itos = {i: ch for ch, i in ckpt["stoi"].items()}
    return model, itos, ckpt


@torch.no_grad()
def char_nll(model, X, C, Y, chunk=50_000):
    """Negative log-likelihood of every example (one value per predicted character)."""
    return torch.cat([F.cross_entropy(model(X[i:i + chunk], C[i:i + chunk]), Y[i:i + chunk], reduction="none")
                      for i in range(0, len(Y), chunk)])


@torch.no_grad()
def evaluate(model, X, C, Y, W, weighted=True, chunk=50_000):
    """Average negative log-likelihood per predicted character, like nll() in src/bigram.py.

    weighted=True: sum(w * nll) / sum(w) with the row weights (the training objective);
    weighted=False: every (name, conditions) row counts once (w = 1).
    Runs in chunks, so that large splits do not need one huge logits tensor.
    """
    w = W if weighted else torch.ones_like(W)
    total = 0.0
    for i in range(0, len(Y), chunk):
        logits = model(X[i:i + chunk], C[i:i + chunk])
        nll = F.cross_entropy(logits, Y[i:i + chunk], reduction="none")  # one value per example
        total += (w[i:i + chunk] * nll.double()).sum().item()
    return total / w.sum().item()
