"""Character vocabulary and encoding, as in makemore.

Names are lowercased before they get here. Index 0 is the special token "."
that marks both the start and the end of a name, so a model can learn which
characters names start and end with.
"""


def build_vocab(names):
    """Map every character that occurs in names to an integer; 0 is reserved for '.'."""
    chars = sorted(set("".join(names)))
    assert "." not in chars, "'.' is the start/end token and must not occur in names"
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # characters get 1, 2, 3, ...
    stoi["."] = 0
    itos = {i: ch for ch, i in stoi.items()}           # the reverse mapping
    return stoi, itos


def encode(name, stoi):
    """'anna' -> list of integers, one per character."""
    return [stoi[ch] for ch in name]


def decode(ids, itos):
    """List of integers -> string."""
    return "".join(itos[i] for i in ids)
