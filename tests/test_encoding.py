"""Names -> integers -> names, and the (context, next character) examples of the MLP."""
import pandas as pd

from src.dataset import build_vocab, decode, encode, to_lower
from src.mlp import build_dataset


def test_encode_decode_roundtrip():
    names = ["anna", "müller", "groß-gerau", "sankt peter"]
    stoi, itos = build_vocab(names)
    assert stoi["."] == 0
    for name in names:
        ids = encode(name, stoi)
        assert 0 not in ids  # "." is only the start/end token
        assert decode(ids, itos) == name


def test_to_lower_turkish_capital_i():
    assert to_lower("İlkay") == "ilkay"  # plain .lower() would give "i" + a combining dot


def test_build_dataset_contexts():
    # The example from the docstring: "anna" with block_size=3.
    stoi, itos = build_vocab(["anna"])
    data = pd.DataFrame({"name": ["anna"], "state": [0], "weight": [1.0], "split": ["train"]})
    X, C, Y, W = build_dataset(data, stoi, {"state": {"x": 0}}, "train", block_size=3)
    contexts = [decode(x, itos) for x in X.tolist()]
    assert contexts == ["...", "..a", ".an", "ann", "nna"]
    assert decode(Y.tolist(), itos) == "anna."
