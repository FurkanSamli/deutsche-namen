"""The name likelihood used for reverse inference must agree with the NLL used in training."""
import pandas as pd
import pytest
import torch

from src.dataset import build_vocab
from src.mlp import ConditionalMLP, build_dataset, evaluate
from src.reverse import log_likelihood


def test_log_likelihood_matches_evaluate():
    names = ["anna", "otto", "ingolstadt", "kleinwaldering"]
    states = [0, 2, 1, 2]
    weights = [3.0, 1.0, 0.5, 2.0]
    stoi, _ = build_vocab(names)
    data = pd.DataFrame({"name": names, "state": states, "weight": weights, "split": "test"})

    torch.manual_seed(0)
    model = ConditionalMLP(len(stoi), [3], block_size=4)
    with torch.no_grad():  # random, non-uniform predictions (a new model predicts almost uniformly)
        for p in model.parameters():
            p.normal_()
    model.eval()

    X, C, Y, W = build_dataset(data, stoi, {"state": {"a": 0, "b": 1, "c": 2}}, "test", block_size=4)
    loglik = log_likelihood(model, stoi, names, torch.tensor([[0], [1], [2]]))  # (names, states)
    nll = -loglik[range(len(names)), states]  # each name under its own state
    n_chars = torch.tensor([len(name) + 1 for name in names], dtype=torch.float64)  # + the end "."
    w = torch.tensor(weights, dtype=torch.float64)

    # evaluate() averages over characters: sum of name NLLs / number of characters.
    assert (nll.sum() / n_chars.sum()).item() == pytest.approx(evaluate(model, X, C, Y, W, weighted=False))
    assert ((w * nll).sum() / (w * n_chars).sum()).item() == pytest.approx(evaluate(model, X, C, Y, W))
