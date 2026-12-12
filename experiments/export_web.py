"""Final models for the website: train on all data, export the weights for the JavaScript code.

The evaluation models never saw the validation and test names, so the most common names of these
splits (first names: werner, fritz, friedrich ...) could never be generated on the site. The website
models are trained again on train + val + test with the chosen settings and the same schedule: lr 1e-3,
x0.1 at the step where the evaluation run lowered it, stop at the evaluation run's best step (no
validation set is left to decide). The reported metrics stay those of the held-out evaluation.
Writes
  checkpoints/<task>_all.pt   the website models (checkpoints/ is not committed)
  web/models/<task>.json      weights (float32, base64) and vocabularies for web/model.js
  web/models/meta.json        priors and sampling tables of the website
  web/models/reference.json   Python log-likelihoods of a few names, to test web/model.js (web/check.js)

Run from the project root after train_mlp: python -m experiments.export_web
"""
import base64
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.eval_samples import allowed_cells
from experiments.train_mlp import BATCH_SIZE, CHUNK_STEPS, LEARNING_RATE, SEED, save, train_args
from src.dataset import TASKS, load_task
from src.mlp import ConditionalMLP, build_dataset, load_checkpoint
from src.reverse import log_likelihood, period_weights, population_prior

torch.use_deterministic_algorithms(True)

WEB = Path("web/models")
CHECKPOINTS = Path("checkpoints")
# a few names per task and condition for the JavaScript test (each name under every listed condition)
REFERENCE = {
    "first_names": (["gertrud", "kevin", "mia", "ayşe", "jean-luc"],
                    [{"gender": "f", "period": "1950er", "state": "Bayern"},
                     {"gender": "m", "period": "2010er", "state": "Nordrhein-Westfalen"}]),
    "surnames": (["müller", "hinterhuber", "nguyen"], [{"state": "Bayern"}, {"state": "Hamburg"}]),
    "villages": (["kleinwaldering", "drauschkowitz", "groß bölkow", "bad tölz"],
                 [{"state": "Bayern"}, {"state": "Sachsen"}, {"state": "Saarland"}]),
}


def train_fixed(dataset, vocab_size, cond_sizes, settings, steps, sample_weights):
    """train() of train_mlp.py without a validation set: lr x0.1 at drop_step, stop at best_step."""
    torch.manual_seed(SEED)
    model = ConditionalMLP(vocab_size, cond_sizes, settings["block_size"], n_cond_embd=settings["n_cond_embd"],
                           n_hidden=settings["n_hidden"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=settings["weight_decay"])
    X, C, Y, W = dataset
    draw_weights = W if sample_weights is None else sample_weights
    # train() draws its train-curve subset here; the same call keeps the random numbers in step, so on
    # the train split alone this function gives exactly the evaluation model (checked bit for bit).
    torch.randperm(len(Y))
    for step in range(steps["best_step"]):
        if step == steps["drop_step"]:  # the evaluation run lowered the lr after this many steps
            optimizer.param_groups[0]["lr"] = LEARNING_RATE * 0.1
        if step % CHUNK_STEPS == 0:
            batches = torch.multinomial(draw_weights, CHUNK_STEPS * BATCH_SIZE, replacement=True).view(CHUNK_STEPS, BATCH_SIZE)
        ix = batches[step % CHUNK_STEPS]
        loss = F.cross_entropy(model(X[ix], C[ix]), Y[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model


def weights_json(tensor):
    """A weight matrix as {"shape", "data"}: little-endian float32 bytes in base64 (4 bytes per weight,
    read in JavaScript with a Float32Array), smaller than decimal numbers and exactly the trained values."""
    data = tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()
    return {"shape": list(tensor.shape), "data": base64.b64encode(data).decode("ascii")}


def model_json(model, stoi, cond_vocab):
    """The model's vocabularies and weights as a JSON-ready dict for web/model.js."""
    return {
        "block_size": model.block_size,
        "chars": sorted(stoi, key=stoi.get),  # index -> character, "." = 0
        "conditions": [{"name": c, "values": sorted(v, key=v.get)} for c, v in cond_vocab.items()],
        "wte": weights_json(model.wte.weight),
        "cond_emb": [weights_json(table.weight) for table in model.cond_emb],
        "lin1_weight": weights_json(model.lin1.weight), "lin1_bias": weights_json(model.lin1.bias),
        "lin2_weight": weights_json(model.lin2.weight), "lin2_bias": weights_json(model.lin2.bias),
    }


def reference_values(model, stoi, cond_vocab, names, cells):
    """Python log-likelihoods of each name in each condition cell, for web/check.js to match."""
    grid = torch.tensor([[cond_vocab[c][cell[c]] for c in cond_vocab] for cell in cells])
    loglik = log_likelihood(model, stoi, names, grid)
    return [{"name": name, "condition": cell, "loglik": loglik[i, k].item()}
            for i, name in enumerate(names) for k, cell in enumerate(cells)]


def meta_json(vocabs, data):
    """Priors and sampling tables (labels instead of indices)."""
    states = sorted(vocabs["first_names"]["state"], key=vocabs["first_names"]["state"].get)
    pop = population_prior(vocabs["first_names"])
    village_states = sorted(vocabs["villages"]["state"], key=vocabs["villages"]["state"].get)
    village_counts = torch.bincount(torch.tensor(data["villages"]["state"].to_numpy()), minlength=len(village_states))
    cells = allowed_cells("first_names", vocabs["first_names"])
    weights = period_weights(vocabs["first_names"], cells)  # (gender, period, state)
    assert not weights.isnan().any(), "every (gender, period) needs at least one allowed state"
    return {
        "population_share": dict(zip(states, pop.tolist())),       # names: "Ganz Deutschland", profiles
        "village_share": dict(zip(village_states, (village_counts / village_counts.sum()).tolist())),  # prior
        "allowed_cells": [[c["gender"], c["period"], c["state"]] for c in cells],  # >= 50 real examples
        "period_weights": {"genders": sorted(vocabs["first_names"]["gender"], key=vocabs["first_names"]["gender"].get),
                           "periods": sorted(vocabs["first_names"]["period"], key=vocabs["first_names"]["period"].get),
                           "states": states, "values": weights.tolist()},
    }


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    vocabs, data_all, reference = {}, {}, {}
    for task in TASKS:
        data, stoi, itos, cond_vocab = load_task(task)
        conds = list(cond_vocab)
        model_eval, _, ckpt = load_checkpoint(CHECKPOINTS / f"{task}.pt")
        assert ckpt["stoi"] == stoi, "the checkpoint must use the vocabulary of the current data"
        settings = {k: ckpt[k] for k in ("block_size", "n_hidden", "weight_decay", "n_cond_embd", "balance_states")}
        steps = {"best_step": ckpt["best_step"], "drop_step": ckpt["drop_step"]}
        everything = data.assign(split="all")  # train + val + test
        dataset = build_dataset(everything, stoi, cond_vocab, "all", settings["block_size"])
        weights = train_args(settings, {"train": dataset}, conds)["sample_weights"]
        print(f"=== {task}: {settings}, {steps}, {len(dataset[2]):,} examples")
        model = train_fixed(dataset, len(stoi), [len(cond_vocab[c]) for c in conds], settings, steps, weights)
        save(CHECKPOINTS / f"{task}_all.pt", model, settings, [len(cond_vocab[c]) for c in conds], stoi, cond_vocab, steps)
        (WEB / f"{task}.json").write_text(json.dumps(model_json(model, stoi, cond_vocab)))
        reference[task] = reference_values(model, stoi, cond_vocab, *REFERENCE[task])
        vocabs[task], data_all[task] = cond_vocab, data
        print(f"  {(WEB / f'{task}.json').stat().st_size / 1e6:.2f} MB")
    (WEB / "meta.json").write_text(json.dumps(meta_json(vocabs, data_all), ensure_ascii=False, indent=1))
    (WEB / "reference.json").write_text(json.dumps(reference, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
