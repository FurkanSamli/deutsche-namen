"""Detailed evaluation: where is the model weak, and can its samples be told apart from real names?

1. Test NLL per condition value (unweighted: every (name, conditions) row once) for the interpolated
   bigram, the MLP without conditions and the MLP with conditions.
2. Classifier two-sample test: a logistic regression on character 1-3-grams and the length tries to
   tell real test names from generated ones; accuracy 50% (AUC 0.5) = indistinguishable. Generated names
   come from the same cells in the same number as the real ones.
   Main version on distinct names (each (name, cell) of the test split once, generated duplicates
   removed), so the shape of the names is compared, not their popularity. Extra version with rows drawn
   by weight (first names and surnames; villages all have weight 1). Controls: real vs real from the same
   pool (expected 50%) and train names vs test names (how far the split alone can be told apart).
   Folds and bootstrap confidence intervals are grouped by name, because a name can occur many times
   (in several cells, or repeatedly in the weighted version).
3. Length and suffix distributions of generated names (MLP, T = 1, distinct) vs real test names, with the
   Jensen-Shannon divergence; train vs test names give the noise floor. For villages also the strength of
   the regional suffixes: each suffix in the state where it is most common, in the data and in samples,
   for every village setting tried in train_mlp.py (a check only: the setting is chosen on the val NLL).
Writes results/nll_breakdown.csv, c2st.csv, c2st_features.csv, lengths.csv, suffixes.csv, jsd.csv,
       suffix_strength.csv

Run from the project root after train_bigram and train_mlp: python -m experiments.eval_detail
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.bigram import count_bigrams, interpolate, pairs_of
from src.bigram import sample as sample_bigram
from src.dataset import TASKS, load_task
from src.mlp import build_dataset, char_nll, load_checkpoint
from src.mlp import sample as sample_mlp

SEED = 0
TEMPERATURES = [0.8, 1.0, 1.2]
N_WEIGHTED = 5_000   # rows per class in the weighted version
N_FOLDS = 5
N_BOOT = 1_000
MAX_DRAW = 200_000   # largest batch when collecting distinct names
N_STRENGTH = 20_000  # samples per state for the suffix strength (duplicates kept)
SUFFIXES = {         # each name gets the longest suffix it ends with, so "huber" is not counted as "er"
    "villages": ["ing", "hausen", "itz", "ow", "büttel", "stedt", "weiler", "reuth", "dorf"],
    "surnames": ["mann", "er", "ke", "sen", "ski", "huber", "bauer", "ow", "itz", "inger", "meier", "meyer"],
}
SUFFIX_LABEL = {"meier": "meier/meyer", "meyer": "meier/meyer"}
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


# 1. NLL breakdown

def bigram_model(task, data, stoi, cond_vocab):
    """The interpolated bigram with the k and lambda chosen in train_bigram.py."""
    N = count_bigrams(data, stoi, cond_vocab)
    U = N.sum(dim=tuple(range(len(cond_vocab))))
    chosen = pd.read_csv(RESULTS / "bigram.csv")
    chosen = chosen[chosen["task"] == task].set_index("model")
    return interpolate(N, U, chosen.loc["interpolated", "k"], chosen.loc["unconditional", "k"],
                       chosen.loc["interpolated", "lambda"])


def nll_breakdown(task, data, stoi, cond_vocab, P, model, plain):
    """Unweighted test NLL per character for every value of every condition, for the three models."""
    X, C, Y, _ = build_dataset(data, stoi, cond_vocab, "test", model.block_size)
    cells, ix1, ix2, _ = pairs_of(data, stoi, cond_vocab, "test")
    assert torch.equal(ix2, Y), "pairs_of and build_dataset must list the same characters in the same order"
    per_char = {"bigram": -torch.log(P[cells + (ix1, ix2)]),
                "mlp_unconditional": char_nll(plain, X, C, Y),
                "mlp_conditional": char_nll(model, X, C, Y)}
    test = data[data["split"] == "test"]
    rows = []
    for j, c in enumerate(cond_vocab):
        for value, i in cond_vocab[c].items():
            mask = C[:, j] == i
            if not mask.any():
                continue  # no test names with this value
            row = {"task": task, "condition": c, "value": value,
                   "names": int((test[c] == i).sum()), "chars": int(mask.sum())}
            row.update({m: nll[mask].mean().item() for m, nll in per_char.items()})
            rows.append(row)
    overall = {m: nll.mean().item() for m, nll in per_char.items()}
    return rows, overall


# 2. Classifier two-sample test

def cell_key(key):
    """groupby keys are tuples for several conditions and plain values for one; always use tuples."""
    return key if isinstance(key, tuple) else (key,)


def cell_counts(df, conds):
    """{cell (tuple of condition indices): number of rows of df in that cell}."""
    return {cell_key(key): n for key, n in df.groupby(conds).size().items()}


def draw_rows(df, counts, conds, weighted, rng):
    """k rows of df per cell: by weight with replacement (weighted), or each row at most once
    (not weighted; fewer than k if the cell has fewer rows)."""
    by_cell = {cell_key(key): part for key, part in df.groupby(conds)}
    parts = []
    for cell, k in counts.items():
        part = by_cell.get(cell)
        if part is None:
            continue
        if weighted:
            parts.append(part.sample(k, replace=True, weights="weight", random_state=rng))
        else:
            parts.append(part.sample(min(k, len(part)), random_state=rng))
    return pd.concat(parts)[[*conds, "name"]]


def distinct_names(draw, k):
    """The first k distinct names that draw(n) generates (fewer if the model has fewer for this cell)."""
    names, seen, n = [], set(), 2 * k + 10
    for _ in range(10):
        for name in draw(n):
            if name not in seen:
                seen.add(name)
                names.append(name)
                if len(names) == k:
                    return names
        n = min(2 * n, MAX_DRAW)
    return names


def matched(draw, counts, conds, distinct):
    """Generated names for the same cells in the same number: DataFrame with the conditions and the name."""
    rows = []
    for cell, k in counts.items():
        names = distinct_names(lambda n: draw(cell, n), k) if distinct else draw(cell, k)
        rows += [(*cell, name) for name in names]
    return pd.DataFrame(rows, columns=[*conds, "name"])


def comparisons(data, conds, P, model, itos, weighted, rng):
    """{comparison: (real test names, other names)}, each a DataFrame with the conditions and the name."""
    test, train = data[data["split"] == "test"], data[data["split"] == "train"]
    if weighted:
        real = test.sample(N_WEIGHTED, replace=True, weights="weight", random_state=rng)[[*conds, "name"]]
        other_draw = test.sample(N_WEIGHTED, replace=True, weights="weight", random_state=rng)[[*conds, "name"]]
        same_pool = (real, other_draw)
    else:
        real = test[[*conds, "name"]]
        shuffled = real.sample(frac=1, random_state=rng)
        same_pool = (shuffled.iloc[: len(real) // 2], shuffled.iloc[len(real) // 2:])
    counts = cell_counts(real, conds)
    g = torch.Generator().manual_seed(SEED)
    comps = {"real vs real (same pool)": same_pool,
             "train vs test names": (real, draw_rows(train, counts, conds, weighted, rng)),
             "bigram": (real, matched(lambda cell, n: sample_bigram(P[cell], itos, n, generator=g),
                                      counts, conds, distinct=not weighted))}
    for T in TEMPERATURES:
        draw = lambda cell, n, T=T: sample_mlp(model, itos, list(cell), n, temperature=T, generator=g)
        comps[f"MLP T={T}"] = (real, matched(draw, counts, conds, distinct=not weighted))
    return comps


def classifier():
    """Character 1-3-grams (char_wb pads each word with spaces, so starts and ends are features)
    plus the standardized length, then a logistic regression."""
    features = ColumnTransformer([("ngrams", CountVectorizer(analyzer="char_wb", ngram_range=(1, 3)), "name"),
                                  ("length", StandardScaler(), ["length"])])
    return make_pipeline(features, LogisticRegression(max_iter=2000))


def as_xy(real, other):
    df = pd.concat([real[["name"]], other[["name"]]], ignore_index=True)
    df["length"] = df["name"].str.len()
    y = np.r_[np.zeros(len(real)), np.ones(len(other))]
    return df, y


def c2st(real, other):
    """Out-of-fold real (0) vs other (1) predictions -> accuracy and AUC with 95% bootstrap intervals."""
    df, y = as_xy(real, other)
    # GroupKFold: all rows of a name are in the same fold, so the classifier cannot memorize names.
    proba = cross_val_predict(classifier(), df, y, groups=df["name"], cv=GroupKFold(N_FOLDS),
                              method="predict_proba")[:, 1]
    correct = (proba > 0.5) == y
    # Bootstrap over names: draw the names with replacement; each row counts as often as its name was drawn.
    codes, uniques = pd.factorize(df["name"])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))[codes]
        boot.append((np.average(correct, weights=w), roc_auc_score(y, proba, sample_weight=w)))
    (acc_low, auc_low), (acc_high, auc_high) = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"n_real": len(real), "n_other": len(other),
            "accuracy": correct.mean(), "acc_low": acc_low, "acc_high": acc_high,
            "auc": roc_auc_score(y, proba), "auc_low": auc_low, "auc_high": auc_high}


def top_features(real, other, n=15):
    """Fit on all names; the n-grams that point most strongly to generated (+) and to real (-) names,
    with the share of real and generated names that contain them."""
    df, y = as_xy(real, other)
    clf = classifier().fit(df, y)
    vectorizer = clf[0].named_transformers_["ngrams"]
    ngrams = vectorizer.get_feature_names_out()
    coef = clf[-1].coef_[0][: len(ngrams)]                      # the length coefficient comes last
    present = vectorizer.transform(df["name"]) > 0
    share_real = np.asarray(present[y == 0].mean(axis=0)).ravel()
    share_gen = np.asarray(present[y == 1].mean(axis=0)).ravel()
    order = np.argsort(coef)
    picks = [("real", i) for i in order[:n]] + [("generated", i) for i in order[::-1][:n]]
    return [{"points_to": side, "ngram": ngrams[i].replace(" ", "_"), "coef": coef[i],
             "share_real": share_real[i], "share_generated": share_gen[i]} for side, i in picks]


# 3. Length and suffix distributions

def suffix_of(name, suffixes):
    for s in sorted(suffixes, key=len, reverse=True):
        if name.endswith(s):
            return SUFFIX_LABEL.get(s, s)
    return "other"


def jsd(p, q):
    """Jensen-Shannon divergence in bits (0 = same distribution, 1 = no overlap)."""
    p, q = np.asarray(p, float) / np.sum(p), np.asarray(q, float) / np.sum(q)
    m = (p + q) / 2

    def kl(a):
        nz = a > 0
        return np.sum(a[nz] * np.log2(a[nz] / m[nz]))
    return 0.5 * kl(p) + 0.5 * kl(q)


def distributions(task, real, generated, train, cond_vocab):
    """Length shares (and suffix shares per state) of real, generated and train names, and the JSDs."""
    sets = {"real": real, "generated": generated, "train": train}
    lengths = range(1, max(s["name"].str.len().max() for s in sets.values()) + 1)
    share = {k: s["name"].str.len().value_counts(normalize=True).reindex(lengths, fill_value=0.0)
             for k, s in sets.items()}
    length_rows = [{"task": task, "length": n, **{k: share[k][n] for k in sets}} for n in lengths]
    jsd_rows = [{"task": task, "what": "length", "state": "all",
                 "generated": jsd(share["real"], share["generated"]), "floor": jsd(share["real"], share["train"])}]
    suffix_rows = []
    if task in SUFFIXES:
        labels = list(dict.fromkeys(SUFFIX_LABEL.get(s, s) for s in SUFFIXES[task])) + ["other"]
        for state, i in cond_vocab["state"].items():
            share = {k: s.loc[s["state"] == i, "name"].map(lambda n: suffix_of(n, SUFFIXES[task]))
                     .value_counts(normalize=True).reindex(labels, fill_value=0.0) for k, s in sets.items()}
            suffix_rows += [{"task": task, "state": state, "suffix": lab, **{k: share[k][lab] for k in sets}}
                            for lab in labels]
            jsd_rows.append({"task": task, "what": "suffix", "state": state,
                             "generated": jsd(share["real"], share["generated"]),
                             "floor": jsd(share["real"], share["train"])})
    return length_rows, suffix_rows, jsd_rows


def suffix_strength(data, model, itos, cond_vocab):
    """Villages: each suffix in the state where it is most common in the training names. Its share there
    and in the other states (weighted by their number of training names), in the data and in generated
    names (T = 1, duplicates kept). A model that matches the data has generated = data in both columns."""
    train = data[data["split"] == "train"]
    size = train["state"].value_counts()
    g = torch.Generator().manual_seed(SEED)
    generated = {i: pd.Series(sample_mlp(model, itos, [i], N_STRENGTH, generator=g)) for i in size.index}
    label = {i: state for state, i in cond_vocab["state"].items()}
    rows = []
    for suf in SUFFIXES["villages"]:
        data_share = train.groupby("state")["name"].apply(lambda names: names.str.endswith(suf).mean())
        gen_share = pd.Series({i: names.str.endswith(suf).mean() for i, names in generated.items()})
        top = data_share.idxmax()
        others = size.index != top

        def elsewhere(share):
            return (share[size.index[others]] * size[others]).sum() / size[others].sum()
        rows.append({"suffix": suf, "state": label[top], "data_state": data_share[top],
                     "generated_state": gen_share[top], "data_other": elsewhere(data_share),
                     "generated_other": elsewhere(gen_share), "state_share_of_names": size[top] / size.sum()})
    return rows


def main():
    out = {name: [] for name in ("nll_breakdown", "c2st", "c2st_features", "lengths", "suffixes", "jsd",
                                 "suffix_strength")}
    mlp = pd.read_csv(RESULTS / "mlp.csv").set_index(["task", "model"])
    bigram = pd.read_csv(RESULTS / "bigram.csv").set_index(["task", "model"])
    for task in TASKS:
        data, stoi, itos, cond_vocab = load_task(task)
        conds = list(cond_vocab)
        model, _, ckpt = load_checkpoint(CHECKPOINTS / f"{task}.pt")
        plain, _, _ = load_checkpoint(CHECKPOINTS / f"{task}_unconditional.pt")
        assert ckpt["stoi"] == stoi, "the checkpoint must use the vocabulary of the current data"
        P = bigram_model(task, data, stoi, cond_vocab)
        print(f"=== {task}")

        rows, overall = nll_breakdown(task, data, stoi, cond_vocab, P, model, plain)
        # The overall averages must reproduce the recorded unweighted test NLL.
        recorded = {"bigram": bigram.loc[(task, "interpolated"), "test_unw"],
                    "mlp_unconditional": mlp.loc[(task, "MLP unconditional"), "test_unw"],
                    "mlp_conditional": mlp.loc[(task, "MLP conditional"), "test_unw"]}
        for m in recorded:
            assert abs(overall[m] - recorded[m]) < 1e-4, (m, overall[m], recorded[m])
        out["nll_breakdown"] += rows

        rng = np.random.default_rng(SEED)
        versions = ["distinct", "weighted"] if TASKS[task]["weight"] else ["distinct"]
        for version in versions:
            comps = comparisons(data, conds, P, model, itos, version == "weighted", rng)
            for name, (real, other) in comps.items():
                result = c2st(real, other)
                out["c2st"].append({"task": task, "version": version, "comparison": name, **result})
                print(f"  {version:8s} {name:26s} n {result['n_real']:5d}/{result['n_other']:5d}  "
                      f"acc {result['accuracy']:.3f} [{result['acc_low']:.3f}, {result['acc_high']:.3f}]  "
                      f"AUC {result['auc']:.3f} [{result['auc_low']:.3f}, {result['auc_high']:.3f}]")
            if version == "distinct":
                real, generated = comps["MLP T=1.0"]
                out["c2st_features"] += [{"task": task, **f} for f in top_features(real, generated)]
                lengths, suffixes, divergences = distributions(
                    task, real, generated, comps["train vs test names"][1], cond_vocab)
                out["lengths"] += lengths
                out["suffixes"] += suffixes
                out["jsd"] += divergences
        if task == "villages":
            # every setting of the village grid in train_mlp.py, to compare before and after
            tuning = pd.read_csv(RESULTS / "mlp_tuning.csv").query("task == 'villages'")
            for t in tuning.itertuples(index=False):
                m, _, _ = load_checkpoint(CHECKPOINTS / "tuning" / f"villages_{t.run}.pt")
                settings = {"run": t.run, "balance_states": t.balance_states, "n_cond_embd": t.n_cond_embd,
                            "chosen": t.chosen}
                out["suffix_strength"] += [{**settings, **row} for row in suffix_strength(data, m, itos, cond_vocab)]

    for name, rows in out.items():
        pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.4f")
    # share of each suffix in its top state: data vs generated by each village setting (run)
    strength = pd.DataFrame(out["suffix_strength"])
    table = strength.pivot_table(index=["suffix", "state", "data_state"], columns="run", values="generated_state")
    print("\n" + table.reset_index().to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
