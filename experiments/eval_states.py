"""Villages: decision rules for a single answer, and why some Bundesländer are hard to recognize.

1. Decision rules. The probability bars of the website stay the calibrated posterior (alpha = 1). For the
   single answer ("Am typischsten für") the rule can differ; the model is not changed:
   A  score = log P(name | state) + alpha * log P(state), alpha in ALPHAS (1 = Bayes decision rule,
      maximal top-1; 0 = the state for which the name is most typical, P(name | state) / P(name)).
   B  threshold: if a state's ratio P(state | name) / P(state) = P(name | state) / P(name) is at least k,
      answer the state with the highest ratio, otherwise the Bayes answer.
   C  boost: multiply the posterior of every state with ratio > k by beta, renormalize, answer the top state.
   Measured by top-1 over all names (correct if the name exists in that state) and balanced accuracy
   (mean recall over the states, on names that exist in one state only).
2. Why are some states hard? Per state, side by side: recall of the MLP (Bayes rule), recall of an
   independent classifier (logistic regression on character 1-4-grams of the name), the share of names
   that carry a suffix typical for the state, where the errors go (neighbors or not), and the number of
   training names. Plus the most distinctive suffixes per state and their shares in the neighbor states.

Writes results/decision_rules.csv, state_recall.csv, state_difficulty.csv, state_suffixes.csv
(each with a split column). Run from the project root: python -m experiments.eval_states [val] [test]   (default: both)
The rules were compared on val; test was evaluated once, for the chosen rule only (TEST_RULES).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.eval_reverse import cond_grid, setup
from src.reverse import log_likelihood

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
THRESHOLDS = [5, 10]
BOOSTS = [2, 3, 5]
# Chosen on val: alpha = 0 for the single answer ("Am typischsten für"); alpha = 1 is the posterior of the
# probability bars. Only these two are evaluated on test.
TEST_RULES = {"alpha=0", "alpha=1"}
SUFFIX_LENGTHS = range(2, 6)
MIN_SHARE = 0.01   # a typical suffix ends at least 1% of the state's training names ...
MIN_LIFT = 3       # ... and is at least 3 times as common there as in the rest of Germany
N_TOP_SUFFIXES = 3
# Bundesländer that share a border. The village model has no Berlin, Hamburg or Bremen (their places are
# city districts and are dropped in clean_geonames.py), so the city states are left out here.
NEIGHBORS = {
    "Baden-Württemberg": ["Bayern", "Hessen", "Rheinland-Pfalz"],
    "Bayern": ["Baden-Württemberg", "Hessen", "Thüringen", "Sachsen"],
    "Brandenburg": ["Mecklenburg-Vorpommern", "Niedersachsen", "Sachsen-Anhalt", "Sachsen"],
    "Hessen": ["Nordrhein-Westfalen", "Niedersachsen", "Thüringen", "Bayern", "Baden-Württemberg",
               "Rheinland-Pfalz"],
    "Mecklenburg-Vorpommern": ["Schleswig-Holstein", "Niedersachsen", "Brandenburg"],
    "Niedersachsen": ["Schleswig-Holstein", "Mecklenburg-Vorpommern", "Brandenburg", "Sachsen-Anhalt",
                      "Thüringen", "Hessen", "Nordrhein-Westfalen"],
    "Nordrhein-Westfalen": ["Niedersachsen", "Hessen", "Rheinland-Pfalz"],
    "Rheinland-Pfalz": ["Nordrhein-Westfalen", "Hessen", "Baden-Württemberg", "Saarland"],
    "Saarland": ["Rheinland-Pfalz"],
    "Sachsen": ["Bayern", "Thüringen", "Sachsen-Anhalt", "Brandenburg"],
    "Sachsen-Anhalt": ["Niedersachsen", "Brandenburg", "Sachsen", "Thüringen"],
    "Schleswig-Holstein": ["Niedersachsen", "Mecklenburg-Vorpommern"],
    "Thüringen": ["Hessen", "Niedersachsen", "Sachsen-Anhalt", "Sachsen", "Bayern"],
}
assert all(s in NEIGHBORS[n] for s in NEIGHBORS for n in NEIGHBORS[s]), "borders must be symmetric"
RESULTS = Path("results")


# 1. decision rules

def evaluate_rule(pred, truth, single):
    """Top-1 over all names, top-1 on single-state names, balanced accuracy and recall per state."""
    n, K = truth.shape
    correct = truth[np.arange(n), pred]
    true_state = truth.argmax(axis=1)
    recall = np.array([correct[single & (true_state == k)].mean() for k in range(K)])
    return {"top1": correct.mean(), "top1_single": correct[single].mean(), "balanced_accuracy": recall.mean()}, recall


def decision_rules(loglik, log_prior):
    """Predictions of every rule and parameter -> list of (rule, parameter, prediction)."""
    posterior = torch.softmax(loglik + log_prior, dim=1).numpy()
    ratio = posterior / np.exp(log_prior.numpy())  # P(state | name) / P(state) = P(name | state) / P(name)
    rules = [("A: prior weight", f"alpha={a:g}", (loglik + a * log_prior).argmax(dim=1).numpy()) for a in ALPHAS]
    bayes, typical = posterior.argmax(axis=1), ratio.argmax(axis=1)
    for k in THRESHOLDS:
        rules.append(("B: threshold", f"k={k}", np.where(ratio.max(axis=1) >= k, typical, bayes)))
        for beta in BOOSTS:
            boosted = np.where(ratio > k, posterior * beta, posterior)  # renormalizing does not change the argmax
            rules.append(("C: boost", f"k={k}, beta={beta}", boosted.argmax(axis=1)))
    return rules


# 2. why are some states hard?

def classifier_probs(train, names):
    """An independent model: logistic regression on character 1-4-grams (word boundaries marked)."""
    vectorizer = CountVectorizer(analyzer="char_wb", ngram_range=(1, 4))
    clf = LogisticRegression(max_iter=3000)
    clf.fit(vectorizer.fit_transform(train["name"]), train["state"])
    assert (clf.classes_ == np.arange(len(clf.classes_))).all()
    return clf.predict_proba(vectorizer.transform(names))


def suffix_shares(train, labels):
    """Share of each state's training names ending in each suffix (length 2-5, shorter than the name).

    Returns a DataFrame suffix x state with the shares, and the number of training names per state.
    """
    size = train["state"].value_counts().reindex(range(len(labels)))
    counts = {}
    for L in SUFFIX_LENGTHS:
        names = train[train["name"].str.len() > L]
        counts[L] = names.groupby([names["name"].str[-L:], "state"]).size()
    shares = pd.concat(counts.values()).unstack(fill_value=0).reindex(columns=range(len(labels)), fill_value=0)
    shares = shares / size.to_numpy()
    shares.columns = labels
    size.index = labels
    return shares, size


def typical_suffixes(shares, size, state):
    """Suffixes typical for a state: share >= MIN_SHARE there and >= MIN_LIFT times the rest of Germany."""
    others = [s for s in shares.columns if s != state]
    rest = (shares[others] * size[others]).sum(axis=1) / size[others].sum()  # pooled other states
    lift = shares[state] / rest.replace(0, np.nan)
    keep = (shares[state] >= MIN_SHARE) & ((lift >= MIN_LIFT) | rest.eq(0))
    return pd.DataFrame({"share_state": shares[state], "share_rest": rest, "lift": lift})[keep]


def top_suffixes(typical, n):
    """The n typical suffixes with the highest lift, skipping one that contains or is contained in a chosen one."""
    chosen = []
    for suffix in typical.sort_values("lift", ascending=False).index:
        if not any(suffix.endswith(c) or c.endswith(suffix) for c in chosen):
            chosen.append(suffix)
        if len(chosen) == n:
            break
    return chosen


def errors_to_neighbors(true_state, pred, labels):
    """Per true state: share of its errors that go to a neighbor, and the share expected if the errors
    went to the other states in proportion to how often each state is predicted overall."""
    pred_share = np.bincount(pred, minlength=len(labels)) / len(pred)
    rows = []
    for k, state in enumerate(labels):
        wrong = pred[(true_state == k) & (pred != k)]
        neighbors = [labels.index(s) for s in NEIGHBORS[state]]
        expected = pred_share[neighbors].sum() / (1 - pred_share[k])
        rows.append({"state": state, "errors": len(wrong), "errors_to_neighbors": np.isin(wrong, neighbors).mean(),
                     "expected_to_neighbors": expected})
    return pd.DataFrame(rows)


def main():
    splits = sys.argv[1:] or ["val", "test"]
    out = {"decision_rules": [], "state_recall": [], "state_difficulty": [], "state_suffixes": []}
    for split in splits:
        data, stoi, cond_vocab, model, rows, names, index = setup("villages", split)
        labels = sorted(cond_vocab["state"], key=cond_vocab["state"].get)
        K, n = len(labels), len(names)
        train = data[data["split"] == "train"]
        prior = np.bincount(train["state"], minlength=K) / len(train)
        log_prior = torch.tensor(prior).log()
        loglik = log_likelihood(model, stoi, names, cond_grid(cond_vocab))
        truth = np.zeros((n, K), dtype=bool)
        truth[rows["name"].map(index).to_numpy(), rows["state"].to_numpy()] = True
        single = truth.sum(axis=1) == 1
        true_state = truth.argmax(axis=1)  # the state of a single-state name

        # 1. decision rules
        recalls = {}
        rules = decision_rules(loglik, log_prior)
        if split == "test":
            rules = [r for r in rules if r[1] in TEST_RULES]
        for rule, param, pred in rules:
            scores, recall = evaluate_rule(pred, truth, single)
            out["decision_rules"].append({"split": split, "rule": rule, "parameter": param, **scores,
                                          "predicted_states": len(np.unique(pred))})
            out["state_recall"] += [{"split": split, "rule": rule, "parameter": param, "state": labels[k],
                                     "recall": recall[k]} for k in range(K)]
            recalls[param] = recall

        # 2. why are some states hard?
        lr_pred = classifier_probs(train, names).argmax(axis=1)
        lr_scores, lr_recall = evaluate_rule(lr_pred, truth, single)
        out["decision_rules"].append({"split": split, "rule": "logistic regression (check)", "parameter": "",
                                      **lr_scores, "predicted_states": len(np.unique(lr_pred))})
        bayes = (loglik + log_prior).argmax(dim=1).numpy()
        neighbors = errors_to_neighbors(true_state[single], bayes[single], labels)
        shares, size = suffix_shares(train, labels)
        val_single = pd.Series(names)[single]
        for k, state in enumerate(labels):
            typical = typical_suffixes(shares, size, state)
            own = val_single[true_state[single] == k]
            marked = own.map(lambda name: any(name.endswith(s) and len(name) > len(s) for s in typical.index))
            out["state_difficulty"].append({
                "split": split, "state": state, "train_names": int(size[state]), "prior": prior[k],
                "names_single": len(own), "recall_mlp": recalls["alpha=1"][k], "recall_mlp_alpha0": recalls["alpha=0"][k],
                "recall_logreg": lr_recall[k], "typical_suffixes": len(typical), "share_with_typical_suffix": marked.mean(),
                **neighbors.iloc[k].drop("state").to_dict()})
            for suffix in top_suffixes(typical, N_TOP_SUFFIXES):
                nb = NEIGHBORS[state]
                top_neighbor = shares.loc[suffix, nb].idxmax()
                out["state_suffixes"].append({
                    "split": split, "state": state, "suffix": suffix, "share_state": typical.loc[suffix, "share_state"],
                    "share_rest": typical.loc[suffix, "share_rest"], "lift": typical.loc[suffix, "lift"],
                    "share_neighbors": (shares.loc[suffix, nb] * size[nb]).sum() / size[nb].sum(),
                    "top_neighbor": top_neighbor, "share_top_neighbor": shares.loc[suffix, top_neighbor]})

    for name, table in out.items():
        pd.DataFrame(table).to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.4f")
    show = lambda df: print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    show(pd.DataFrame(out["decision_rules"]).drop(columns="split"))
    show(pd.DataFrame(out["state_difficulty"]).drop(columns="split"))
    show(pd.DataFrame(out["state_suffixes"]).drop(columns="split"))


if __name__ == "__main__":
    main()
