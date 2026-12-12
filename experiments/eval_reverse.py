"""Reverse inference: how well do the models tell where (surnames, villages) or when (first names) a name is from?

Bayes' rule with the trained conditional MLPs (src/reverse.py), on names of a held-out split:
- villages: P(state | name), prior = share of the state among the (name, state) pairs of the training data.
  Unit: a name. A prediction is correct if the name exists in that state (many names exist in several).
- surnames: P(state | name), prior = population share (Destatis). Unit: a (name, state) row of the split.
  Unweighted (every row once, main metric) and weighted by the number of people.
- first names: P(period | name), uniform prior over the 14 periods; gender (0.5 / 0.5) and state (population
  share among the states with data for that gender and period) are summed out. Unit: a (name, period) row.
  Main metric: balanced accuracy (mean recall over the periods). Also with 2010er and 2020er merged, as on
  the website (the model cannot separate them).
Every metric is reported as majority baseline <-> model <-> majority oracle. The baseline always predicts the
most frequent class(es) of the training data; the majority oracle predicts each name's most frequent class in
the split itself. That is the best any method that only sees the name can do for top-1 accuracy (one name, one
prediction); for balanced accuracy and "within 1 period" another choice per name can score higher, so there it
is a reference point, not an upper bound. (The column is called "oracle" in the results.)
Calibration (reliability table and ECE) uses the weighting that matches what the probability means:
villages only names that exist in one state; surnames weighted by people; first names weighted so that every
period has the same total weight (the prior is uniform), within a period by people.
Confidence intervals: 95% bootstrap over names (rows of the same name are resampled together).

Writes results/reverse.csv, reverse_calibration.csv, reverse_confusion.csv.
Run from the project root: python -m experiments.eval_reverse [val] [test]   (default: both)
The code was developed on val; test was evaluated once at the end.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.eval_samples import allowed_cells
from src.dataset import load_task
from src.mlp import load_checkpoint
from src.reverse import log_likelihood, period_loglik, period_weights, population_prior, posterior, topk_correct

SEED = 0
N_BOOT = 1_000
N_BINS = 10   # equal-width bins of the top-1 probability for the reliability table
PERIOD_ORDER = ["vor 1900"] + [f"{decade}er" for decade in range(1900, 2030, 10)]
RESULTS, CHECKPOINTS = Path("results"), Path("checkpoints")


def cond_grid(cond_vocab):
    """Every condition cell as a row of indices, in row-major order (the last condition changes fastest)."""
    sizes = [len(v) for v in cond_vocab.values()]
    return torch.cartesian_prod(*[torch.arange(s) for s in sizes]).view(-1, len(sizes))


def onehot(index, k):
    """A boolean (len(index), k) matrix with one True per row at the given column."""
    out = np.zeros((len(index), k), dtype=bool)
    out[np.arange(len(index)), index] = True
    return out


def hits(scores, truth, k):
    """topk_correct for numpy arrays: is one of the k highest scores of each row a True class of truth?"""
    return topk_correct(torch.as_tensor(scores), torch.as_tensor(truth), k).numpy()


def name_sums(owner, values, n_names):
    """Sum the rows of values (n_rows, d) per name -> (n_names, d). owner[j] = name index of row j."""
    out = np.zeros((n_names, values.shape[1]))
    np.add.at(out, owner, values)
    return out


def bootstrap_counts(n_names, rng):
    """(N_BOOT, n_names): how often each name is drawn in each bootstrap sample (n draws with replacement)."""
    return rng.multinomial(n_names, np.full(n_names, 1 / n_names), size=N_BOOT)


def interval(prefix, values):
    """The 95% percentile interval of bootstrap values as {prefix_low, prefix_high}."""
    low, high = np.percentile(values, [2.5, 97.5])
    return {f"{prefix}_low": low, f"{prefix}_high": high}


def accuracy_rows(owner, w, results, M):
    """Weighted accuracy of model, baseline and oracle with 95% CIs of the model and of model - baseline.

    owner: name index per row; w: row weights (0 = row not in the subset); results: {metric: (model,
    baseline, oracle)} with one bool per row; M: bootstrap counts per name.
    """
    n = M.shape[1]
    W = name_sums(owner, w[:, None], n)[:, 0]
    rows = []
    for metric, (model, baseline, oracle) in results.items():
        S = name_sums(owner, np.stack([w * model, w * baseline, w * oracle], axis=1), n)
        boot_S, boot_W = M @ S, M @ W
        rows.append({"metric": metric, "baseline": S[:, 1].sum() / W.sum(), "model": S[:, 0].sum() / W.sum(),
                     "oracle": S[:, 2].sum() / W.sum(),
                     **interval("model", boot_S[:, 0] / boot_W),
                     **interval("diff", (boot_S[:, 0] - boot_S[:, 1]) / boot_W)})
    return rows


def calibration(owner, w, confidence, correct, M):
    """Reliability table and expected calibration error (ECE) with a 95% CI.

    ECE = sum over bins of (weight of the bin / total weight) * |accuracy in the bin - mean confidence in
    the bin| = sum over bins of |sum w * correct - sum w * confidence| / sum w; the second form is a sum
    over names, so the bootstrap only needs the per-name sums.
    """
    n = M.shape[1]
    B = onehot(np.minimum((confidence * N_BINS).astype(int), N_BINS - 1), N_BINS)
    S_correct = name_sums(owner, B * (w * correct)[:, None], n)
    S_conf = name_sums(owner, B * (w * confidence)[:, None], n)
    W_bin = name_sums(owner, B * w[:, None], n)
    W = W_bin.sum(axis=1)
    ece = np.abs(S_correct.sum(0) - S_conf.sum(0)).sum() / W.sum()
    boot = np.abs(M @ S_correct - M @ S_conf).sum(axis=1) / (M @ W)
    weight, acc, conf = W_bin.sum(0), S_correct.sum(0), S_conf.sum(0)
    table = [{"bin": b, "low": b / N_BINS, "weight_share": weight[b] / weight.sum(),
              "confidence": conf[b] / weight[b] if weight[b] else np.nan,
              "accuracy": acc[b] / weight[b] if weight[b] else np.nan} for b in range(N_BINS)]
    return {"metric": "ece", "model": ece, **interval("model", boot)}, table


def confusion(true, pred, w, labels):
    """Long table of the (true, predicted) weight, with the labels of the classes."""
    df = pd.DataFrame({"true": np.asarray(labels)[true], "pred": np.asarray(labels)[pred], "weight": w})
    return df.groupby(["true", "pred"], as_index=False)["weight"].sum()


def train_ranking(train_classes, k, weights=None):
    """Scores (k,) that rank the classes by their frequency in the training rows (the majority baseline)."""
    return np.bincount(train_classes, weights=weights, minlength=k).astype(float)


def setup(task, split):
    """Data, model, the split's rows and its distinct names (sorted) with their index."""
    data, stoi, itos, cond_vocab = load_task(task)
    model, _, ckpt = load_checkpoint(CHECKPOINTS / f"{task}.pt")
    assert ckpt["stoi"] == stoi, "the checkpoint must use the vocabulary of the current data"
    rows = data[data["split"] == split]
    names = sorted(rows["name"].unique())
    return data, stoi, cond_vocab, model, rows, names, {name: i for i, name in enumerate(names)}


def eval_villages(split, rng):
    """Bundesland inference for villages on one split; a name counts as right if it exists in the predicted state."""
    data, stoi, cond_vocab, model, rows, names, index = setup("villages", split)
    labels = sorted(cond_vocab["state"], key=cond_vocab["state"].get)
    K, n = len(labels), len(names)
    train = data[data["split"] == "train"]
    prior = train_ranking(train["state"].to_numpy(), K)  # every (name, state) pair once (weight 1)
    prior = prior / prior.sum()
    probs = posterior(log_likelihood(model, stoi, names, cond_grid(cond_vocab)), torch.tensor(prior).log()).numpy()

    truth = np.zeros((n, K), dtype=bool)  # all states in which the name exists
    truth[rows["name"].map(index).to_numpy(), rows["state"].to_numpy()] = True
    single = truth.sum(axis=1) == 1
    owner, M = np.arange(n), bootstrap_counts(n, rng)  # one unit per name
    base = np.tile(prior, (n, 1))  # the same scores for every name
    results = {f"top{k}": (hits(probs, truth, k), hits(base, truth, k), np.ones(n, dtype=bool)) for k in (1, 3)}

    metrics = []
    for subset, mask in (("all", np.ones(n, bool)), ("single-state names", single), ("multi-state names", ~single)):
        metrics += [{"subset": subset, "weighting": "names", "n_names": int(mask.sum()), **r}
                    for r in accuracy_rows(owner, mask.astype(float), results, M)]
    # calibration only on single-state names: with several correct states, "correct if one of them"
    # would make the model look too cautious
    ece, table = calibration(owner, single.astype(float), probs.max(axis=1), results["top1"][0], M)
    metrics.append({"subset": "single-state names", "weighting": "names", "n_names": int(single.sum()), **ece})
    calib = [{"weighting": "single-state names", **row} for row in table]
    conf = confusion(truth[single].argmax(axis=1), probs[single].argmax(axis=1), np.ones(single.sum()), labels)
    return metrics, calib, conf


def eval_surnames(split, rng):
    """Bundesland inference for surnames on one split, by rows and by people, with a training-share prior as a check."""
    data, stoi, cond_vocab, model, rows, names, index = setup("surnames", split)
    labels = sorted(cond_vocab["state"], key=cond_vocab["state"].get)
    K, n = len(labels), len(names)
    loglik = log_likelihood(model, stoi, names, cond_grid(cond_vocab))
    probs = posterior(loglik, population_prior(cond_vocab).log()).numpy()

    owner, state, people = rows["name"].map(index).to_numpy(), rows["state"].to_numpy(), rows["weight"].to_numpy()
    truth = onehot(state, K)
    oracle_scores = np.zeros((n, K))
    np.add.at(oracle_scores, (owner, state), people)  # people per (name, state) in this split
    single = np.bincount(owner, minlength=n)[owner] == 1  # the row's name occurs in one state only
    train = data[data["split"] == "train"]
    M = bootstrap_counts(n, rng)

    metrics, calib = [], []
    for weighting, w, train_w in (("rows", np.ones(len(rows)), None), ("people", people, train["weight"].to_numpy())):
        base = np.tile(train_ranking(train["state"].to_numpy(), K, train_w), (len(rows), 1))
        results = {f"top{k}": (hits(probs[owner], truth, k), hits(base, truth, k), hits(oracle_scores[owner], truth, k))
                   for k in (1, 3)}
        for subset, mask in (("all", np.ones(len(rows), bool)), ("single-state names", single)):
            metrics += [{"subset": subset, "weighting": weighting, "n_names": len(np.unique(owner[mask])), **r}
                        for r in accuracy_rows(owner, w * mask, results, M)]
        ece, table = calibration(owner, w, probs[owner].max(axis=1), results["top1"][0], M)
        metrics.append({"subset": "all", "weighting": weighting, "n_names": n, **ece})
        calib += [{"weighting": weighting, **row} for row in table]

    # Check: the same with the training data's share of people per state as the prior. The held-out people
    # follow the state distribution of Wikidata (e.g. Sachsen 8.9% vs 4.8% of today's population), not the
    # population, so this separates errors of the model from the mismatch between prior and evaluation data.
    train_share = train_ranking(train["state"].to_numpy(), K, train["weight"].to_numpy())
    check = posterior(loglik, torch.tensor(train_share / train_share.sum()).log()).numpy()
    correct = check[owner].argmax(axis=1) == state
    base = np.tile(train_share, (len(rows), 1))
    results = {"top1": (correct, hits(base, truth, 1), hits(oracle_scores[owner], truth, 1))}
    ece, table = calibration(owner, people, check[owner].max(axis=1), correct, M)
    metrics += [{"subset": "all", "weighting": "people", "prior": "training share (check)", "n_names": n, **r}
                for r in accuracy_rows(owner, people, results, M) + [ece]]
    calib += [{"weighting": "people, prior = training share (check)", **row} for row in table]
    conf = confusion(state, probs[owner].argmax(axis=1), people, labels)  # weighted by people
    return metrics, calib, conf


def period_metrics(probs, owner, period, people, base_scores, labels, M):
    """Accuracy metrics of the period inference on (name, period) rows, each row once.

    probs: (n_names, P) posteriors; owner, period, people: name index, period index and weight of each row;
    base_scores: training frequency of each period (the majority baseline); labels: period labels by index.
    Returns the metric rows and whether the model's top-1 is right for each row.
    """
    n, P = probs.shape
    order = np.array([PERIOD_ORDER.index(p.split("–")[0]) for p in labels])  # chronological position
    truth = onehot(period, P)
    oracle_scores = np.zeros((n, P))
    np.add.at(oracle_scores, (owner, period), people)  # the name's weight per period in this split
    pred = {"model": probs.argmax(axis=1)[owner], "baseline": np.full(len(period), base_scores.argmax()),
            "oracle": oracle_scores.argmax(axis=1)[owner]}
    within1 = {who: np.abs(order[p] - order[period]) <= 1 for who, p in pred.items()}
    base = np.tile(base_scores, (len(period), 1))
    results = {"top1": (hits(probs[owner], truth, 1), hits(base, truth, 1), hits(oracle_scores[owner], truth, 1)),
               "top3": (hits(probs[owner], truth, 3), hits(base, truth, 3), hits(oracle_scores[owner], truth, 3)),
               "within 1 period": (within1["model"], within1["baseline"], within1["oracle"])}
    metrics = [{"subset": "all", "weighting": "rows", "n_names": n, **r}
               for r in accuracy_rows(owner, np.ones(len(period)), results, M)]

    # balanced accuracy = mean recall over the periods; recall per period
    correct = {who: pred[who] == period for who in pred}
    T = truth.astype(float)
    S_model = name_sums(owner, T * correct["model"][:, None], n)
    W_period = name_sums(owner, T, n)
    recall = {who: (T * c[:, None]).sum(0) / T.sum(0) for who, c in correct.items()}
    with np.errstate(invalid="ignore"):  # a period missing from a bootstrap sample has no recall
        boot = np.nanmean((M @ S_model) / (M @ W_period), axis=1)
    metrics.append({"subset": "all", "weighting": "rows", "n_names": n, "metric": "balanced accuracy",
                    "baseline": recall["baseline"].mean(), "model": recall["model"].mean(),
                    "oracle": recall["oracle"].mean(), **interval("model", boot),
                    **interval("diff", boot - recall["baseline"].mean())})
    for p in np.argsort(order):
        metrics.append({"subset": labels[p], "weighting": "rows", "n_names": int(T[:, p].sum()), "metric": "recall",
                        "baseline": recall["baseline"][p], "model": recall["model"][p], "oracle": recall["oracle"][p]})
    return metrics, correct["model"]


def eval_first_names(split, rng):
    """Period inference for first names on one split (gender marginalized), also with 2010er+2020er merged."""
    data, stoi, cond_vocab, model, rows, names, index = setup("first_names", split)
    labels = sorted(cond_vocab["period"], key=cond_vocab["period"].get)
    G, P, S = (len(cond_vocab[c]) for c in ("gender", "period", "state"))
    n = len(names)
    loglik = log_likelihood(model, stoi, names, cond_grid(cond_vocab)).view(n, G, P, S)
    weights = period_weights(cond_vocab, allowed_cells("first_names", cond_vocab))
    probs = posterior(period_loglik(loglik, weights), torch.full((P,), 1 / P, dtype=torch.float64).log()).numpy()

    # one row per (name, period); its weight = people (Wikidata) and newborns (city data, scaled)
    pairs = rows.groupby(["name", "period"], as_index=False)["weight"].sum()
    owner, period, people = pairs["name"].map(index).to_numpy(), pairs["period"].to_numpy(), pairs["weight"].to_numpy()
    train_pairs = data[data["split"] == "train"].groupby(["name", "period"], as_index=False).size()
    base_scores = train_ranking(train_pairs["period"].to_numpy(), P)
    M = bootstrap_counts(n, rng)
    metrics, correct = period_metrics(probs, owner, period, people, base_scores, labels, M)
    for m in metrics:
        m["classes"] = "14 periods"

    # The same with 2010er and 2020er as one period, as on the website: the model cannot separate them
    # (both come from the same city registers). Rows of a name in both periods become one row.
    merged_labels = ["2010er–2020er" if p == "2010er" else p for p in labels if p != "2020er"]
    to_merged = np.array([merged_labels.index("2010er–2020er" if p in ("2010er", "2020er") else p) for p in labels])
    merged = pd.DataFrame({"owner": owner, "period": to_merged[period], "people": people})
    merged = merged.groupby(["owner", "period"], as_index=False)["people"].sum()
    merge = onehot(to_merged, len(merged_labels)).astype(float)  # (14, 13): period -> merged period
    merged_metrics, _ = period_metrics(probs @ merge, merged["owner"].to_numpy(), merged["period"].to_numpy(),
                                       merged["people"].to_numpy(), base_scores @ merge, merged_labels, M)
    metrics += [{**m, "classes": "13 periods (2010er–2020er merged)"} for m in merged_metrics]
    ones = np.ones(len(pairs))

    # calibration: every period the same total weight, as under the uniform prior; by people within a period
    balanced = people / np.bincount(period, weights=people, minlength=P)[period]
    calib = []
    for weighting, w in (("periods balanced", balanced), ("rows", ones)):
        ece, table = calibration(owner, w, probs[owner].max(axis=1), correct, M)
        metrics.append({"subset": "all", "weighting": weighting, "n_names": n, "classes": "14 periods", **ece})
        calib += [{"weighting": weighting, **row} for row in table]
    chrono = [p for p in PERIOD_ORDER if p in labels]
    conf = confusion(period, probs.argmax(axis=1)[owner], ones, labels)
    conf["true"] = pd.Categorical(conf["true"], chrono)
    conf["pred"] = pd.Categorical(conf["pred"], chrono)
    return metrics, calib, conf.sort_values(["true", "pred"])


def main():
    splits = sys.argv[1:] or ["val", "test"]
    prior = {"villages": "training share", "surnames": "population", "first_names": "uniform"}
    out = {"reverse": [], "reverse_calibration": [], "reverse_confusion": []}
    for split in splits:
        for task, fn in (("villages", eval_villages), ("surnames", eval_surnames), ("first_names", eval_first_names)):
            rng = np.random.default_rng(SEED)
            metrics, calib, conf = fn(split, rng)
            out["reverse"] += [{"split": split, "task": task, "prior": prior[task], **m} for m in metrics]
            out["reverse_calibration"] += [{"split": split, "task": task, **c} for c in calib]
            out["reverse_confusion"].append(conf.assign(split=split, task=task))
    pd.DataFrame(out["reverse"]).to_csv(RESULTS / "reverse.csv", index=False, float_format="%.4f")
    pd.DataFrame(out["reverse_calibration"]).to_csv(RESULTS / "reverse_calibration.csv", index=False, float_format="%.4f")
    pd.concat(out["reverse_confusion"]).to_csv(RESULTS / "reverse_confusion.csv", index=False, float_format="%.4f")

    table = pd.DataFrame(out["reverse"])
    table = table[table["metric"] != "recall"]
    cols = ["split", "task", "classes", "subset", "weighting", "prior", "metric", "n_names", "baseline", "model", "model_low",
            "model_high", "diff_low", "diff_high", "oracle"]
    print(table[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
