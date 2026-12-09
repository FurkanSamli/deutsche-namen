"""Reproduce all results, starting from the data snapshot in data/processed/ (see data/DATA.md).

    python run_all.py                 tests -> training -> test evaluation -> evaluation scripts
                                      -> website models -> notebooks
    python run_all.py --refresh-data  first download the sources again and rebuild data/processed/
                                      (the sources are live databases, so the numbers will differ a
                                      little from the README)

Every step is a script that can also be run on its own (see the README); this list is the order in
which they depend on each other. Outputs: results/ (tables), checkpoints/ (models, not committed), web/models/ (website models), figures/.
"""
import subprocess
import sys
import time
from pathlib import Path

# Download and process the raw data (only with --refresh-data; data/processed/ is in the repository).
DATA_STEPS = [
    ["scripts/fetch_wikidata.py"],
    ["scripts/fetch_cities.py"],
    ["scripts/fetch_geonames.py"],
    ["scripts/clean_cities.py"],
    ["scripts/clean_geonames.py"],
    ["scripts/clean_wikidata.py"],
    ["scripts/build_datasets.py"],
    ["scripts/stats.py"],
]
STEPS = [
    ["-m", "pytest", "-q"],                        # split by name, encoding, likelihood
    ["-m", "experiments.train_bigram"],            # bigram baselines, chosen on val
    ["-m", "experiments.train_mlp"],               # MLP: block size, settings, model size, seeds (val)
    # The test split is used only here, after all choices, for the chosen models:
    ["-m", "experiments.train_bigram", "--test"],
    ["-m", "experiments.train_mlp", "--test"],
    ["-m", "experiments.eval_samples"],            # novelty, gender consistency, leakage
    ["-m", "experiments.eval_detail"],             # NLL per condition, realism test, lengths, suffixes
    ["-m", "experiments.eval_reverse"],            # reverse inference on val and test
    ["-m", "experiments.eval_states"],             # decision rules and hard states (villages)
    ["-m", "experiments.learning_curve"],          # would more data help? (val)
    ["-m", "experiments.inside"],                  # state map, same-seed names, letter by letter (villages)
    # Website: retrain the chosen models on all data, export them to web/models/, check JavaScript = Python
    # (the test is skipped if Node.js is not installed).
    ["-m", "experiments.export_web"],
    ["-m", "pytest", "-q", "tests/test_web.py"],
    # The notebooks only read results/; run them again so their charts show the new numbers.
    # record_timing=False: no execution timestamps, so an unchanged result gives an unchanged notebook.
    ["-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
     "--ExecutePreprocessor.record_timing=False", *sorted(map(str, Path("notebooks").glob("0*.ipynb")))],
]


def run(args):
    print(f"\n$ python {' '.join(args)}", flush=True)
    start = time.time()
    subprocess.run([sys.executable, *args], check=True)  # stop at the first failing step
    print(f"--- done in {time.time() - start:.0f} s", flush=True)


def main():
    start = time.time()
    steps = (DATA_STEPS if "--refresh-data" in sys.argv else []) + STEPS
    for args in steps:
        run(args)
    print(f"\nall steps done in {(time.time() - start) / 60:.0f} min")


if __name__ == "__main__":
    main()
