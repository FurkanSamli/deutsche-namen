# Deutsche Namen – conditional character-level name generators

Character-level generative models (in the style of *makemore*) that generate realistic but fictional
first names, surnames and village names seen in Germany, conditioned on gender, birth decade and
Bundesland. The same models are used in reverse ("Where is this name from?") to estimate the
Bundesland and period of a name with Bayes' rule.

> The models reflect the distribution of names in the data below; they say nothing about who is
> German or where a name originally comes from.

*Work in progress: method, results and the live demo will be added here.*

## Data

| Source | Content | License |
|---|---|---|
| [Wikidata](https://www.wikidata.org) (queried via the [QLever](https://qlever.dev) SPARQL endpoint) | People born in Germany: given name, family name, birth year, gender, Bundesland of the birthplace | CC0 |
| [Statistisches Amt München](https://opendata.muenchen.de/dataset/vornamen-von-neugeborenen) | First names of newborns in München, 2013–2025, with counts | [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0) |
| [Standesamt Stadt Köln](https://ckan.open.nrw.de/dataset/vornamen-2019-2022-k) (via open.nrw) | First names of newborns in Köln, 2010–2023, with counts | [dl-de/zero-2-0](https://www.govdata.de/dl-de/zero-2-0) |
| [Bundesstadt Bonn](https://opendata.bonn.de) (via open.nrw) | First names of newborns in Bonn, 2021–2025, with counts | CC0 |
| [GeoNames](https://www.geonames.org) | Populated places in Germany with their Bundesland | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Statistisches Bundesamt (Destatis)](https://www.destatis.de/DE/Themen/Laender-Regionen/Regionales/Gemeindeverzeichnis/Administrativ/02-bundeslaender.html) | Population of the 16 Bundesländer on 31.12.2024 (based on Zensus 2022), the prior of the reverse inference ([`data/population.csv`](data/population.csv)) | Reproduction permitted with source attribution: © Statistisches Bundesamt (Destatis), 2025 |

### Notes and limitations

- **Wikidata notability bias:** Wikidata contains people notable enough to have an entry, so the data
  is skewed towards men and older birth years.
- **Conditions:** first names are conditioned on gender, period ("vor 1900", then decades from the 1900s
  to the 2020s) and the 16 Bundesländer; surnames on the Bundesland only; villages on 13 Bundesländer.
- **Recent years only come from three cities:** the newborn statistics come from München, Köln and Bonn.
  These are large cities and do not represent Bayern or NRW as a whole, even though they are labeled
  with their Bundesland in the data. For the 2010s and 2020s there is (almost) no data for any other
  place. For these combinations the model combines what it learned about the Bundesland (from earlier
  decades) with what it learned about the decade (from the three cities), so these names are an
  extrapolation, not observed data.
- **Weighting of the city data:** the city statistics count every newborn, while Wikidata has a few
  thousand people per decade, so without weights München, Köln and Bonn would dominate the training data.
  Each city period is scaled down to the size of an average Wikidata decade of the 1900s–1990s (2010s ×
  0.069, 2020s × 0.117). The 2010s and 2020s are the weakest periods of the first-name model (test NLL
  2.54 and 2.48 nats per character vs 1.90–2.03 for all other periods). This is partly the deliberate cost
  of the weighting (the model sees these periods less often) and partly because the city registers list
  many rare names. In return, modern names do not leak into earlier decades: samples for Bayern × 1950s
  contain no more city-only names than samples for Hessen × 1950s.
- **Name positions differ between sources:** Köln (2019 onwards) and Bonn count first given names only;
  Köln 2010–2018 and München count all given names of a child (first, second, third, ...).
- **Small counts in München:** for privacy, München publishes "4 oder weniger" (2025: "5 oder weniger")
  instead of small counts. These names are kept with a count of 2.
- **Cleaning:** broken encodings are repaired where possible (e.g. "AyÅŸe" → "Ayşe" in the Köln files);
  only records that cannot be repaired are removed (placeholders, lost characters). Names are not filtered
  by origin. Names whose total count over all sources and years is below a frequency threshold are
  dropped to remove typos and one-off spellings. Leading nobility particles (von, zu, van, de, ...) are
  removed from surnames.
- **Village and place names:** GeoNames lists all populated places, so the "village" data are village and
  place names: villages, hamlets, small towns and some city districts. The places in the city states Berlin,
  Hamburg and Bremen (503 places, mostly city districts such as Charlottenburg) are removed, so the village
  model has 13 states. Sections of cities in the other states (about 4,500 places with the GeoNames feature
  code PPLX) are still included. Bayern has by far the most names (24%): besides its size, this is partly
  because GeoNames lists many small hamlets there, often with short, repeated names like "Ried", "Moos" or
  "Au". Repeated names are counted once per state, but this still raises Bayern's share, including its prior
  in the reverse inference.
- **Prior of the reverse inference:** the surname prior is today's population of the Bundesländer
  (Destatis, 2024). Most people in the Wikidata data were born in 1900–1989 (61%; 35% before 1900), when the
  population shares of the states were different, and Wikidata's state distribution differs from the
  population as well (e.g. Sachsen has 8.9% of the people in the data but 4.8% of today's population). On the
  held-out people, the probabilities are therefore less well calibrated with the population prior than with
  the state shares of the training data (expected calibration error 0.068 vs 0.019).

## Results (work in progress)

**Reverse inference** (test split: names never seen in training; 95% bootstrap intervals over names). The
baseline always predicts the most frequent class of the training data; the oracle predicts each name's most
frequent class in the test split itself, the best possible from the name alone.

| Question | Metric | Baseline | Model | Oracle |
|---|---|---|---|---|
| Village → Bundesland | top-1 | 26.0% (Bayern) | **41.5%** (40.3–42.8) | 100% |
| Village → Bundesland | top-3 | 51.7% | **70.8%** (69.7–72.0) | 100% |
| Surname → Bundesland | top-1 | 15.3% (Nordrhein-Westfalen) | 16.4% (15.8–17.0) | 47.2% |
| First name → period | balanced accuracy | 7.1% | **11.5%** (10.6–12.5) | 24.7% |

- **Villages:** a prediction counts as correct if a place with that name exists in the predicted state (the
  oracle is 100% by this definition). The probabilities are well calibrated (expected calibration error
  0.011). Large states dominate the top prediction: Bayern is predicted for 41% of the names, while small
  states such as Saarland are almost never the top answer.
- **Surnames:** one unit is a (name, state) row. The model is only 1 point above the baseline and closes 3%
  of the gap to the oracle, so the surname model carries almost no regional signal. The website does not show
  a surname → Bundesland estimate.
- **First names → period:** balanced accuracy is the mean recall over the 14 periods (a constant guess gets
  1/14). The model cannot tell the 2010s from the 2020s, which both come from the same city registers.
- **Why some states are hard:** recall per state follows the number of village names (Spearman 0.90 over the
  13 states), and 58% of the errors go to a neighboring state (35% expected by chance), because naming regions
  cross state borders (e.g. names ending in -eiler: 14.2% of the names in Saarland, 4.7% in Baden-Württemberg,
  4.4% in Rheinland-Pfalz). On the website the bars show the posterior; the single answer ("Am typischsten für")
  is the state with the highest ratio P(name | state) / P(name), which finds small states more often (balanced
  accuracy 28.7% vs 24.8%) at the cost of top-1 (34.9% vs 41.5%).
- **A classifier is better at this:** a logistic regression on character 1–4-grams, trained only to tell the
  states apart, reaches 51.4% top-1 on the same test names but finds the same states hard (Spearman 0.97 between
  the per-state recalls). The generative model spends most of its capacity on the names themselves; its
  purpose here is generating names, and the reverse direction is a by-product.

**Human evaluation of new village names.** 50 random generated village names that occur nowhere in the
data (temperature 1) were rated as plausible or not by a single rater (the author), with 5 hidden real
village names as controls. 36 of the 50 generated names (72%, standard error 6 points) and 4 of the 5 real
names were rated plausible. At temperature 1, 10.5% of the generated village names are real names from the
data, so about 75% of all generated village names are plausible (0.105 + 0.895 × 0.72).

## Quickstart / reproduce

**A) Reproduce all results from the data snapshot** (the processed data is in the repository, see
[data/DATA.md](data/DATA.md)):

```bash
git clone https://github.com/FurkanSamli/deutsche-namen.git
cd deutsche-namen
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the tests, trains the bigram baselines and the MLPs (block size, settings, model size,
3 seeds), evaluates the chosen models once on the test split, and runs the evaluation scripts. It takes
about 40 minutes on a laptop CPU (36 min measured on an Apple M3; no GPU needed; keep the computer awake,
e.g. `caffeinate -i python run_all.py` on macOS). Tables are written to `results/`, models to
`checkpoints/`. The results should be identical to the numbers in this README with the package versions
in `requirements.txt`: a fresh clone in a new Python 3.12 virtual environment (macOS, arm64) reproduced
every file in `results/` byte for byte. Other hardware may differ in the last digits.

**B) Start from freshly downloaded data:**

```bash
python run_all.py --refresh-data
```

This downloads Wikidata (via QLever), the city statistics and GeoNames again and rebuilds
`data/processed/` before training. The sources are live databases, so current data can give slightly
different results.

Every step is a script that can also be run on its own, from the project root, in this order:

```bash
python scripts/fetch_wikidata.py && python scripts/fetch_cities.py && python scripts/fetch_geonames.py
python scripts/clean_cities.py && python scripts/clean_geonames.py && python scripts/clean_wikidata.py
python scripts/build_datasets.py && python scripts/stats.py
python -m pytest
python -m experiments.train_bigram && python -m experiments.train_mlp
python -m experiments.train_bigram --test && python -m experiments.train_mlp --test   # test split, once
python -m experiments.eval_samples && python -m experiments.eval_detail && python -m experiments.eval_reverse
python -m experiments.eval_states && python -m experiments.learning_curve && python -m experiments.inside
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # notebooks read results/
```

Tests (split by name, encoding, likelihood used for reverse inference): `python -m pytest`.

Notebooks (they only read `results/`): [01 data](notebooks/01_data.ipynb), [02 models](notebooks/02_models.ipynb), [03 samples and quality](notebooks/03_samples_quality.ipynb), [04 reverse inference and inside the model](notebooks/04_reverse_and_inside.ipynb).

## License

Source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Free for personal, educational and research use;
commercial use requires permission. Data: see [data/DATA.md](data/DATA.md).
