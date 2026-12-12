# Deutsche Namen – full method and all results

This is the long version of the [README](../README.md): every method detail, result and check. All numbers are
from model version v1.2 (see [Changes in v1.2](#changes-in-v12)), unless marked otherwise (the human
evaluation used an earlier version).

Character-level generative models in the style of Andrej Karpathy's *makemore* that generate first names,
surnames and village names seen in Germany, conditioned on gender, birth decade and Bundesland. Many generated
names are new; many others are real names from the data (about half of the first names at temperature 1, see
Novelty). With Bayes' rule the same models also work in reverse: "Which Bundesland is this place name typical
for?" works well; "Which decade does this first name fit?" beats a constant guess only on balanced accuracy
(see Reverse inference).

A live demo runs at https://furkansamli.github.io/deutsche-namen-site/

> The models reflect the distribution of names in the data below; they say nothing about who is
> German or where a name originally comes from.

**In short** (likelihood and accuracy numbers are on held-out test names that the models never saw during
training or model selection):

- A conditional MLP with 65k–97k parameters beats the best bigram baseline by 0.35–0.74 nats per character
  on all three tasks.
- At temperature 1 a classifier can hardly tell generated village names from real ones (AUC 0.54, where 0.5
  means indistinguishable; 0.63 at temperatures 0.8 and 1.2; bigram: 0.95), and 87% of the generated village
  names are new.
- The village model learns regional naming patterns (*-ing* in Bayern, *-itz* in Sachsen, *-ow* in
  Mecklenburg-Vorpommern). In reverse, it ranks the right Bundesland first for 44.6% of unseen place names
  (always answering Bayern gets 26.2%), with well-calibrated probabilities.
- The model never sees a map, yet its learned state representations place bordering states closer together
  than other pairs (permutation test, p = 0.0001).
- Some results are negative: surnames carry almost no regional signal in this data (the state condition
  does not improve the likelihood, and in reverse the model is only 1.4 points above always answering NRW), and the model weakens the typical endings of small states such as
  Saarland.

![Share of place names with a regional ending: real names in the typical state, generated names for that state, real names in all other states](../figures/regional_endings.png)

*Regional endings of place names: the generated names (orange) keep the regional pattern of the real names
(blue vs gray), but weaker; details in [Regional endings](#regional-endings).*

A browser demo (the same models in plain JavaScript, see [web/README.md](../web/README.md)) runs at the link above. The
demo uses the chosen models retrained on all data (train + validation + test, same settings and number of
steps), so that common names of the held-out splits (Friedrich, Hermann, Müller) are included; all numbers
in this file and in the README come from the held-out evaluation models.

## Data

| Source | Content | License |
|---|---|---|
| [Wikidata](https://www.wikidata.org) (queried via the [QLever](https://qlever.dev) SPARQL endpoint) | People born in Germany: given name, family name, birth year, gender, Bundesland of the birthplace | CC0 |
| [Statistisches Amt München](https://opendata.muenchen.de/dataset/vornamen-von-neugeborenen) | First names of newborns in München, 2013–2025, with counts | [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0) |
| [Standesamt Stadt Köln](https://ckan.open.nrw.de/dataset/vornamen-2019-2022-k) (via open.nrw) | First names of newborns in Köln, 2010–2023, with counts | [dl-de/zero-2-0](https://www.govdata.de/dl-de/zero-2-0) |
| [Bundesstadt Bonn](https://opendata.bonn.de) (via open.nrw) | First names of newborns in Bonn, 2021–2025, with counts | CC0 |
| [GeoNames](https://www.geonames.org) | Populated places in Germany with their Bundesland | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Statistisches Bundesamt (Destatis)](https://www.destatis.de/DE/Themen/Laender-Regionen/Regionales/Gemeindeverzeichnis/Administrativ/02-bundeslaender.html) | Population of the 16 Bundesländer on 31.12.2024 (based on Zensus 2022), the prior of the reverse inference ([`data/population.csv`](../data/population.csv)) | Reproduction permitted with source attribution: © Statistisches Bundesamt (Destatis), 2025 |

- **Size:**
  - First names: 303,222 rows (name × gender × period × Bundesland × source) with 14,112 distinct names,
    covering 319,389 people from Wikidata and 472,865 newborns from the city registers.
  - Surnames: 134,912 rows with 63,052 distinct names (322,323 people, Wikidata only).
  - Place names: 68,366 (name, Bundesland) pairs with 61,497 distinct names.
  - The processed snapshot is in the repository; [data/DATA.md](../data/DATA.md) lists download dates,
    checksums and licenses.
- **Conditions:**
  - First names: gender × period × 16 Bundesländer. The periods are "vor 1900" and then the decades
    1900er–2020er.
  - Surnames: the 16 Bundesländer.
  - Place names: 13 Bundesländer, without the city states (see Limitations).
- **Split by name:** a hash of the lowercased name puts every name into train, validation or test
  (80/10/10). A name that occurs in several states or periods is therefore in one split only, and no test
  name is ever seen in training.
- **Weights:** a first-name or surname row counts with its number of people. The city registers count every
  newborn, while Wikidata has a few thousand people per decade. Without weights, München, Köln and Bonn would
  dominate the training data, so each city period is scaled down to the size of an average Wikidata decade of
  the 1900s–1990s (2010s × 0.069, 2020s × 0.116).
- **Cleaning:**
  - Broken encodings are repaired where possible (e.g. "AyÅŸe" → "Ayşe" and "í–mer" → "Ömer" in the Köln
    files). Only records that cannot be repaired are removed (placeholders such as "+" or "ohne", lost
    characters).
  - Names are not filtered by origin.
  - First names with a total count below 3 over all sources and years are dropped (typos, one-off
    spellings).
  - Leading nobility particles (von, zu, van, de, ...) are removed from surnames.
  - Place names with three or more words, digits or brackets are dropped.

## Method

**Models** (one per task):

- *Bigram baselines* ([`src/bigram.py`](../src/bigram.py)): counts of character pairs in three variants:
  - unconditional;
  - per condition cell, with add-k smoothing;
  - an interpolation $\lambda \cdot P_\text{cell} + (1 - \lambda) \cdot P_\text{unconditional}$.

  $k$ and $\lambda$ are chosen on the validation split.
- *Conditional MLP* ([`src/mlp.py`](../src/mlp.py), after Bengio et al. 2003 and makemore part 2):
  - The inputs are the previous 5 characters (a 16-dimensional embedding each) and an 8-dimensional
    embedding per condition. They are concatenated and fed into 512 tanh units, followed by a softmax over
    the next character.
  - There is no BatchNorm, so the forward pass is easy to reimplement in JavaScript.
  - The last layer is scaled by 0.1 at initialization, so the initial loss is close to $\ln V$ ($V$ = vocabulary size).

**Training** ([`experiments/train_mlp.py`](../experiments/train_mlp.py)):

- AdamW, learning rate 1e-3, batch size 64. Batches are drawn in proportion to the row weights.
- The validation NLL is checked every 1,000 steps. After 5 checks without improvement the learning rate is
  divided by 10. Training stops at the second such plateau, and the best weights are restored. There is also a
  cap of 100,000 steps; two small village models of the size comparison (64 units, seed 42; 128 units, seed
  44) stopped at the cap, not at a plateau. Both are far worse than the chosen size, so the choice is not
  affected.
- Sampling: a generated string with a broken separator (a "-", "'" or space at the start or end, or two in a
  row) or without an end within 50 characters is rejected and drawn again (at most about 0.1% of the samples at
  temperature 1 and 0.1–0.3% at 1.2). This only affects generated names; the likelihoods and "Woher?" are unaffected.
- Training runs on the CPU, with fixed seeds and deterministic algorithms.

**Model selection** uses the validation split only. The main metric is the *unweighted* NLL per character,
which counts every (name, conditions) row once; with weights, a handful of very common names would decide the
result. The steps:

1. Context length 3, 5 or 8 → 5.
2. Regularization:
   - first names: weight decay 0.01, 0.1 or 0.3 → 0.1;
   - place names: batches with every state equally often, or larger condition embeddings → neither was
     better (here the metric is the validation NLL averaged over states, `val_state_mean`).
3. Hidden size 64, 128, 256 or 512, with 3 seeds each. The rule: take the smallest size within one seed
   standard deviation of the best → 512 for all tasks.

A more complex option is chosen only if it is better by more than 0.005 nats, about the typical seed noise
(median standard deviation over 3 seeds, v1.1: 0.0045 with ddof=0, 0.0055 with ddof=1; v1.2: 0.0034 and
0.0042). First names are noisier (v1.1: 0.008–0.017; v1.2: 0.004–0.013), so the single-seed choices of steps 1 and 2 are less certain there.

In v1.2 the settings were kept fixed at these v1.1 choices (see [Changes in v1.2](#changes-in-v12)). The test
split was used once at the end of v1.1 and a second time for the v1.2 rerun.

**Reverse inference** ([`src/reverse.py`](../src/reverse.py)) uses Bayes' rule,
$P(c \mid \text{name}) \propto P(\text{name} \mid c) \cdot P(c)$. The likelihood comes from the generative model itself; there is no
separate classifier.

- **Place name → Bundesland:** the prior is each state's share of the training place names.
- **Surname → Bundesland:** the prior is each state's share of the population (Destatis 2024).
- **First name → period:** the prior is uniform over the 14 periods; gender (0.5/0.5) and state (population
  share among the states with at least 50 examples in that gender and period) are summed out.
- No Bundesland is estimated from first names: it would mostly reflect where the data come from (München,
  Köln, Bonn). Origin or nationality is never estimated.

## Results

### Likelihood

Test split, unweighted NLL in nats per character (lower is better):

| Model | First names | Surnames | Place names |
|---|---|---|---|
| Bigram, unconditional | 2.639 | 2.488 | 2.437 |
| Bigram, per condition cell | 2.633 | 2.490 | 2.369 |
| Bigram, interpolated | 2.505 | 2.482 | 2.368 |
| MLP without conditions | 2.293 | 2.013 | 1.678 |
| **MLP with conditions** | **2.152** | 2.015 | **1.630** |

On the validation split (mean of 3 seeds), the conditions improve the MLP by:

- 0.120 nats for first names;
- 0.047 nats for place names;
- not at all for surnames: the model without the state is 0.001 nats better, well within the seed noise.
  (In v1.1 the state gained 0.007 nats; that small gain did not survive the v1.2 data fix.)

### Do the generated names look real?

**Realism test:** a logistic regression on character 1–3-grams and the name length tries to tell real
test names from generated names of the same conditions (5-fold cross-validation grouped by name; distinct
names). An AUC of 0.5 means it cannot tell them apart.

| AUC (temperature 1) | First names | Surnames | Place names |
|---|---|---|---|
| Bigram | 0.79 | 0.91 | 0.95 |
| MLP | 0.66 | 0.62 | **0.54** |
| Control: real vs real | 0.50 | 0.50 | 0.51 |

The MLP's AUC depends on the temperature: for place names it is 0.63 at both 0.8 and 1.2, so the
names look most real at temperature 1.

**Novelty:** about 7,000 samples per task at temperature 1, equally many per condition cell:

| | First names | Surnames | Place names |
|---|---|---|---|
| a name from the training data | 55.7% | 37.5% | 10.8% |
| a real name that occurs only in validation or test | 1.8% | 3.8% | 2.0% |
| new (in no split) | 42.5% | 58.6% | 87.2% |

Known names come from the training split much more often than the 4:1 ratio of names in the data would
suggest: 31:1 for first names, 10:1 for surnames, 5:1 for place names. So the first-name model partly
reproduces names it has seen, which is expected for a vocabulary of a few thousand common names.

**Examples:** new names at temperature 1, not selected by hand. The place names are the first five new names
per state; some are clearly odd (*Zolpertsaffellauchsthüfelt*).

| Bundesland | Generated place names |
|---|---|
| Baden-Württemberg | Schnikbroden, Sosstettenschwärk, Kaxer, Untergen, Repperoassen |
| Bayern | Hofreusen, Stafelsbach, Hotterschliez, Bornwald, Holzraben |
| Brandenburg | Rübelkenheifeld, Gäbret, Wiesenschendorf, Kehlenitz, Rübseckl |
| Hessen | Burgstein, Berchen, Haver, Hausen-Naswald, Grath |
| Mecklenburg-Vorpommern | Frostin, Löhstadl, Sülmershagen, Seitz, Jägerachendorf |
| Niedersachsen | Hadebrog, Untermühler Heide, Bergshörnbach, Lummerfeld, Brorgen-Süd-Ewessade |
| Nordrhein-Westfalen | Robbau, Bürriem, Nienha, Ulriephof, Buthöckenstedt |
| Rheinland-Pfalz | Theidelchenbach, Oberah, Peroldermunster-Hauswahl, Bachteich, Hüttostergershof |
| Saarland | Gutalle, Einenburg, Petersalz, Beis, Zolpertsaffellauchsthüfelt |
| Sachsen | Schmutzkruppen, Köblsdörftauchdorf, Nordkrundorf, Meinsoßtal, Etenau |
| Sachsen-Anhalt | Diesenau, Moldenslietenberg, Oberklüge, Glötzfeld, Dammundewitz |
| Schleswig-Holstein | Ganzenbergerholz, Fahlinden, Lummsdorf, Ramsorfeld, Voplstedthal |
| Thüringen | Esenthal, Riedertham, Lörndorf, Jehrstetten, Zausjoslitz |

New first names and surnames are the first ten of a random sample:

- First names: Urola (f, 1920er, Nordrhein-Westfalen), Marnaret (f, 1970er, Bremen), Cerwin (m, vor 1900,
  Bayern), Seland (m, vor 1900, Bremen), Exenyrich (m, vor 1900, Saarland), Ergeng (m, 1930er, Berlin),
  Fedelhin (m, 1980er, Rheinland-Pfalz), Klander (f, 1980er, Hamburg), Belly (f, 2000er, Bayern), Chansy (m,
  1970er, Niedersachsen).
- Surnames: Joebeling (Bremen), Pipk (Baden-Württemberg), Lembach (Hessen), Ollmier (Hamburg), Sturhardt
  (Sachsen), Schappatens (Mecklenburg-Vorpommern), Mlein (Nordrhein-Westfalen), Bogk (Berlin), Amben
  (Niedersachsen), Langs (Bremen).

### Regional endings

See the chart at the top. Every regional ending is more common in its own state than in the rest, both in the data and in the
generated names (in the generated names only about 2× for *-hausen* and *-stedt*). For example, *-ing* ends 9.4% of the training place names in Bayern, 0.3% elsewhere, and
8.2% of the names generated for Bayern; *-dorf* is the control and is common everywhere.

However, the model pulls the shares towards the national average, most strongly for small states:

- *-weiler* ends 14.2% of the Saarland names but only 3.2% of the names generated for Saarland.
- Saarland has 0.8% of all place names, so the one shared network gets few training updates for it.
- Batches with every state equally often raised *-weiler* to 11.3%, but did not improve the validation
  likelihood: Saarland's train NLL fell from 1.50 to 1.16 and its val NLL from 1.55 to 1.51, but the val NLL averaged
  over states got worse (1.660 → 1.671, 256-unit models) and Bayern became worse. So the default model stayed.

### Other checks

- **No leakage of modern names into old decades (checked for Bayern, where the München data is):** 5,000
  samples per cell at temperature 1. The share of names that occur only in the 2010–2025 city registers is:
  - 1.8% for Bayern × 1950s;
  - 1.9% for Hessen × 1950s (no city data, so this is the baseline);
  - 8.6% for Bayern × 2020s.

  NRW (Köln and Bonn) was not tested.
- **Gender:** among generated female first names that exist in the data, 3.7% occur there only as male names
  (e.g. Pete, Karsten); 0.9% go the other way.
- **Weakest periods:** the 2010s and 2020s have a test NLL of 2.52 and 2.47, vs 1.85–1.98 for every other
  period. This is partly the cost of down-weighting the city data, and partly because the registers list
  many rare names; the bigram is also worst there.
- **More data would help:** with 25%, 50%, 75% and 100% of the training names, the validation NLL of the
  first-name model is 2.52, 2.32, 2.19 and 2.14 (surnames 2.13 → 2.00, place names 1.72 → 1.63).
- **Human evaluation (earlier model version):**
  - Setup: 50 random new place names at temperature 1, each rated plausible or not by a single rater (the
    author), with 5 hidden real village names as controls.
  - Result: 36 of the 50 generated names (72%, standard error 6 points) and 4 of the 5 real names were rated
    plausible.
  - This used an earlier version of the village model (before the places of Berlin, Hamburg and Bremen were
    removed and before the final model settings) and was not repeated for the final model.

### Reverse inference

Test split; 95% bootstrap intervals over names. The baseline always predicts the most frequent class. The
*majority oracle* predicts each name's most frequent class in the test split itself: the best possible top-1
accuracy from the name alone. For balanced accuracy it is only a reference point, not an upper bound.

| Question | Metric | Baseline | Model | Majority oracle |
|---|---|---|---|---|
| Place name → Bundesland | top-1 | 26.2% (always Bayern) | **44.6%** (43.4–45.9) | 100% |
| Place name → Bundesland | top-3 | 51.9% | **71.9%** (70.7–73.0) | 100% |
| Surname → Bundesland | top-1 | 15.3% (always Nordrhein-Westfalen) | 16.7% (16.1–17.3) | 47.2% |
| First name → period | balanced accuracy | 7.1% | **11.9%** (11.0–12.8) | 24.7% |

![Posterior over the Bundesländer for four validation place names; the true state is orange](../figures/reverse_examples.png)

- **Place names:**
  - A prediction counts as correct if a place with that name exists in the predicted state; this is why the
    oracle is 100%.
  - The probabilities are well calibrated (expected calibration error 0.015 on names that exist in one
    state only).
  - The prior favors large states: Bayern is the top answer for 39% of the names, Saarland for none.
  - Next to the most likely state, the demo names the state $s$ with the highest ratio $P(s \mid \text{name}) / P(s)$,
    i.e. the state the name is most typical for. This lowers top-1 to 37.0% but raises the balanced
    accuracy from 27.5% to 31.0%, and Saarland's recall from 0% to 29%. The bars still show the full
    posterior.
  - The last example, *Kleinottweiler*, is a miss caused by the weakened *-weiler* ending (see above).
- **Why some states are hard:**
  - Recall per state follows the number of training names (Spearman 0.96 over the 13 states).
  - 59% of the errors go to a neighboring state (36% expected by chance), because naming regions cross
    state borders. For example, *-weiler* ends 14.2% of the names in Saarland, 4.7% in Baden-Württemberg and
    4.4% in Rheinland-Pfalz.
- **A classifier is better at this task:**
  - A logistic regression on character 1–4-grams, trained only to tell the states apart, reaches 51.4% top-1
    (balanced 39.1%) and is better in 12 of 13 states.
  - It finds the same states hard: Spearman 0.98 between the per-state recalls of the two models.
  - The generative model spends its capacity on producing names; the reverse direction is a by-product.
- **Surnames:**
  - The model is only 1.4 points above the baseline (interval of the difference: 0.9–1.8) and closes 4% of
    the gap to the majority oracle.
  - Together with the likelihood (the state condition does not help), the surname model carries no
    usable regional signal, and the demo shows no surname → Bundesland estimate.
- **First names → period:**
  - Balanced accuracy is the mean recall over the 14 periods; a constant guess gets $1/14$.
  - Plain accuracy (19.3%) is below always answering "2010er" (31.5%): 59% of the test rows are from the
    2010s or 2020s, but the prior is uniform by design. Top-3 and "within one period" are also below the
    constant guess; only the balanced accuracy is better.
  - The 2010s and 2020s cannot be told apart (both come from the same city registers).
  - Because of this, the demo does not offer a decade estimate.

![The learned state representations, projected to two dimensions; lines connect bordering states](../figures/state_map.png)

**A map the model learned by itself:**

- Method: for every state, take what it adds to the input of the hidden layer (the state embedding times
  its weights), and project these vectors to two dimensions with PCA (72% of the variance).
- Result: bordering states are closer together than other pairs (mean distance 10.5 vs 16.0 in the full
  space). None of 10,000 random relabelings of the states put the bordering pairs as close (p = 0.0001).
- The model saw only place names and state labels, never coordinates: neighbors share naming patterns.

## Limitations

- **Wikidata notability bias:** Wikidata contains people notable enough to have an entry, so the data is
  skewed towards men (about 80%) and older birth years.
- **Recent years come from three cities only:** the newborn statistics are from München, Köln and Bonn.
  - These large cities do not represent Bayern or NRW as a whole, even though their names carry those
    states' labels.
  - For the 2010s and 2020s there is almost no data for any other place (a few dozen Wikidata people). For these combinations the model
    mixes what it learned about the state (from earlier decades) with what it learned about the decade (from
    the three cities): an extrapolation, not observed data.
- **Name positions differ between sources:** Köln (2019 onwards) and Bonn count first given names only;
  Köln 2010–2018 and München count all given names of a child.
- **Small counts in München:** for privacy, München publishes "4 oder weniger" (2025: "5 oder weniger")
  instead of small counts. These names are kept with a count of 2.
- **Place names are not only villages:**
  - GeoNames lists all populated places: villages, hamlets, towns, large cities (München, Köln) and some city districts.
  - The places in Berlin, Hamburg and Bremen (503, mostly city districts such as Charlottenburg) are
    removed.
  - Sections of cities in the other states (GeoNames feature code PPLX, about 4,500 in the raw data) are
    still included.
  - Bayern has 24.5% of the names, partly because GeoNames lists many small hamlets there. Each name counts
    once per state, but this still raises Bayern's share and its prior.
- **Surname prior:** the prior is today's population, but most people in the data were born in 1900–1989
  (61%; 35% before 1900), and Wikidata's state distribution differs from the population. For example,
  Sachsen has 8.9% of the people in the data but 4.8% of today's population. On held-out people the
  probabilities are therefore less well calibrated with the population prior than with the training shares
  (expected calibration error 0.065 vs about 0.02).
- **Weighted metrics are noisy:** the ten most common first names make up 57.7% of the test weight. The
  weighted NLL therefore depends on a few names, and all selections and headline numbers use the unweighted
  NLL.
- **Small states:** the regional endings of small states are weakened (see Regional endings).
- **Human evaluation:** single rater, 50 names, earlier model version.
- **Reproducibility:** the v1.1 results were reproduced byte for byte on macOS (arm64); this was not repeated
  for v1.2. Other hardware may differ in the last digits.

## Future work

Not tried in this project:

- **Larger models:** a GRU or a small Transformer (both in Karpathy's makemore repository) instead of the
  fixed 5-character context.
- **A wider parameter sweep, including hidden sizes above 512:** the validation NLL was still falling at
  512.
- **A blind human evaluation:** several raters, generated and real names mixed, with the final models.
- **A stronger realism test:** e.g. a neural classifier instead of n-gram features.
- **Regional surname data:** a source with surname frequencies per region instead of Wikidata birthplaces.
- **A discriminative model for the reverse direction:** the logistic regression check is already better
  than the generative model.
- **Filtering city districts (PPLX) out of the place names.**
- **Block size for first names with 3 seeds:** on the v1.2 data a single-seed comparison prefers 8 over 5
  characters (val NLL 2.3013 vs 2.3163, measured in the first selection step with 256 units and the default
  weight decay, not with the final model), about 1.4 seed standard deviations (0.0106 at 256 units); a 3-seed
  comparison would settle it.
- **Extra training data for place names, marked as such:** add other GeoNames place types, Austrian/Swiss
  place names and selected German words to the training split only, each row with a source label (real
  German village vs. extra data) that the model gets as an additional condition embedding. The model can
  learn general word structure from the extra data, while sampling always uses the label "real village";
  validation and test stay real villages only. Accept it only if the validation NLL improves beyond the
  seed noise and the C2ST and the name-structure distribution do not get worse.

## Quickstart / reproduce

**A) Reproduce all results from the data snapshot** (the processed data is in the repository, see
[data/DATA.md](../data/DATA.md)):

```bash
git clone https://github.com/FurkanSamli/deutsche-namen.git
cd deutsche-namen
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` performs these steps in order:

1. runs the tests;
2. trains the bigram baselines and the MLPs (block size, settings, model size, 3 seeds);
3. evaluates the chosen models on the test split;
4. runs the evaluation scripts;
5. retrains the chosen models on all data for the website and checks the JavaScript version against PyTorch;
6. re-executes the notebooks.

- **Time:** about 40 minutes on a laptop CPU (41 min measured on an Apple M3 for v1.2). No GPU is needed. Keep the
  computer awake, e.g. `caffeinate -i python run_all.py` on macOS.
- **Outputs:** tables go to `results/`, models to `checkpoints/`, website models to `web/models/`, README
  charts to `figures/`.
- **Expected match:** with the package versions in `requirements.txt` the results should be identical to the
  numbers in this file. For v1.1, a fresh clone in a new Python 3.12 virtual environment (macOS, arm64)
  reproduced every file in `results/` byte for byte; this was not repeated for v1.2. Other hardware may differ in the last digits.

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
python -m experiments.train_bigram --test && python -m experiments.train_mlp --test   # test split
python -m experiments.eval_samples && python -m experiments.eval_detail && python -m experiments.eval_reverse
python -m experiments.eval_states && python -m experiments.learning_curve && python -m experiments.inside
python -m experiments.export_web && node web/check.js   # website models (all data), JavaScript = Python
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb   # notebooks read results/
```

## Repository layout

```
data/processed/      data snapshot (first_names.csv, surnames.csv, villages.csv), see data/DATA.md
data/population.csv  population of the Bundesländer (Destatis), prior of the reverse inference
scripts/             download, cleaning and dataset building
src/                 dataset encoding, bigram, MLP, reverse inference
experiments/         training, model selection and evaluation scripts (write results/)
tests/               split by name, encoding, likelihood used for reverse inference (python -m pytest)
notebooks/           01 data, 02 models, 03 samples and quality, 04 reverse inference and inside the model
results/             all result tables (CSV)
figures/             the charts of the README and of this file (written by the notebooks)
web/                 the models in plain JavaScript and the website functions (see web/README.md)
tools/               check_numbers.py: every number in the README, this file and the website, with its source
docs/                this file
```

The notebooks only read `results/` and do not train anything:

- [01 data](../notebooks/01_data.ipynb)
- [02 models](../notebooks/02_models.ipynb)
- [03 samples and quality](../notebooks/03_samples_quality.ipynb)
- [04 reverse inference and inside the model](../notebooks/04_reverse_and_inside.ipynb)

## Changes in v1.2

- **Data bug fixed:** in the Köln 2010–2018 file, capital letters such as Ö, Ç, É and Ä were broken in a way
  the repair did not cover ("í–mer" for "Ömer"), so 137 rows (304 newborns) were dropped; names such as Ömer
  and Çağla were lost systematically. Also removed: the placeholders "ohne" (no first name) and "Baby" and Wikidata people
  with two different first given names.
- **Settings unchanged:** the model settings stay those chosen in v1.1. The selection rules still run on the
  new data; only one would now choose differently (first names, block size 8 instead of 5 by 0.015 nats with
  one seed, about 1.4 seed standard deviations at 256 units), see Future work.
- **Sampling:** broken generated strings are now rejected and drawn again (see Training).
- **Test set used again:** the test split was used once for v1.1 and a second time for this rerun, with the
  same settings. The new numbers measure the data fix, not a new round of tuning.

## License

Source-available under [PolyForm Noncommercial 1.0.0](../LICENSE). Free for personal, educational and research use;
commercial use requires permission. Data: see [data/DATA.md](../data/DATA.md).
