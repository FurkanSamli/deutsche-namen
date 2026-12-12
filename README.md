# Deutsche Namen

I trained small neural networks that write first names, surnames and village names the way they occur in
Germany, letter by letter. You can choose a gender, a birth decade and a Bundesland (federal state). The
same models also work in reverse: type a place name and they estimate which Bundesland it fits.

**Live demo:** https://furkansamli.github.io/deutsche-namen-site/ (runs in the browser, nothing is sent
anywhere)

![Share of place names with a regional ending: real names in the typical state, generated names for that state, real names in all other states](figures/regional_endings.png)

*Place names have regional endings (-ing in Bayern, -itz in Sachsen, -ow in Mecklenburg-Vorpommern). The
generated names (orange) keep this pattern, but weaker than the real ones (blue).*

> The models reflect the distribution of names in the data; they say nothing about who is German or where a
> name originally comes from.

**Full method and all results:** [docs/DETAILS.md](docs/DETAILS.md)

## How it works

The models follow Andrej Karpathy's *makemore* (part 2): one small network per task (first names, surnames,
place names). To predict the next character, a model looks at the last 5 characters and at the chosen
conditions. Each character and each condition is turned into a short list of learned numbers (an
*embedding*), and these go through one hidden layer of 512 units. The output is a probability for every
possible next character. To generate a name, the model draws a character, appends it and repeats until it
draws the end sign. Generated names with broken separators (a leading, trailing or double `-`, `'` or space) or
hitting the length cap are rejected and redrawn (at most about 0.1% at temperature 1, 0.1–0.3% at 1.2); the
likelihoods and "Woher?" are unaffected. Training makes the real names as likely as possible: it minimizes the *negative
log-likelihood* (NLL), the average surprise per character, measured in *nats* (lower is better). The reverse
direction needs no extra model, only Bayes' rule:

$$P(\text{state} \mid \text{name}) \propto P(\text{name} \mid \text{state}) \cdot P(\text{state})$$

## Data

| Source | What I used | License |
|---|---|---|
| [Wikidata](https://www.wikidata.org) | people born in Germany: first name, surname, birth year, gender, Bundesland | CC0 |
| Newborn statistics of [München](https://opendata.muenchen.de/dataset/vornamen-von-neugeborenen), [Köln](https://ckan.open.nrw.de/dataset/vornamen-2019-2022-k), [Bonn](https://opendata.bonn.de) | first names of babies, 2010–2025, with counts | dl-de/by-2-0, dl-de/zero-2-0, CC0 |
| [GeoNames](https://www.geonames.org) | populated places with their Bundesland | CC BY 4.0 |
| [Destatis](https://www.destatis.de) | population per Bundesland (prior of the reverse direction) | © Statistisches Bundesamt |

Sources, download dates, checksums and licenses: [data/DATA.md](data/DATA.md). Three things to keep in mind:

- Wikidata only has people notable enough for an entry: about 80% men, mostly older birth years.
- First names of the 2010s and 2020s come almost only from three cities (München, Köln, Bonn). For other
  states in these decades the model extrapolates.
- GeoNames lists all populated places, from hamlets to large cities, and some city districts, not only villages. Berlin, Hamburg and Bremen
  are left out of the place names (their places are mostly city districts).

## Results

The likelihoods and the "Woher?" accuracies are measured on *test* names that the models never saw during
training or model selection; the other numbers describe generated samples. The baseline is an *interpolated bigram*: a table of how often each character follows each other character, per
condition, mixed with the same table over all conditions.

| Test NLL (nats per character, lower is better) | First names | Surnames | Place names |
|---|---|---|---|
| Bigram baseline | 2.505 | 2.482 | 2.368 |
| My model | **2.152** | **2.015** | **1.630** |

- **New names:** at temperature 1 (the model's own probabilities; lower temperatures give more common
  names), 42.5% of the generated first names, 58.6% of the surnames and 87.2% of the place names are new.
  The rest are real names from the data.
- **Realism:** a classifier that sees character pieces (1–3 letters) and the name length tries to tell real
  from generated names. Its AUC is 0.5 if it cannot tell them apart and 1 if it always can. For place names at
  temperature 1 it is 0.54 (close to 0.5, but measurably above it; bigram names: 0.95). At temperatures 0.8
  and 1.2 it rises to 0.63, and first names (0.66) and surnames (0.62) are easier to tell apart.
- **"Woher?" (place name → Bundesland):** the right state is the first answer for 44.6% of unseen place
  names; always answering Bayern gives 26.2%. The right state is among the top 3 for 71.9%.

## What doesn't work

- **Surname → Bundesland:** knowing the state does not make surnames more likely (test NLL 2.015 with the
  state, 2.013 without). In reverse the model is right for 16.7% of surnames, hardly better than always
  answering Nordrhein-Westfalen (15.3%). The demo does not offer this.
- **First name → decade:** on plain accuracy the model (19.3%) is worse than always answering "2010er"
  (31.5%), because most test names are from the city registers of the 2010s and 2020s. Only the balanced
  accuracy (11.9% vs 7.1%), which counts every decade equally, is better. The demo does not offer this either.

## Limitations

- The data biases above (Wikidata people, three cities for recent years) go straight into the models.
- The model weakens regional endings, most of all in small states: *-weiler* ends 14.2% of the Saarland
  place names, but only 3.2% of the names generated for Saarland.
- The human evaluation is small: one rater (me), 50 generated place names, an earlier model version.
- The test split was used twice: once for v1.1 and again after a data bug fix in v1.2 (same settings).
- The realism test is simple (a linear classifier on character pieces); a stronger classifier might find
  more differences.

## Reproduce

```bash
git clone https://github.com/FurkanSamli/deutsche-namen.git
cd deutsche-namen
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py    # tests, training, evaluation, website models, notebooks (about 40 min on a laptop CPU)
```

The processed data is in the repository; `python run_all.py --refresh-data` downloads the sources again.
The step-by-step commands and the notebooks are in [docs/DETAILS.md](docs/DETAILS.md#quickstart--reproduce).

## Future work

- **Larger models:** a GRU or a small Transformer instead of the fixed 5-character window.
- **Block size for first names with 3 seeds:** on the v1.2 data a single-seed comparison prefers 8 over 5
  characters (val NLL 2.3013 vs 2.3163, measured in the first selection step with 256 units and the default
  weight decay, not with the final model), about one seed standard deviation (0.011 at 256 units); a 3-seed
  comparison would settle it.
- **A blind human evaluation** with several raters and the final models.
- **More training data for place names,** marked as extra data, from other GeoNames place types and from
  Austria and Switzerland.

More ideas: [docs/DETAILS.md](docs/DETAILS.md#future-work).

## License

Source-available under [PolyForm Noncommercial 1.0.0](LICENSE): free for personal, educational and research
use; commercial use needs permission. The data keep their own licenses ([data/DATA.md](data/DATA.md)).
