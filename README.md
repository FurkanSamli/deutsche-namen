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
- **Villages:** the city states are merged into the surrounding state for the village model
  (Berlin → Brandenburg, Bremen → Niedersachsen, Hamburg → Schleswig-Holstein). Bayern has by far the
  most village names (24%): besides its size, this is partly because GeoNames lists many small hamlets
  there, often with short, repeated names like "Ried", "Moos" or "Au". Repeated names are counted once
  per state, but this still raises Bayern's share, including its prior in the reverse inference.

## Results (work in progress)

**Human evaluation of new village names.** 50 random generated village names that occur nowhere in the
data (temperature 1) were rated as plausible or not by a single rater (the author), with 5 hidden real
village names as controls. 36 of the 50 generated names (72%, standard error 6 points) and 4 of the 5 real
names were rated plausible. At temperature 1, 10.5% of the generated village names are real names from the
data, so about 75% of all generated village names are plausible (0.105 + 0.895 × 0.72).

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_wikidata.py && python scripts/fetch_cities.py && python scripts/fetch_geonames.py
python scripts/clean_cities.py && python scripts/clean_geonames.py && python scripts/clean_wikidata.py
python scripts/build_datasets.py && python scripts/stats.py
python train_bigram.py && python train_mlp.py && python eval_samples.py
```

[`notebooks/explore.ipynb`](notebooks/explore.ipynb) walks through the processed data step by step.
