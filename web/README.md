# Website code (technical part)

The three trained models in plain JavaScript, with no server and no dependencies, plus the functions the
website will call. The design of the website is not part of this folder yet: `test.html` is a temporary
page to try the functions. The UI code should only call `api.js`, so a new design does not touch the model code.

## Files

| File | Role |
|---|---|
| `model.js` | The MLP of `src/mlp.py`: decoding the weights, forward pass, sampling, log-likelihood, Bayes posterior |
| `api.js` | The functions of the website (below): random conditions, priors, formatting |
| `models/<task>.json` | Weights (float32, base64) and vocabularies of `first_names`, `surnames`, `villages` |
| `models/meta.json` | Population shares, village shares, allowed cells, weights of the period inference |
| `models/reference.json` | Python log-likelihoods of a few names, used by `check.js` |
| `check.js` | Test: `model.js` must give the same log-likelihoods as PyTorch (`node web/check.js`) |
| `test.html` | Temporary test page: one button and a plain output per function |
| `package.json` | Only `{"type": "module"}`, so that Node runs `check.js` as an ES module |

`models/` is written by `python -m experiments.export_web` (run from the project root, after `train_mlp`).

## The website models

The evaluation models never saw the validation and test names, and because of the split by name these
include very common names (first names: Werner, Fritz in validation; Friedrich, Hermann in test; surnames:
Müller in test). The website models are therefore trained again on **train + val + test**:

- They use the chosen settings: block size 5, 512 hidden units, weight decay 0.1 for first names and 0.01
  for the other tasks.
- They use the schedule of the evaluation run: learning rate 1e-3, divided by 10 at the evaluation run's
  `drop_step`, stopped at its `best_step`.
- They use the same seed. As a check, the same function trained on the train split alone reproduces the
  evaluation model bit for bit.

These models have no test result of their own: all numbers in the main README are from the held-out
evaluation models.

## Functions (`api.js`)

```js
import { load, options, generateNames, generateProfile, whereFrom, periodOf, nextLetters, RANDOM } from "./api.js";

await load("models/");            // fetch the three models and meta.json (once)
options();                        // menu values: genders, periods, defaultPeriods, states, villageStates
```

| Function | Returns |
|---|---|
| `generateNames(task, conditions, n, temperature)` | `[{name, conditions, enoughData}]` |
| `generateProfile(temperature)` | `{firstName, surname, gender, period, birthYear, state, birthplace, text}` |
| `whereFrom(placeName)` | `{name, posterior: [{state, prob, ratio}], typical: {state, ratio}}` |
| `periodOf(firstName)` | `{name, posterior: [{period, prob}]}` |
| `nextLetters(task, conditions, prefix, temperature)` | `[{char, prob}]`, most likely first |

**`generateNames(task, conditions, n, temperature)`**

- `task` is one of:
  - `"first_names"`;
  - `"surnames"`;
  - `"villages"`;
  - `"persons"` (first name + surname with the same conditions).
- `conditions` is `{gender: "f" | "m", period: "1950er", state: "Bayern"}`.
  - A missing value or `RANDOM` is chosen at random: gender 50/50, period uniform over 1900er–1990er.
  - **State `RANDOM` = "Ganz Deutschland (zufällig)":**
    - first names, surnames and persons: the state is drawn by population;
    - villages: by the share of places per state (the same share as the prior of `whereFrom`).

    The drawn state is returned in `conditions`, so the UI can show it next to the name.
- `temperature`: 1 = the model's own distribution; lower values give more common names, higher values more
  unusual ones.
- `enoughData` is `false` when the data has fewer than 50 first names for this gender × period × state. The
  model extrapolates there, and the UI should say so.
- Broken strings (a `-`, `'` or space at the start or end or twice in a row, or no end before 50 characters;
  at most about 0.1% at temperature 1 and 0.1–0.3% at 1.2) are rejected and drawn again. `isClean()` in `model.js` uses the same
  rule as `is_clean()` in `src/mlp.py`.

```js
generateNames("villages", { state: RANDOM }, 5);
// [{name: "Hofreusen", conditions: {state: "Bayern"}, enoughData: true}, ...]
```

**`generateProfile(temperature)`** creates a fictional person:

- The conditions are drawn as in `generateNames`: gender 50/50, period 1900er–1990er, state by population
  among the states with enough data.
- It then generates a first name, a surname, a birth year within the decade, and a village of the same state.
- For Berlin, Hamburg and Bremen the birthplace is the city itself, because the village model has no city
  states.
- `text` reads e.g. `"Gertrud Hinterhuber, *1957 in Kleinwaldering (Bayern)"`.

**`whereFrom(placeName)`** answers "Woher kommt dieser Ort?":

- It computes $P(\text{state} \mid \text{name}) \propto P(\text{name} \mid \text{state}) \cdot P(\text{state})$,
  with the share of places per state as the prior. `posterior` is sorted by `prob`.
- `ratio` $= P(\text{state} \mid \text{name}) / P(\text{state})$: how many times more typical the name is for
  the state than on average (e.g. "für Saarland 8× typischer als im Durchschnitt").
- `typical` is the state with the highest ratio ("Am typischsten für"). This also finds small states, which
  are rarely the most likely answer.
- Show the full bars, not only one answer.

**`periodOf(firstName)`** answers "Wann wurdest du geboren?" (optional):

- It computes $P(\text{period} \mid \text{name})$ with a uniform prior over the periods; gender (0.5/0.5) and
  state (population share among the states with enough data) are summed out.
- The 2010er and 2020er are merged into `"2010er–2020er"`, because both come from the same three city
  registers.
- Computing it takes about 0.1–0.5 s, so call it on a button press, not on every keystroke.
- The estimate is coarse (balanced accuracy 11.5% vs 7.1% by chance over 14 periods), so show it as
  distribution bars.

**`nextLetters(task, conditions, prefix, temperature)`** shows one step of the sampling loop:

- It returns $P(\text{next character} \mid \text{last 5 characters}, \text{conditions})$ after `prefix`,
  with the logits divided by `temperature`: the same distribution `generateNames` draws from.
- `task` is `"first_names"`, `"surnames"` or `"villages"`; every condition must be given (no `RANDOM`).
- `char` `"."` means the name ends here. The probabilities sum to 1.

`whereFrom` and `periodOf` throw an `Error` with a German message for an empty input or for characters the
model does not know (`"Unbekannte Zeichen: …"`); show `error.message`.

**Not offered, on purpose:**

- **No Bundesland from a surname:** the model is only 1 point above always answering NRW. Show instead:
  *"Familiennamen sind in Deutschland weit verbreitet; keine verlässliche Regionsschätzung."*
- **No Bundesland from a first name:** it would mostly reflect the data sources (München, Köln, Bonn).
- **No gender, origin or nationality estimate.**

## Testing

```bash
python -m experiments.export_web   # retrain on all data, write web/models/ (a few minutes)
node web/check.js                  # JavaScript = Python, largest difference must be < 1e-3 nats
cd web && python -m http.server    # then open http://localhost:8000/test.html
```

`check.js` also runs as part of `python -m pytest` (`tests/test_web.py`; skipped without Node or without
`web/models/`). The same file checks `nextLetters` against the PyTorch softmax for a few prefixes (needs
`checkpoints/<task>_all.pt`). The test page must be served over HTTP, because browsers block `fetch` for `file://`.

## Required on the website

**Attributions** (the licenses require them):

- **Ortsnamen:** GeoNames (www.geonames.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The
  data were changed: filtered to populated places, cleaned, deduplicated per state.
- **Vornamen München:** Statistisches Amt München, Vornamen von Neugeborenen,
  [Datenlizenz Deutschland – Namensnennung – Version 2.0](https://www.govdata.de/dl-de/by-2-0).
- **Bevölkerung der Bundesländer:** © Statistisches Bundesamt (Destatis), 2025 (Stand 31.12.2024, Basis
  Zensus 2022).

Not required, but fair to name: Wikidata (CC0), Stadt Köln (dl-de/zero-2-0) and Bundesstadt Bonn (CC0).

**Notes for the page** (suggested German wording):

- **Framing:** "Die Modelle geben die Verteilung der Namen in den Daten wieder; sie sagen nichts darüber, wer
  deutsch ist oder woher ein Name ursprünglich stammt."
- **Villages:** "Stadtstaaten (Berlin, Hamburg, Bremen) sind bei den Ortsnamen nicht enthalten: ihre Orte
  sind Stadtteile." Also: "Ortsnamen aus GeoNames: Dörfer, Weiler, Kleinstädte und einige Stadtteile."
- **Recent first names:** "Vornamen der 2010er und 2020er Jahre stammen nur aus den Geburtsstatistiken von
  München, Köln und Bonn."
- **When `enoughData` is false:** "Für diese Kombination gibt es weniger als 50 Namen in den Daten; das
  Modell extrapoliert."
- **Wikidata bias:** "Ältere Vornamen stammen aus Wikidata: vor allem bekannte Personen, überwiegend Männer."
- **Generated names:** "Generierte Namen sind fiktiv; manche gibt es trotzdem wirklich."
