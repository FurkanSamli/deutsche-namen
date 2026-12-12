// The functions of the website, independent of the user interface (see web/README.md).
// The model math (forward pass, sampling, likelihood) is in model.js; this file adds the sampling
// of random conditions, the priors and the formatting of the results.
import {
  conditionIndices, isClean, loadModel, logLikelihood, logLikelihoods, logSumExp, nextCharProbs, normalizeName,
  posterior, sample, unknownChars,
} from "./model.js";

// The value of a condition that means "choose at random"; for the Bundesland this is
// "Ganz Deutschland (zufällig)": first names and surnames by population, villages by number of places.
export const RANDOM = "random";
// Periods chosen at random (and in profiles): the decades with the most reliable data.
export const DEFAULT_PERIODS = ["1900er", "1910er", "1920er", "1930er", "1940er", "1950er", "1960er", "1970er",
  "1980er", "1990er"];
// The village data has no Berlin, Hamburg and Bremen (their "places" are city districts);
// in a profile the birthplace is then the city itself.
export const CITY_STATES = ["Berlin", "Hamburg", "Bremen"];

let models = null; // {first_names, surnames, villages}, see loadModel in model.js
let meta = null; // priors and sampling tables written by experiments/export_web.py
let allowed = null; // set of "gender|period|state" cells with at least 50 names in the data

// ---------- loading ----------

// Load the three models and meta.json from a folder URL (in the browser).
export async function load(baseUrl = "models/") {
  const files = ["first_names", "surnames", "villages", "meta"];
  const jsons = await Promise.all(files.map(async (f) => {
    const response = await fetch(new URL(`${f}.json`, new URL(baseUrl, document.baseURI)));
    if (!response.ok) throw new Error(`${f}.json: HTTP ${response.status}`);
    return response.json();
  }));
  init(Object.fromEntries(files.map((f, i) => [f, jsons[i]])));
}

// The same from already parsed JSON objects (used by load, and in Node).
export function init({ first_names, surnames, villages, meta: metaJson }) {
  models = { first_names: loadModel(first_names), surnames: loadModel(surnames), villages: loadModel(villages) };
  meta = metaJson;
  allowed = new Set(meta.allowed_cells.map(([g, p, s]) => cellKey(g, p, s)));
}

// The values for the menus: genders, periods (chronological), the 16 states, the 13 village states.
export function options() {
  const periods = models.first_names.conditions.find((c) => c.name === "period").values;
  return {
    genders: ["f", "m"],
    periods: ["vor 1900", ...periods.filter((p) => p !== "vor 1900")],
    defaultPeriods: DEFAULT_PERIODS,
    states: Object.keys(meta.population_share),
    villageStates: models.villages.conditions[0].values,
  };
}

// ---------- helpers ----------

const cellKey = (gender, period, state) => `${gender}|${period}|${state}`;
const isRandom = (value) => value === undefined || value === null || value === RANDOM;
const randomItem = (items) => items[Math.floor(Math.random() * items.length)];

// A key of {key: weight} with probability proportional to its weight.
function weightedChoice(weights) {
  const entries = Object.entries(weights);
  let u = Math.random() * entries.reduce((sum, [, w]) => sum + w, 0);
  for (const [key, w] of entries) {
    u -= w;
    if (u < 0) return key;
  }
  return entries[entries.length - 1][0];
}

// "groß bölkow" -> "Groß Bölkow", "hans-peter" -> "Hans-Peter"; short words inside place names stay lowercase.
const SMALL_WORDS = new Set(["am", "an", "auf", "bei", "dem", "den", "der", "im", "in", "ob", "unter", "vor", "zum", "zur"]);
export function titleCase(name) {
  return name.split(" ").map((word, i) => (i > 0 && SMALL_WORDS.has(word) ? word
    : word.split("-").map((part) => part.charAt(0).toUpperCase() + part.slice(1)).join("-"))).join(" ");
}

// Fill in random conditions of a person: gender 50/50, period uniform over DEFAULT_PERIODS, state by
// population among the states with at least 50 names for this gender and period.
function personCell({ gender, period, state } = {}) {
  const g = isRandom(gender) ? randomItem(["f", "m"]) : gender;
  const p = isRandom(period) ? randomItem(DEFAULT_PERIODS) : period;
  let s = state;
  if (isRandom(state)) {
    const weights = {};
    for (const [st, share] of Object.entries(meta.population_share)) {
      if (allowed.has(cellKey(g, p, st))) weights[st] = share;
    }
    s = weightedChoice(Object.keys(weights).length ? weights : meta.population_share);
  }
  return { gender: g, period: p, state: s };
}

// One name; broken strings ("anna-", "a--b", cut off at the length limit) are rejected and redrawn
// (<= 0.1% at temperature 1, 0.1-0.3% at 1.2), like sample() in src/mlp.py.
const MAX_TRIES = 20;
function generate(task, labels, temperature) {
  const model = models[task];
  const cond = conditionIndices(model, labels);
  for (let i = 0; i < MAX_TRIES; i++) {
    const name = sample(model, cond, temperature);
    if (isClean(name)) return titleCase(name);
  }
  throw new Error(`no well-formed name after ${MAX_TRIES} tries`);
}

// Check a typed name: normalized name, or an Error with the unknown characters.
function prepare(model, text) {
  const name = normalizeName(text);
  if (!name) throw new Error("Bitte einen Namen eingeben.");
  const bad = unknownChars(model, name);
  if (bad.length) throw new Error(`Unbekannte Zeichen: ${bad.join(" ")}`);
  return name;
}

// ---------- the functions of the website ----------

// Generate n names. task: "first_names", "surnames", "villages", or "persons" (first name + surname
// with the same conditions). conditions: {gender: "f"|"m", period: "1950er", state: "Bayern"}; a missing
// condition or RANDOM is chosen at random (state RANDOM = "Ganz Deutschland (zufällig)").
// temperature: 1 = the model's own distribution, < 1 more common names, > 1 more unusual names.
// Returns [{name, conditions, enoughData}]; enoughData = false if the data has fewer than 50 first
// names for this gender, period and state (the model extrapolates there).
export function generateNames(task, conditions = {}, n = 8, temperature = 1) {
  return Array.from({ length: n }, () => {
    if (task === "villages") {
      const state = isRandom(conditions.state) ? weightedChoice(meta.village_share) : conditions.state;
      return { name: generate("villages", { state }, temperature), conditions: { state }, enoughData: true };
    }
    if (task === "surnames") {
      const state = isRandom(conditions.state) ? weightedChoice(meta.population_share) : conditions.state;
      return { name: generate("surnames", { state }, temperature), conditions: { state }, enoughData: true };
    }
    if (task !== "first_names" && task !== "persons") throw new Error(`unknown task: ${task}`);
    const cell = personCell(conditions);
    let name = generate("first_names", cell, temperature);
    if (task === "persons") name += ` ${generate("surnames", { state: cell.state }, temperature)}`;
    return { name, conditions: cell, enoughData: allowed.has(cellKey(cell.gender, cell.period, cell.state)) };
  });
}

// A fictional person: gender 50/50, period uniform over 1900er–1990er, state by population (among the
// states with enough data), first name, surname, birth year and a generated village of the same state
// (for Berlin, Hamburg and Bremen the city itself).
// Returns {firstName, surname, gender, period, birthYear, state, birthplace, text}, e.g. text =
// "Gertrud Hinterhuber, *1957 in Kleinwaldering (Bayern)".
export function generateProfile(temperature = 1) {
  const cell = personCell();
  const firstName = generate("first_names", cell, temperature);
  const surname = generate("surnames", { state: cell.state }, temperature);
  const birthYear = Number(cell.period.slice(0, 4)) + Math.floor(Math.random() * 10);
  const isCity = CITY_STATES.includes(cell.state);
  const birthplace = isCity ? cell.state : generate("villages", { state: cell.state }, temperature);
  const place = isCity ? birthplace : `${birthplace} (${cell.state})`;
  return { firstName, surname, ...cell, birthYear, birthplace, text: `${firstName} ${surname}, *${birthYear} in ${place}` };
}

// The next-letter distribution after a prefix, for a step-by-step look inside the sampling loop.
// task: "first_names", "surnames" or "villages"; conditions: all given, no RANDOM (e.g. {gender: "f",
// period: "1950er", state: "Bayern"}); prefix: the letters so far ("" = the first letter).
// Returns [{char, prob}] for every character, most likely first; char "." = the name ends.
// Throws an Error for unknown characters or conditions.
export function nextLetters(task, conditions, prefix = "", temperature = 1) {
  const model = models[task];
  if (!model) throw new Error(`unknown task: ${task}`);
  // not normalizeName: a prefix may end in a space or hyphen ("groß "), which trimming would drop
  const text = prefix.normalize("NFC").replaceAll("İ", "i").toLowerCase();
  const bad = unknownChars(model, text);
  if (bad.length) throw new Error(`Unbekannte Zeichen: ${bad.join(" ")}`);
  const probs = nextCharProbs(model, text, conditionIndices(model, conditions), temperature);
  return probs.map((prob, i) => ({ char: model.chars[i], prob })).sort((a, b) => b.prob - a.prob);
}

// "Woher kommt dieser Ort?": P(state | place name) by Bayes' rule, with the share of places per state as
// prior. ratio = P(state | name) / P(state) = how much more typical the name is for the state than on
// average. Returns {name, posterior: [{state, prob, ratio}] sorted by prob, typical: {state, ratio}}:
// typical = the state with the highest ratio ("Am typischsten für"), also small states. Throws an Error
// (German message) for an empty name or unknown characters.
export function whereFrom(placeName) {
  const model = models.villages;
  const name = prepare(model, placeName);
  const states = model.conditions[0].values;
  const prior = states.map((s) => meta.village_share[s]);
  const probs = posterior(logLikelihoods(model, name, states.map((s, i) => [i])), prior.map(Math.log));
  const rows = states.map((state, i) => ({ state, prob: probs[i], ratio: probs[i] / prior[i] }));
  const typical = rows.reduce((best, r) => (r.ratio > best.ratio ? r : best));
  return {
    name,
    posterior: rows.sort((a, b) => b.prob - a.prob),
    typical: { state: typical.state, ratio: typical.ratio },
  };
}

// "Wann wurdest du geboren?" (optional): P(period | first name), every period equally likely beforehand.
// P(name | period) = sum over gender and state of w[g, p, s] · P(name | g, p, s), with w = 0.5 per gender
// times the population share among the states with enough data (meta.period_weights).
// Returns {name, posterior: [{period, prob}]}, chronological, 2010er and 2020er merged into
// "2010er–2020er" (they come from the same three city registers and cannot be told apart).
// About 0.1–0.5 s of computation. Throws an Error for an empty name or unknown characters.
export function periodOf(firstName) {
  const model = models.first_names;
  const name = prepare(model, firstName);
  const { genders, periods, states, values } = meta.period_weights;
  const loglik = periods.map((period, p) => {
    const terms = [];
    genders.forEach((gender, g) => states.forEach((state, s) => {
      const w = values[g][p][s];
      if (w > 0) terms.push(Math.log(w) + logLikelihood(model, name, conditionIndices(model, { gender, period, state })));
    }));
    return logSumExp(terms);
  });
  const probs = posterior(loglik, periods.map(() => 0));
  const byPeriod = Object.fromEntries(periods.map((p, i) => [p, probs[i]]));
  const rows = ["vor 1900", ...periods.filter((p) => p !== "vor 1900" && p < "2010er")]
    .map((period) => ({ period, prob: byPeriod[period] }));
  rows.push({ period: "2010er–2020er", prob: byPeriod["2010er"] + byPeriod["2020er"] });
  return { name, posterior: rows };
}
