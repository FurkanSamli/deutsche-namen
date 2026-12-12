// The conditional character-level MLP of src/mlp.py in plain JavaScript:
// forward pass, sampling and log-likelihood. Used by api.js (the website functions) and check.js (Node).

// A weight matrix exported by experiments/export_web.py: little-endian float32 bytes in base64.
function decodeWeights({ shape, data }) {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  const values = new Float32Array(bytes.length / 4);
  for (let i = 0; i < values.length; i++) values[i] = view.getFloat32(4 * i, true);
  return { shape, values };
}

export function loadModel(json) {
  return {
    blockSize: json.block_size,
    chars: json.chars, // index -> character, "." = 0 marks the start and the end of a name
    stoi: Object.fromEntries(json.chars.map((ch, i) => [ch, i])),
    conditions: json.conditions, // [{name, values}], in the order of the model input
    wte: decodeWeights(json.wte),
    condEmb: json.cond_emb.map(decodeWeights),
    lin1W: decodeWeights(json.lin1_weight),
    lin1B: decodeWeights(json.lin1_bias),
    lin2W: decodeWeights(json.lin2_weight),
    lin2B: decodeWeights(json.lin2_bias),
  };
}

// Same lowercasing as src/dataset.py: Turkish "İ" becomes "i" (plain toLowerCase gives "i" + a dot).
export function normalizeName(text) {
  return text.normalize("NFC").trim().replace(/\s+/g, " ").replaceAll("İ", "i").toLowerCase();
}

// Characters of a name that the model does not know (it can only score known characters).
export function unknownChars(model, name) {
  return [...new Set([...name].filter((ch) => !(ch in model.stoi) || ch === "."))];
}

// Condition labels -> indices, e.g. {state: "Bayern"} -> [1].
export function conditionIndices(model, labels) {
  return model.conditions.map(({ name, values }) => {
    const ix = values.indexOf(labels[name]);
    if (ix < 0) throw new Error(`unknown ${name}: ${labels[name]}`);
    return ix;
  });
}

// One forward pass: the previous blockSize characters and the condition indices -> logits.
function logits(model, context, cond) {
  // input vector: character embeddings, then one embedding per condition (as torch.cat in src/mlp.py)
  const x = [];
  const nEmbd = model.wte.shape[1];
  for (const ix of context) {
    for (let j = 0; j < nEmbd; j++) x.push(model.wte.values[ix * nEmbd + j]);
  }
  cond.forEach((ix, k) => {
    const table = model.condEmb[k];
    const n = table.shape[1];
    for (let j = 0; j < n; j++) x.push(table.values[ix * n + j]);
  });
  // hidden layer: tanh(W1 x + b1); W1 has shape (nHidden, nIn), stored row by row
  const [nHidden, nIn] = model.lin1W.shape;
  const h = new Float64Array(nHidden);
  for (let i = 0; i < nHidden; i++) {
    let sum = model.lin1B.values[i];
    for (let j = 0; j < nIn; j++) sum += model.lin1W.values[i * nIn + j] * x[j];
    h[i] = Math.tanh(sum);
  }
  // output layer: W2 h + b2, one logit per character
  const [vocab] = model.lin2W.shape;
  const out = new Float64Array(vocab);
  for (let i = 0; i < vocab; i++) {
    let sum = model.lin2B.values[i];
    for (let j = 0; j < nHidden; j++) sum += model.lin2W.values[i * nHidden + j] * h[j];
    out[i] = sum;
  }
  return out;
}

// log(sum(exp(values))), computed stably: subtract the largest value first.
export function logSumExp(values) {
  const max = Math.max(...values);
  return max + Math.log(values.reduce((sum, v) => sum + Math.exp(v - max), 0));
}

// log of the softmax: logits -> log-probabilities.
function logSoftmax(z) {
  const logSum = logSumExp(z);
  return z.map((v) => v - logSum);
}

// log P(name | condition): sum of the log-probabilities of its characters and of the end ".".
export function logLikelihood(model, name, cond) {
  let context = new Array(model.blockSize).fill(0);
  let total = 0;
  for (const ch of [...name, "."]) {
    const ix = model.stoi[ch];
    total += logSoftmax(logits(model, context, cond))[ix];
    context = [...context.slice(1), ix]; // crop and append
  }
  return total;
}

// log P(name | condition) for every condition of a list -> array.
export function logLikelihoods(model, name, conds) {
  return conds.map((cond) => logLikelihood(model, name, cond));
}

// P(next character | prefix, condition) at a temperature: the softmax of one forward pass over the
// last blockSize characters of the prefix (padded with "." at the start). Returns one probability per
// character index, the same distribution sample() draws from; index 0 (".") = the name ends here.
export function nextCharProbs(model, prefix, cond, temperature = 1) {
  const ixs = [...prefix].map((ch) => model.stoi[ch]);
  const context = [...new Array(model.blockSize).fill(0), ...ixs].slice(-model.blockSize);
  return Array.from(logSoftmax(logits(model, context, cond).map((v) => v / temperature)), Math.exp);
}

// Generate one name character by character (the makemore sampling loop).
// temperature 1 = the model's own distribution; rng: a function returning numbers in [0, 1).
export function sample(model, cond, temperature = 1, rng = Math.random, maxLen = 50) {
  let context = new Array(model.blockSize).fill(0);
  let name = "";
  for (let t = 0; t < maxLen; t++) {
    const logp = logSoftmax(logits(model, context, cond).map((v) => v / temperature));
    // draw a character: the first one whose cumulative probability exceeds a uniform number
    let u = rng();
    let ix = logp.length - 1;
    for (let i = 0; i < logp.length; i++) {
      u -= Math.exp(logp[i]);
      if (u < 0) { ix = i; break; }
    }
    if (ix === 0) break; // "." ends the name
    name += model.chars[ix];
    context = [...context.slice(1), ix];
  }
  return name;
}

// A generated string counts as a name if it is not empty, ended before maxLen, and has letters joined by
// single "-", "'" or " " (none at the start or end, never two in a row). Same rule as is_clean() in
// src/mlp.py, so the website and the Python evaluation show the same kind of names.
const NAME_SHAPE = /^[^-' ]+(?:[-' ][^-' ]+)*$/;
export function isClean(name, maxLen = 50) {
  return name.length < maxLen && NAME_SHAPE.test(name);
}

// Posterior P(c | name) from log-likelihoods and log-priors, with logsumexp (Bayes' rule).
export function posterior(loglik, logPrior) {
  const joint = loglik.map((v, i) => v + logPrior[i]);
  const logSum = logSumExp(joint);
  return joint.map((v) => Math.exp(v - logSum));
}
