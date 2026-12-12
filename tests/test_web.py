"""The JavaScript model of the website must give the same log-likelihoods and next-letter
probabilities as the Python model."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.dataset import build_vocab
from src.mlp import ConditionalMLP, is_clean, load_checkpoint, sample, sample_raw

WEB = Path(__file__).resolve().parent.parent / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_javascript_matches_python():
    if not (WEB / "models" / "reference.json").exists():
        pytest.skip("no exported models: run python -m experiments.export_web first")
    result = subprocess.run(["node", str(WEB / "check.js")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


# (task, condition, prefix, temperature): the first letter, a prefix that ends in a space, a long prefix
NEXT_LETTER_CASES = [
    ("first_names", {"gender": "f", "period": "1950er", "state": "Bayern"}, "", 1.0),
    ("first_names", {"gender": "m", "period": "2010er", "state": "Nordrhein-Westfalen"}, "ke", 0.7),
    ("surnames", {"state": "Hamburg"}, "hinterhu", 1.2),
    ("villages", {"state": "Sachsen"}, "groß ", 1.0),
    ("villages", {"state": "Bayern"}, "kleinwald", 0.5),
]

# reads the cases from stdin, prints the JavaScript results; {web} = the file URL of web/
NODE_NEXT_LETTERS = """
import { readFileSync } from "node:fs";
const { init, nextLetters } = await import("{web}api.js");
const read = (f) => JSON.parse(readFileSync(new URL(`models/${f}.json`, "{web}")));
init({ first_names: read("first_names"), surnames: read("surnames"), villages: read("villages"), meta: read("meta") });
const cases = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify(cases.map(([task, cond, prefix, t]) => nextLetters(task, cond, prefix, t))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_next_letters_match_python_softmax():
    checkpoints = WEB.parent / "checkpoints"
    if not all((checkpoints / f"{task}_all.pt").exists() for task in ("first_names", "surnames", "villages")):
        pytest.skip("no website checkpoints: run python -m experiments.export_web first")
    code = NODE_NEXT_LETTERS.replace("{web}", WEB.as_uri() + "/")
    result = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(NEXT_LETTER_CASES),
                            capture_output=True, text=True, cwd=WEB)
    assert result.returncode == 0, result.stderr
    js_all = json.loads(result.stdout)

    for (task, condition, prefix, temperature), js in zip(NEXT_LETTER_CASES, js_all):
        model, itos, ckpt = load_checkpoint(checkpoints / f"{task}_all.pt")
        stoi, cond_vocab = ckpt["stoi"], ckpt["cond_vocab"]
        context = ([0] * model.block_size + [stoi[ch] for ch in prefix])[-model.block_size:]
        C = torch.tensor([[cond_vocab[c][condition[c]] for c in cond_vocab]])
        with torch.no_grad():
            logp = F.log_softmax(model(torch.tensor([context]), C) / temperature, dim=1)[0]
        js_probs = {row["char"]: row["prob"] for row in js}
        assert abs(sum(js_probs.values()) - 1) < 1e-9
        assert set(js_probs) == set(stoi)
        # same tolerance as web/check.js (1e-4 nats), here per log-probability
        worst = max(abs(math.log(js_probs[ch]) - logp[ix].item()) for ch, ix in stoi.items())
        assert worst < 1e-4, f"{task} {prefix!r}: {worst:.2e}"


# Generated strings: the rule that rejects broken ones must be the same in Python and JavaScript.
SHAPE_CASES = ["anna", "hans-peter", "d'angelo", "groß kreutz", "a", "", "-anna", "anna-", "anna ", " anna",
               "a--b", "a -b", "a''b", "x" * 49, "x" * 50, "x" * 51]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_clean_rule_same_in_python_and_javascript():
    code = (f'const {{ isClean }} = await import("{WEB.as_uri()}/model.js");\n'
            'const { readFileSync } = await import("node:fs");\n'
            'console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map((name) => isClean(name))));')
    result = subprocess.run(["node", "--input-type=module", "-e", code], input=json.dumps(SHAPE_CASES),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [is_clean(name) for name in SHAPE_CASES]
    assert [is_clean(name) for name in SHAPE_CASES] == [True] * 5 + [False] * 8 + [True, False, False]


def test_sample_rejects_broken_names():
    # An untrained model over ".", "-", "a", "b" draws all four about equally often, so many raw strings
    # start or end with "-", have "--" or hit the length limit; sample() must return only clean ones.
    stoi, itos = build_vocab(["a-b"])
    model = ConditionalMLP(len(stoi), [], block_size=3)
    raw = sample_raw(model, itos, [], 100, generator=torch.Generator().manual_seed(0), max_len=8)
    assert sum(not is_clean(name, max_len=8) for name in raw) > 30  # about two thirds
    names = sample(model, itos, [], 100, generator=torch.Generator().manual_seed(0), max_len=8)
    assert len(names) == 100 and all(is_clean(name, max_len=8) for name in names)
