"""The JavaScript model of the website must give the same log-likelihoods as the Python model."""
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_javascript_matches_python():
    if not (WEB / "models" / "reference.json").exists():
        pytest.skip("no exported models: run python -m experiments.export_web first")
    result = subprocess.run(["node", str(WEB / "check.js")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
