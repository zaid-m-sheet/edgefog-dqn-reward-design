"""Make the simulator in ../code importable and run every test from that folder,
because the simulator opens data/ and models/ by relative paths."""
import os
import sys

import pytest

CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "code")
CODE = os.path.abspath(CODE)
sys.path.insert(0, CODE)
RESULTS = os.path.abspath(os.path.join(CODE, os.pardir, "results"))


@pytest.fixture(autouse=True)
def _in_code_folder(monkeypatch):
    monkeypatch.chdir(CODE)
    yield
    import scenarios
    scenarios.restore()          # leave the module-level link and node tables untouched
