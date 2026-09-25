"""Golden-runstring regression tests for the example notebooks (M4).

The examples are not executed in CI (they need a GPU). Instead, every example's
runstring is produced through :mod:`examples.example_configs` — the same builder
the notebook imports — and compared, token for token, with a stored golden argv.
That way a refactor of the argv emitter (or of an example) cannot silently drop a
native ``--track*``/``--matrixStats``/``--fft``/``--historyMatrix`` feature.

The golden fixture is platform-normalised (paths use ``/`` and the workspace
root is ``BASE``).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples import example_configs as ec  # noqa: E402

BASE = Path("BASE")
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "example_runstrings.json"


def _normalize(tokens):
    text = " ".join(str(t) for t in tokens)
    return text.replace(str(BASE), "BASE").replace("\\", "/")


def _argv(cfg):
    return _normalize(cfg.to_argv(None))


def _cases():
    return {
        "example_1": ec.example_1_config(BASE / "example_1", 90, 90),
        "example_2": ec.example_2_config(
            BASE / "example_2", pump_file=BASE / "example_2" / "pump_plus.txt"),
        "example_2_history": ec.example_2_config(
            BASE / "example_2", pump_file=BASE / "example_2" / "pump_plus.txt",
            history=True),
        "example_3": ec.example_3_config(BASE / "example_3", 0, -4, 12 / 2 ** 0.5),
        "example_4": ec.example_4_config(BASE / "example_4", 4.0, 2),
        "example_5_plus": ec.example_5_config(BASE / "example_5", "plus"),
        "example_5_minus": ec.example_5_config(BASE / "example_5", "minus"),
    }


@pytest.fixture(scope="module")
def golden():
    with open(FIXTURE, "r", encoding="utf-8") as handle:
        return json.load(handle)


def test_golden_runstrings(golden):
    cases = _cases()
    assert set(cases) == set(golden), "fixture and builders disagree on the case set"
    for name, cfg in cases.items():
        assert _argv(cfg) == " ".join(map(str, golden[name])), (
            "runstring for %s changed; update the fixture only for an intended change"
            % name)


# (example -> native flags its runstring must contain)
REQUIRED_FLAGS = {
    "example_1": ["--trackPoint", "--matrixStats", "--fft", "--historyMatrix"],
    "example_2": ["--trackCut", "--historyMatrix", "--fft"],
    "example_3": ["--fft", "--matrixStats", "--trackPoint"],
    "example_4": ["--fft", "--matrixStats"],
    "example_5": ["--trackCut", "--historyMatrix", "--matrixStats"],
}


def test_every_example_uses_native_instrumentation():
    cases = {
        "example_1": _cases()["example_1"],
        # example_2's full cut/FFT/history set is its history=True variant.
        "example_2": _cases()["example_2_history"],
        "example_3": _cases()["example_3"],
        "example_4": _cases()["example_4"],
        "example_5": _cases()["example_5_plus"],
    }
    for example, cfg in cases.items():
        argv = _argv(cfg)
        for flag in REQUIRED_FLAGS[example]:
            assert flag in argv, "%s must use %s" % (example, flag)


def test_cuts_and_stats_are_typed_specs():
    ex2 = _argv(_cases()["example_2"])
    assert "--trackCut psi y 100 tagname wave tfft window 4096 comp re" in ex2
    ex1 = _argv(_cases()["example_1"])
    assert "--trackPoint psi 90 90 tagname corner fft window 2048 comp abs" in ex1
    assert "--matrixStats psi tagname norm every 1" in ex1


def test_project_policy_of_examples():
    # Single-run provenance opts in; the reference EP run is config-only.
    assert "--project export profile config+state" in _argv(_cases()["example_1"])
    assert "--project export profile config-only" in _argv(_cases()["example_2"])
    # The MC campaign stays on the default (no project token).
    assert "--project" not in _argv(_cases()["example_4"])


def test_scan_grids():
    configs, tags = ec.example_2_scan_configs(BASE / "example_2", [0.0, 5.0, 10.0])
    assert len(configs) == len(tags) == 3
    assert tags[0]["pump_amp"] == 0.0
    assert "pump_0.0000.txt" in _argv(configs[0])

    configs, tags = ec.example_3_configs(BASE / "example_3")
    assert len(configs) == len(ec.EXAMPLE3_SETTINGS)
    assert {"m_plus", "m_minus", "pump_sigma"} <= set(tags[0])

    configs, tags = ec.example_4_grid(BASE / "example_4")
    assert len(configs) == len(ec.EXAMPLE4_PUMP_AMPS) * ec.EXAMPLE4_MC_RUNS
    assert {"pump_amp", "mc_seed"} <= set(tags[0])
    # Every MC realisation must set a seed + engine.
    assert "--seed" in _argv(configs[0]) and "--rngEngine philox" in _argv(configs[0])


def test_notebooks_do_not_reimplement_io():
    """No example may define its own save/load helpers (M4 completion criterion)."""
    forbidden = ("def save_matrix", "def load_matrix", "readPHOENIXData",
                 "def load_dataset")
    notebooks = sorted((ROOT / "examples").glob("example_*/example.ipynb"))
    assert notebooks, "no example notebooks found"
    for notebook in notebooks:
        with open(notebook, "r", encoding="utf-8") as handle:
            nb = json.load(handle)
        code_cells = "".join(
            "".join(cell.get("source", []))
            for cell in nb["cells"] if cell["cell_type"] == "code")
        for needle in forbidden:
            assert needle not in code_cells, "%s still defines %r" % (notebook.name, needle)
        assert "import pyphoenix as px" in code_cells


def test_notebooks_compile():
    """Every code cell is valid Python (catches paste/refactor mistakes)."""
    for notebook in sorted((ROOT / "examples").glob("example_*/example.ipynb")):
        with open(notebook, "r", encoding="utf-8") as handle:
            nb = json.load(handle)
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            try:
                compile(source, "%s:cell%d" % (notebook, index), "exec")
            except SyntaxError as exc:  # pragma: no cover - failure path
                raise AssertionError("%s cell %d: %s" % (notebook, index, exc))
