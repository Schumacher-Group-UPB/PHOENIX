"""Tests for discovering and loading finished runs (no solver required)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import pyphoenix as px


def _manifest(
    *,
    created="2026-01-01T00:00:00Z",
    grid=(8, 8),
    outputs=("psi",),
    system="gpscalar",
    boundary=("absorber 0.5", "zero"),
    runstring=None,
):
    document = {
        "schema": 1,
        "phoenix_version": "test",
        "created": created,
        "backend": "cuda",
        "device": {"index": 0, "name": "Test GPU"},
        "precision": "fp32",
        "grid": {
            "N": list(grid),
            "L": [20.0, 20.0],
            "boundary": [boundary] if isinstance(boundary, str) else list(boundary),
            "subgrids": [1, 1],
        },
        "iterator": "RK4",
        "rng": {"engine": "philox", "seed": 7},
        "system": {"name": system, "hash": "deadbeef"},
        "outputs": {
            "matrices": list(outputs),
            "scalars": ["t"],
            "analysis": [],
            "history": False,
        },
    }
    if runstring is not None:
        document["runstring"] = runstring
    return document


def _make_run(
    root,
    name,
    *,
    created="2026-01-01T00:00:00Z",
    outputs=("psi",),
    scalar=True,
    manifest=True,
    launch=None,
    grid=(8, 8),
    boundary=("absorber 0.5", "zero"),
    runstring=None,
):
    path = root / name
    path.mkdir(parents=True)
    if manifest:
        (path / "manifest.json").write_text(
            json.dumps(
                _manifest(
                    created=created,
                    outputs=outputs,
                    grid=grid,
                    boundary=boundary,
                    runstring=runstring,
                )
            ),
            encoding="utf-8",
        )
    if outputs:
        np.save(path / "psi.npy", np.eye(2), allow_pickle=False)
    if scalar:
        (path / "scalar.txt").write_text("index t\n0 0\n", encoding="utf-8")
        (path / "times.txt").write_text("iteration Main-Loop\n0 0.1\n", encoding="utf-8")
    if launch is not None:
        (path / "pyphoenix.json").write_text(json.dumps(launch), encoding="utf-8")
    return path


def _sidecar(args, path, **extra):
    payload = {
        "schema": 1,
        "pyphoenix_version": "0.8.0",
        "args": list(args),
        "command": ["PHOENIX", *args],
        "path": str(path),
        "started": "2026-01-01T00:00:00Z",
        "finished": "2026-01-01T00:00:01Z",
        "returncode": 0,
    }
    payload.update(extra)
    return payload


ARGS_A = [
    "-headless",
    "--system",
    "gpscalar",
    "g_c",
    "6e-06",
    "--N",
    "256",
    "256",
    "--tmax",
    "2000",
    "--outputFileType",
    "npy",
]
ARGS_B = [
    "-headless",
    "--system",
    "gpscalar",
    "g_c",
    "1.0",
    "--N",
    "256",
    "256",
    "--tmax",
    "3000",
    "--outputFileType",
    "npy",
]


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def test_single_run_directory_is_a_collection_of_one(tmp_path):
    path = _make_run(tmp_path, "results")
    runs = px.results(path)

    assert isinstance(runs, px.Results)
    assert len(runs) == 1
    assert runs.latest().path == str(path.resolve())
    assert runs.get(0).name == "results"
    assert runs.one().complete
    assert runs.first().system == "gpscalar"


def test_batch_root_uses_the_spec_for_arguments(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "scan.spec.txt").write_text(
        " ".join(ARGS_A) + "\n" + " ".join(ARGS_B) + "\n", encoding="utf-8"
    )
    _make_run(root, "scan_000", created="2026-01-01T00:00:00Z")
    _make_run(root, "scan_001", created="2026-01-01T00:01:00Z")

    runs = px.results(root)

    assert len(runs) == 2
    assert runs[0].args == ARGS_A
    assert runs[1].args == ARGS_B
    assert runs.latest().name == "scan_001"
    assert runs.get(["g_c", "1.0"]).one().name == "scan_001"
    assert runs.get(["g_c", 6e-6]).one().name == "scan_000"  # numeric tolerance
    assert len(runs.get(g_c="1")) == 1
    assert len(runs.get([("g_c", "1.0"), ("--N", "256")])) == 1
    assert len(runs.get([("g_c", "1.0"), ("--N", "512")])) == 0
    assert len(runs.get(tmax=3000)) == 1
    assert len(runs.get(N="256")) == 2
    assert len(runs.get(["--system", "gpscalar"])) == 2


def test_sidecar_arguments_win_over_the_spec(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "scan.spec.txt").write_text(" ".join(ARGS_A) + "\n", encoding="utf-8")
    path = _make_run(root, "scan_000")
    (path / "pyphoenix.json").write_text(
        json.dumps(_sidecar(ARGS_B, path)), encoding="utf-8"
    )

    assert px.results(root).one().args == ARGS_B


def test_phoenix_batch_manifest_supplies_status_and_args(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    _make_run(root, "scan_000", created="2026-01-01T00:00:00Z")
    _make_run(root, "scan_001" , outputs=(), scalar=False, manifest=True)
    _make_run(root, "scan_002")
    (root / "scan.manifest.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "name": "scan",
                "runs": [
                    {
                        "id": "000",
                        "path": str(root / "scan_000"),
                        "status": "done",
                        "runstring": "--system gpscalar g_c 6e-06 --N 256 256 --tmax 2000",
                    },
                    {
                        "id": "001",
                        "path": str(root / "scan_001"),
                        "status": "failed",
                        "runstring": "--system gpscalar g_c 1.0 --tmax 3000",
                    },
                    {
                        "id": "002",
                        "path": str(root / "scan_002"),
                        "status": "skipped",
                        "runstring": "--system gpscalar g_c 2.0 --tmax 4000",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    runs = px.results(root)
    assert len(runs) == 3
    assert runs[0].status == "complete"
    assert runs[1].status == "failed"
    assert runs[2].skipped
    assert runs[2].complete
    assert runs[1].args[:2] == ["--system", "gpscalar"]
    assert runs.get(g_c="2.0").one().name == "scan_002"


def test_nested_tree_is_scanned(tmp_path):
    first = tmp_path / "campaign" / "a"
    second = tmp_path / "campaign" / "b"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    _make_run(first, "run_001")
    _make_run(second, "run_002")

    runs = px.results(tmp_path / "campaign")
    assert [item.name for item in runs] == ["run_001", "run_002"]


def test_history_and_analysis_are_not_mistaken_for_runs(tmp_path):
    path = _make_run(tmp_path, "results")
    history = path / "timeoutput"
    history.mkdir()
    np.save(history / "psi_0.1.npy", np.eye(2), allow_pickle=False)
    batch = path / "matrices" / "000"
    batch.mkdir(parents=True)
    np.save(batch / "psi_0.2.npy", np.eye(2), allow_pickle=False)
    analysis = path / "analysis"
    analysis.mkdir()
    (analysis / "psi_stats.csv").write_text("time_ps,max_abs\n0,1\n", encoding="utf-8")

    assert len(px.results(tmp_path)) == 1


def test_corrupt_manifest_is_tolerated(tmp_path):
    path = tmp_path / "legacy"
    path.mkdir()
    (path / "manifest.json").write_text("{not json", encoding="utf-8")
    (path / "scalar.txt").write_text("index t\n0 0\n", encoding="utf-8")
    (path / "times.txt").write_text("iteration Main-Loop\n0 0.1\n", encoding="utf-8")

    runs = px.results(tmp_path)
    assert len(runs) == 1
    assert runs.one().status == "complete"
    assert runs.one().args == []


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        px.results(tmp_path / "does-not-exist")


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------


@pytest.fixture()
def scan(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "scan.spec.txt").write_text(
        " ".join(ARGS_A) + "\n" + " ".join(ARGS_B) + "\n", encoding="utf-8"
    )
    _make_run(root, "scan_000", created="2026-01-01T00:00:00Z")
    _make_run(root, "scan_001", created="2026-01-01T00:01:00Z")
    return px.results(root)


def test_get_returns_a_result_for_an_index(scan):
    assert isinstance(scan.get(0), px.Result)
    assert scan.get(-1).name == "scan_001"
    with pytest.raises(IndexError):
        scan.get(99)


def test_get_returns_results_for_filters(scan):
    assert isinstance(scan.get("scan_0.*"), px.Results)
    assert isinstance(scan.get(["g_c", "1.0"]), px.Results)
    assert len(scan.get(slice(0, 1))) == 1
    assert len(scan.get(r"scan_000")) == 1
    assert len(scan.get(r"nomatch")) == 0
    assert not scan.get(r"nomatch")
    assert len(scan.get(lambda run: run.complete)) == 2
    assert len(scan.get()) == 2
    assert len(scan[0:2]) == 2


def test_get_accepts_compiled_regex(scan):
    import re

    assert scan.get(re.compile("_001$")).one().name == "scan_001"


def test_get_keyword_and_pair_queries_are_anded(scan):
    assert len(scan.get(g_c="1.0", tmax="2000")) == 0
    assert len(scan.get(g_c="1.0", tmax="3000")) == 1
    assert len(scan.get([("g_c", "1.0")], tmax="3000")) == 1


def test_one_rejects_an_ambiguous_selection(scan):
    with pytest.raises(LookupError):
        scan.one()
    with pytest.raises(LookupError):
        scan.get("nothing").one()


def test_closest_matches_numerically(scan):
    assert scan.closest(tmax=2900).name == "scan_001"
    assert scan.closest(tmax=2100).name == "scan_000"
    with pytest.raises(TypeError):
        scan.closest(system="gpscalar")
    with pytest.raises(LookupError):
        scan.closest(missing=1.0)


def test_tail(scan):
    assert len(scan.tail(1)) == 1
    assert scan.tail(1).one().name == "scan_001"


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def test_status_variants(tmp_path):
    _make_run(tmp_path, "complete")
    _make_run(tmp_path, "incomplete", outputs=(), scalar=False)
    failed = _make_run(tmp_path, "failed")
    (failed / "pyphoenix.json").write_text(
        json.dumps(_sidecar(ARGS_A, failed, returncode=1)), encoding="utf-8"
    )
    unknown = tmp_path / "unknown"
    unknown.mkdir()
    (unknown / "pyphoenix.json").write_text(
        json.dumps(_sidecar(ARGS_A, unknown)), encoding="utf-8"
    )

    runs = px.results(tmp_path)
    by_name = {item.name: item for item in runs}
    assert by_name["complete"].status == "complete"
    assert by_name["incomplete"].status == "incomplete"
    assert by_name["failed"].status == "failed"
    assert by_name["unknown"].status == "unknown"
    assert [item.name for item in runs.get(status="failed")] == ["failed"]
    assert len(runs.get(complete=True)) == 0  # not a metadata key


def test_metadata_is_searchable_without_arguments(tmp_path):
    _make_run(tmp_path, "run_001", grid=(64, 64))

    runs = px.results(tmp_path)
    assert len(runs.get(system="gpscalar")) == 1
    assert len(runs.get(precision="fp32")) == 1
    assert len(runs.get(seed=7)) == 1
    assert len(runs.get(N=64)) == 1
    assert len(runs.get(N=65)) == 0
    assert len(runs.get(boundary="zero")) == 1
    assert len(runs.get(boundary="absorber 0.5")) == 1
    assert len(runs.get(boundary="periodic")) == 0


@pytest.mark.parametrize(
    "boundary",
    [
        ["absorber 0.5", "zero"],
        ["absorber", "0.5", "zero"],
        ("absorber 0.5", "zero"),
    ],
)
def test_boundary_specs_normalise_per_axis(tmp_path, boundary):
    _make_run(tmp_path, "run_001", boundary=boundary)

    result = px.results(tmp_path).one()
    assert result.metadata["boundary"] == ["absorber 0.5", "zero"]
    assert len(px.results(tmp_path).get(boundary="zero")) == 1
    assert len(px.results(tmp_path).get(boundary="absorber 0.5")) == 1


def test_boundary_tolerates_other_shapes(tmp_path):
    _make_run(tmp_path, "legacy", boundary=["periodic", "periodic"])
    _make_run(tmp_path, "single", boundary="zero")

    runs = px.results(tmp_path)
    assert runs.get("legacy").one().metadata["boundary"] == ["periodic", "periodic"]
    assert runs.get("single").one().metadata["boundary"] == ["zero"]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def test_result_loads_matrices_tables_analysis_and_history(tmp_path):
    path = _make_run(tmp_path, "results")
    np.save(path / "psi_fft.npy", np.full((2, 2), 3.0), allow_pickle=False)
    (path / "scalar.txt").write_text("index t\n0 0\n", encoding="utf-8")
    analysis = path / "analysis"
    analysis.mkdir()
    (analysis / "psi_norm_stats.csv").write_text("time_ps,max_abs\n0,1\n", encoding="utf-8")
    history = path / "matrices" / "000"
    history.mkdir(parents=True)
    for time in ("0.200000", "0.100000"):
        np.save(history / ("psi_" + time + ".npy"), np.full((1, 1), float(time)),
                allow_pickle=False)
        np.save(history / ("psi_fft_" + time + ".npy"), np.full((1, 1), 99.0),
                allow_pickle=False)

    result = px.results(tmp_path).one()

    np.testing.assert_array_equal(result.load("psi"), np.eye(2))
    np.testing.assert_array_equal(result.load("psi.npy"), np.eye(2))
    assert set(result.load_all()) == {"psi", "psi_fft"}
    np.testing.assert_array_equal(result.load_table()["t"], [0.0])
    np.testing.assert_array_equal(result.load_analysis("psi_norm_stats")["max_abs"], [1.0])
    assert set(result.load_analysis()) == {"psi_norm_stats"}
    assert result.history_batches() == ["000"]
    assert result.history_times("psi") == [0.1, 0.2]
    assert [float(frame[0, 0]) for frame in result.history("psi")] == [0.1, 0.2]
    assert len(result.history()) == 4


def test_history_reads_every_batch_in_sorted_order(tmp_path):
    path = _make_run(tmp_path, "results")
    for batch, times in (("000", ("0.1",)), ("001", ("0.3", "0.2"))):
        directory = path / "matrices" / batch
        directory.mkdir(parents=True)
        for time in times:
            np.save(directory / ("psi_" + time + ".npy"), np.full((1, 1), float(time)),
                    allow_pickle=False)

    result = px.results(tmp_path).one()

    assert result.history_batches() == ["000", "001"]
    assert [frame.parent.name for frame in result.history_files("psi")] == ["000", "001", "001"]
    assert result.history_times("psi") == [0.1, 0.2, 0.3]
    assert result.history_times("psi", batch="001") == [0.2, 0.3]
    assert result.history_times("psi", "001") == [0.2, 0.3]
    assert result.history_times("psi", batch="002") == []


def test_history_falls_back_to_legacy_timeoutput(tmp_path):
    path = _make_run(tmp_path, "results")
    legacy = path / "timeoutput"
    legacy.mkdir()
    for time in ("0.1", "0.2"):
        np.save(legacy / ("psi_" + time + ".npy"), np.full((1, 1), float(time)),
                allow_pickle=False)
    prefixed = path / "run_timeoutput"
    prefixed.mkdir()
    np.save(prefixed / "psi_0.3.npy", np.full((1, 1), 0.3), allow_pickle=False)

    result = px.results(tmp_path).one()

    assert result.history_batches() == ["run_timeoutput", "timeoutput"]
    assert result.history_times("psi", batch="timeoutput") == [0.1, 0.2]
    assert result.history_times("psi", batch="run_timeoutput") == [0.3]
    assert len(result.history_files()) == 3


def test_history_without_frames_is_empty(tmp_path):
    result = px.results(_make_run(tmp_path, "results")).one()
    assert result.history_batches() == []
    assert result.history_files() == []


def test_load_does_not_fall_back_to_a_child_matrix(tmp_path):
    path = _make_run(tmp_path, "results", outputs=())
    np.save(path / "psi_fft.npy", np.eye(2), allow_pickle=False)

    with pytest.raises(FileNotFoundError):
        px.results(tmp_path).one().load("psi")


def test_load_rejects_an_ambiguous_match(tmp_path):
    path = _make_run(tmp_path, "results", outputs=())
    np.save(path / "a_psi.npy", np.eye(2), allow_pickle=False)
    np.save(path / "b_psi.npy", np.eye(2), allow_pickle=False)

    with pytest.raises(FileNotFoundError):
        px.results(tmp_path).one().load("psi")


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------


def test_summary_prints_identity_and_varying_columns(scan, capsys):
    rows = scan.summary()
    output = capsys.readouterr().out

    assert len(rows) == 2
    assert "PHOENIX results: 2 run(s)" in output
    assert "g_c" in output
    assert "scan_000" in output and "scan_001" in output


def test_summary_handles_an_empty_selection(tmp_path, capsys):
    rows = px.results(tmp_path).summary()
    assert rows == []
    assert "no PHOENIX runs found" in capsys.readouterr().out


def test_result_summary_reports_shapes_and_config(scan, capsys):
    scan.get(0).summary()
    output = capsys.readouterr().out
    assert "scan_000" in output
    assert "gpscalar" in output
    assert "2x2" in output
    assert "--tmax" in output
    assert "absorber 0.5, zero" in output


def test_result_summary_lists_history_batches(tmp_path, capsys):
    path = _make_run(tmp_path, "results")
    batch = path / "matrices" / "000"
    batch.mkdir(parents=True)
    np.save(batch / "psi_0.1.npy", np.eye(2), allow_pickle=False)

    px.results(tmp_path).one().summary()
    output = capsys.readouterr().out
    assert "history" in output
    assert "1 frame(s) in 000: psi" in output


def test_to_dicts(scan):
    rows = scan.to_dicts()
    assert rows[0]["name"] == "scan_000"
    assert rows[0]["status"] == "complete"
    assert rows[0]["precision"] == "fp32"
    assert rows[0]["config"]["--tmax"] == ["2000"]


def test_to_dataframe_requires_pandas(scan, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pandas":
            raise ImportError("no pandas")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError):
        scan.to_dataframe()


def test_config_view_keeps_raw_cli_values(scan):
    config = scan.get(0).config
    assert config["g_c"] == ["6e-06"]
    assert config["--N"] == ["256", "256"]
    assert config["--tmax"] == ["2000"]
    assert "-headless" in config
    assert config["--system"] == ["gpscalar"]
    # These fixtures have no canonical runstring, so nothing is invented.
    assert "--L" not in config


def test_config_merges_the_canonical_runstring(tmp_path):
    path = _make_run(
        tmp_path,
        "results",
        runstring=(
            '--system gpscalar g_c 6e-06 --N 64 --L 10 12 '
            '--boundary "absorber 0.5" zero --tmax 500 --tstep 0.01'
        ),
    )
    (path / "pyphoenix.json").write_text(
        json.dumps(_sidecar(["--system", "gpscalar", "--tmax", "500"], path)),
        encoding="utf-8",
    )

    result = px.results(tmp_path).one()

    assert result.args == ["--system", "gpscalar", "--tmax", "500"]  # what was typed
    assert result.config["--tmax"] == ["500"]        # argv wins over the runstring
    assert result.config["--N"] == ["64"]            # resolved, never typed
    assert result.config["--L"] == ["10", "12"]
    assert result.config["--boundary"] == ["absorber 0.5", "zero"]
    assert result.config["--tstep"] == ["0.01"]
    assert result.config["g_c"] == ["6e-06"]         # system parameter from runstring
    # The merged view is searchable, and metadata-style queries still work.
    assert len(px.results(tmp_path).get(tstep="0.01")) == 1
    assert len(px.results(tmp_path).get(boundary="zero")) == 1


def test_config_without_a_sidecar_uses_the_runstring(tmp_path):
    _make_run(tmp_path, "results", runstring="--system gpscalar --N 32 32 --tmax 1")

    result = px.results(tmp_path).one()
    assert result.args[:2] == ["--system", "gpscalar"]
    assert result.config["--N"] == ["32", "32"]
    assert result.config["--tmax"] == ["1"]


def test_split_args_preserves_quoted_spaces_and_backslashes():
    from pyphoenix.results import _split_args

    tokens = _split_args(r'--path "C:\my results" --name x')
    assert tokens == ["--path", r"C:\my results", "--name", "x"]


def test_split_args_unescapes_quotes_and_backslashes():
    from pyphoenix.results import _split_args

    tokens = _split_args(r'--name "say \"hi\"" --path "C:\\tmp\\x" --empty ""')
    assert tokens == ["--name", 'say "hi"', "--path", r"C:\tmp\x", "--empty", ""]


def test_split_args_round_trips_the_spec_writer():
    from pyphoenix.results import _split_args
    from pyphoenix.runner import _quote_token

    args = [
        "--system", "gpscalar",
        "--name", "two words",
        "--tag", 'a"b',
        "--note", "cost #3",
        "--path", r"C:\my results",
        "--empty", "",
    ]
    line = " ".join(_quote_token(token) for token in args)
    assert _split_args(line) == args


def test_repeated_scalar_flag_is_last_wins():
    from pyphoenix.results import _config_from_args

    config = _config_from_args(["--tmax", "1.0", "--tmax", "0.5"])
    assert config["--tmax"] == ["0.5"]


def test_repeated_structured_flag_keeps_every_value():
    from pyphoenix.results import _config_from_args

    config = _config_from_args(
        ["--envelope", "pump", "load", "a.npy", "--envelope", "potential", "load", "b.npy"]
    )
    assert config["--envelope"] == ["pump", "load", "a.npy", "potential", "load", "b.npy"]


def test_appended_override_filters_on_the_effective_value(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    base = ["--system", "gpscalar", "--tmax", "1.0", "--N", "16", "16"]
    (root / "scan.spec.txt").write_text(
        " ".join([*base, "--tmax", "0.5"]) + "\n" + " ".join(base) + "\n",
        encoding="utf-8",
    )
    _make_run(root, "scan_000", created="2026-01-01T00:00:00Z")
    _make_run(root, "scan_001", created="2026-01-01T00:01:00Z")

    runs = px.results(root)
    assert runs.get(0).config["--tmax"] == ["0.5"]
    assert runs.get(tmax="1.0").one().name == "scan_001"
    assert runs.get(tmax="0.5").one().name == "scan_000"
