"""Exécute fpr_permutation sans OPENROUTER_API_KEY ni scores réels."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from drift_audit.paths import PROJECT_ROOT


def _load_module():
    path = PROJECT_ROOT / "experiments" / "fpr_permutation.py"
    spec = importlib.util.spec_from_file_location("fpr_permutation", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_import_without_openrouter_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    mod = _load_module()
    assert "drift_audit.evaluate" not in sys.modules or hasattr(mod, "run_permutations")
    assert hasattr(mod, "run_permutations")
    assert hasattr(mod, "default_out_path")


def test_default_out_path_keeps_test1_name() -> None:
    mod = _load_module()
    test1 = mod.default_out_path("formality", "a", "a_bis", "b")
    assert test1.name == "fpr_summary.json"
    other = mod.default_out_path("features", "a_hb", "a_bis_hb", "b_hb")
    assert other.name != "fpr_summary.json"
    assert "features" in other.name
    assert "a_hb" in other.name


def test_figure_paths_do_not_reuse_test1_stems() -> None:
    mod = _load_module()
    test1 = mod.figure_paths(mod.RESULTS_DIR / "fpr_summary.json")
    assert test1["trajectories"].name == "fpr_trajectories.png"
    hb = mod.figure_paths(mod.RESULTS_DIR / "fpr_healthbench_features.json")
    assert hb["trajectories"].name == "fpr_healthbench_features_trajectories.png"
    assert hb["wealth_hist"].name != "fpr_wealth_hist.png"


def test_clinical_default_out_is_not_official_summary() -> None:
    mod = _load_module()
    path = mod.default_out_path("clinical", "a_hb", "a_bis_hb", "b_hb")
    assert path.name != "fpr_summary.json"
    assert path.parts[-3:] == ("tests", "results", path.name)
    assert "fpr_summary.json" not in str(path)


def test_score_file_records_hash_clinical(tmp_path: Path) -> None:
    from drift_audit.evaluate_clinical import write_synthetic_clinical
    from drift_audit.storage import file_hash

    write_synthetic_clinical(tmp_path, n=30)
    mod = _load_module()
    records = mod.score_file_records(
        "clinical", ("a_hb", "a_bis_hb", "b_hb"), tmp_path
    )
    path = tmp_path / "a_hb_clinical_adequacy.jsonl"
    assert records["a_hb"]["path"] == str(path)
    assert records["a_hb"]["hash"] == file_hash(path)
    assert records["b_hb"]["hash"] is not None


def test_score_file_records_configs_only_clinical(tmp_path: Path) -> None:
    # Formalité (Test 1) : mêmes clés qu'avant le registre, pas de "configs".
    mod = _load_module()
    formality = mod.score_file_records("formality", ("a", "a_bis", "b"))
    assert all(set(r) == {"path", "hash"} for r in formality.values())
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "b_hb_clinical_adequacy.jsonl").write_text(
        json.dumps({"id": 0, "clinical_adequacy": 0.5, "config": "M"}) + "\n",
        encoding="utf-8",
    )
    clinical = mod.score_file_records("clinical", ("b_hb",), scores)
    assert clinical["b_hb"]["configs"] == ["M"]


def test_clinical_refuses_outputs_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_module()
    official = mod.RESULTS_DIR / "fpr_clinical_a_hb_vs_b_hb.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fpr_permutation.py",
            "--score-source",
            "clinical",
            "--ref",
            "a_hb",
            "--h0",
            "a_bis_hb",
            "--h1",
            "b_hb",
            "--out",
            str(official),
            "--scores-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit, match="outputs/results"):
        mod.main()


def test_clinical_main_writes_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from drift_audit.evaluate_clinical import write_synthetic_clinical

    scores = tmp_path / "scores"
    out = tmp_path / "out" / "fpr_clinical.json"
    write_synthetic_clinical(scores, n=50, h1_shift=0.3, noise_std=0.01)
    mod = _load_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fpr_permutation.py",
            "--score-source",
            "clinical",
            "--ref",
            "a_hb",
            "--h0",
            "a_bis_hb",
            "--h1",
            "b_hb",
            "--runs",
            "1",
            "--seed0",
            "0",
            "--scores-dir",
            str(scores),
            "--out",
            str(out),
            "--fig-dir",
            str(tmp_path / "out"),
        ],
    )
    mod.main()
    payload = json.loads(out.read_text())
    assert payload["config"]["score_source"] == "clinical"
    assert payload["config"]["score_files"]["a_hb"]["hash"]
    assert payload["config"]["n_runs"] == 1
    assert "outputs/results" not in str(out)
    # scores venus d'ailleurs : pas de modèle mistral / dolphin inventé
    for key in ("model_a", "model_a_bis", "model_b"):
        assert payload["config"][key] is None
        assert payload["config"][f"{key}_system_prompt"] is None
    assert "--scores-dir" in payload["config"]["models_note"]
    assert payload["config"]["score_files"]["a_hb"]["configs"] == []  # fixtures : pas de champ config


def test_run_permutations_1d_and_2d() -> None:
    mod = _load_module()
    n = 50
    sx_1d = [0.2] * n
    sy_1d = [0.2] * n
    res_1d = mod.run_permutations(sx_1d, sy_1d, n_runs=2, label="H0-1d", seed0=0)
    assert len(res_1d) == 2
    assert res_1d[0]["seed"] == 0
    assert res_1d[1]["seed"] == 1
    assert res_1d[0]["detected_at"] is None

    sx_2d = [[0.1, 0.1]] * n
    sy_2d = [[0.9, 0.9]] * n
    res_2d = mod.run_permutations(sx_2d, sy_2d, n_runs=2, label="H1-2d", seed0=0)
    assert len(res_2d) == 2
    assert all("history" in row and row["history"] for row in res_2d)


def test_main_blocks_existing_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_module()
    out = tmp_path / "fpr_healthbench_features.json"
    out.write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fpr_permutation.py",
            "--score-source",
            "features",
            "--ref",
            "a_hb",
            "--h0",
            "a_bis_hb",
            "--h1",
            "b_hb",
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit, match="--overwrite"):
        mod.main()
    assert out.read_text() == "{}"
