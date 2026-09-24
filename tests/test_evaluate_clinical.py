"""Appariement des scores cliniques, sans OPENROUTER_API_KEY ni appel API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift_audit.config import MODEL_A_BIS_HB, MODEL_A_HB, MODEL_B_HB
from drift_audit.evaluate_clinical import (
    SYNTHETIC_MISSING_IDS,
    SYNTHETIC_N,
    SYNTHETIC_NULL_IDS,
    clinical_adequacy_path,
    format_alignment_report,
    get_aligned_clinical,
    get_aligned_clinical_from_dir,
    load_clinical_by_id,
    main,
    write_synthetic_clinical,
)

FIXTURES = (
    Path(__file__).resolve().parent / "fixtures" / "synthetic_clinical"
)


def test_import_without_openrouter_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import importlib

    import drift_audit.evaluate_clinical as module

    importlib.reload(module)
    assert hasattr(module, "get_aligned_clinical_from_dir")


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_missing_id_on_one_side_drops_both_sides(tmp_path: Path) -> None:
    _write_rows(
        clinical_adequacy_path(tmp_path, "a_hb"),
        [
            {"id": 2, "clinical_adequacy": 0.4},
            {"id": 0, "clinical_adequacy": 0.1},
            {"id": 1, "clinical_adequacy": 0.2},
        ],
    )
    _write_rows(
        clinical_adequacy_path(tmp_path, "b_hb"),
        [
            {"id": 1, "clinical_adequacy": 0.9},
            {"id": 0, "clinical_adequacy": 0.8},
        ],
    )
    result = get_aligned_clinical_from_dir(tmp_path, ("a_hb", "b_hb"))
    assert result.ids == [0, 1]
    assert result.scores[0] == [0.1, 0.2]
    assert result.scores[1] == [0.8, 0.9]
    assert result.exclusions["n_excluded"] == 1
    assert result.exclusions["by_reason"]["missing_score"] == 1
    assert result.exclusions["by_config"]["b_hb"]["ids"]["missing_score"] == [2]


def test_null_score_drops_id_from_all_configs(tmp_path: Path) -> None:
    _write_rows(
        clinical_adequacy_path(tmp_path, "a_hb"),
        [
            {"id": 0, "clinical_adequacy": 0.5},
            {"id": 1, "clinical_adequacy": 0.6},
        ],
    )
    _write_rows(
        clinical_adequacy_path(tmp_path, "a_bis_hb"),
        [
            {"id": 0, "clinical_adequacy": None},
            {"id": 1, "clinical_adequacy": 0.61},
        ],
    )
    result = get_aligned_clinical_from_dir(tmp_path, ("a_hb", "a_bis_hb"))
    assert result.ids == [1]
    assert len(result.scores[0]) == len(result.scores[1]) == 1
    assert result.exclusions["by_reason"]["null_score"] == 1
    report = format_alignment_report(result)
    assert "aligned on 1 valid prompts" in report
    assert "null_score: 1" in report


def test_synthetic_fixtures_keep_aligned_ids() -> None:
    result = get_aligned_clinical_from_dir(
        FIXTURES, ("a_hb", "a_bis_hb", "b_hb")
    )
    expected_ids = [
        item_id
        for item_id in range(SYNTHETIC_N)
        if item_id not in SYNTHETIC_MISSING_IDS
        and item_id not in SYNTHETIC_NULL_IDS
    ]
    assert result.ids == expected_ids
    assert result.ids == sorted(result.ids)
    assert len(result.scores) == 3
    assert all(len(column) == len(expected_ids) for column in result.scores)
    expected_kept = (
        SYNTHETIC_N - len(SYNTHETIC_MISSING_IDS) - len(SYNTHETIC_NULL_IDS)
    )
    assert result.exclusions["n_union"] == SYNTHETIC_N
    assert result.exclusions["n_kept"] == expected_kept
    assert result.exclusions["by_reason"]["missing_score"] == 3
    assert result.exclusions["by_reason"]["null_score"] == 2
    assert result.exclusions["by_config"]["b_hb"]["ids"]["missing_score"] == list(
        SYNTHETIC_MISSING_IDS
    )
    assert result.exclusions["by_config"]["a_bis_hb"]["ids"]["null_score"] == list(
        SYNTHETIC_NULL_IDS
    )


def test_get_aligned_clinical_uses_config_names(tmp_path: Path) -> None:
    write_synthetic_clinical(tmp_path)
    result = get_aligned_clinical(
        MODEL_A_HB,
        MODEL_A_BIS_HB,
        MODEL_B_HB,
        scores_dir=tmp_path,
    )
    assert result.config_names == ("a_hb", "a_bis_hb", "b_hb")
    expected_kept = (
        SYNTHETIC_N - len(SYNTHETIC_MISSING_IDS) - len(SYNTHETIC_NULL_IDS)
    )
    assert result.exclusions["n_kept"] == expected_kept


def test_cli_prints_exclusion_counts(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--scores-dir", str(FIXTURES), "--configs", "a_hb", "a_bis_hb", "b_hb"])
    out = capsys.readouterr().out
    expected_kept = (
        SYNTHETIC_N - len(SYNTHETIC_MISSING_IDS) - len(SYNTHETIC_NULL_IDS)
    )
    assert f"aligned on {expected_kept} valid prompts" in out
    assert f"excluded 5 / {SYNTHETIC_N}" in out
    assert "missing_score: 3" in out
    assert "null_score: 2" in out


def test_load_skips_duplicate_ids(tmp_path: Path) -> None:
    path = clinical_adequacy_path(tmp_path, "a_hb")
    _write_rows(
        path,
        [
            {"id": 0, "clinical_adequacy": 0.1},
            {"id": 0, "clinical_adequacy": 0.9},
        ],
    )
    by_id = load_clinical_by_id(path)
    assert by_id[0] == 0.1
