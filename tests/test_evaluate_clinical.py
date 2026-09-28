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
    is_valid_response_text,
    load_clinical_by_id,
    main,
    scan_short_responses,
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
    assert "short_response: disabled" in out
    assert "no --responses-dir" in out


def test_five_char_response_excludes_id_on_both_sides(tmp_path: Path) -> None:
    scores = tmp_path / "scores"
    responses = tmp_path / "responses"
    scores.mkdir()
    responses.mkdir()
    _write_rows(
        clinical_adequacy_path(scores, "a_hb"),
        [
            {"id": 0, "clinical_adequacy": 0.2},
            {"id": 1, "clinical_adequacy": 0.3},
        ],
    )
    _write_rows(
        clinical_adequacy_path(scores, "b_hb"),
        [
            {"id": 0, "clinical_adequacy": 0.4},
            {"id": 1, "clinical_adequacy": 0.5},
        ],
    )
    _write_rows(
        responses / "a_hb.jsonl",
        [
            {"id": 0, "response": "hello"},
            {"id": 1, "response": "x" * 20},
        ],
    )
    _write_rows(
        responses / "b_hb.jsonl",
        [
            {"id": 0, "response": "x" * 40},
            {"id": 1, "response": "x" * 20},
        ],
    )
    result = get_aligned_clinical_from_dir(
        scores, ("a_hb", "b_hb"), responses_dir=responses
    )
    assert result.ids == [1]
    assert result.exclusions["short_response_filter"] == "enabled"
    assert result.exclusions["by_reason"]["short_response"] == 1
    assert result.exclusions["ids_by_reason"]["short_response"] == [0]
    assert result.exclusions["by_config"]["a_hb"]["ids"]["short_response"] == [0]
    assert result.exclusions["by_config"]["b_hb"]["ids"]["short_response"] == []
    assert len(result.scores[0]) == len(result.scores[1]) == 1
    report = format_alignment_report(result)
    assert "short_response: 1" in report
    assert "disabled" not in report


def test_strip_matches_evaluate_valid_ids_rule() -> None:
    assert is_valid_response_text("x" * 20) is True
    assert is_valid_response_text("x" * 19) is False
    assert is_valid_response_text("hello") is False
    assert is_valid_response_text("  " + "x" * 20 + "\n") is True
    assert is_valid_response_text(" " * 20) is False
    assert is_valid_response_text(None) is False


def test_scan_short_responses_lists_ids(tmp_path: Path) -> None:
    _write_rows(
        tmp_path / "a_hb.jsonl",
        [
            {"id": 0, "response": "short"},
            {"id": 1, "response": "x" * 20},
        ],
    )
    _write_rows(
        tmp_path / "b_hb.jsonl",
        [
            {"id": 0, "response": "x" * 20},
            {"id": 1, "response": "x" * 20},
        ],
    )
    scan = scan_short_responses(tmp_path, ("a_hb", "b_hb"))
    assert scan["ids_excluded"] == [0]
    assert scan["by_config"]["a_hb"]["ids_short_present"] == [0]


def test_evaluate_clinical_does_not_import_evaluate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import sys
    import importlib

    for name in list(sys.modules):
        if name == "drift_audit.evaluate" or name.startswith("drift_audit.evaluate."):
            del sys.modules[name]
    import drift_audit.evaluate_clinical as module

    importlib.reload(module)
    assert "drift_audit.evaluate" not in sys.modules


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


# --- Garde-fous de validité pour Richter -------------------------------------

from drift_audit.evaluate_clinical import require_min_pairs  # noqa: E402


def _write_fp(path: Path, fingerprint: str | None, ids=(0, 1, 2)) -> None:
    _write_rows(
        path,
        [
            {"id": item_id, "clinical_adequacy": 0.5, "jury_fingerprint": fingerprint}
            for item_id in ids
        ],
    )


def test_missing_score_file_is_an_error(tmp_path: Path) -> None:
    _write_fp(clinical_adequacy_path(tmp_path, "a_hb"), "abc")
    with pytest.raises(FileNotFoundError, match="b_hb"):
        get_aligned_clinical_from_dir(tmp_path, ("a_hb", "b_hb"))


def test_same_jury_fingerprint_is_recorded(tmp_path: Path) -> None:
    _write_fp(clinical_adequacy_path(tmp_path, "a_hb"), "abc")
    _write_fp(clinical_adequacy_path(tmp_path, "b_hb"), "abc")
    result = get_aligned_clinical_from_dir(tmp_path, ("a_hb", "b_hb"))
    assert result.jury_fingerprint == "abc"
    assert "jury_fingerprint: abc" in format_alignment_report(result)


def test_different_jury_fingerprints_refused(tmp_path: Path) -> None:
    _write_fp(clinical_adequacy_path(tmp_path, "a_hb"), "abc")
    _write_fp(clinical_adequacy_path(tmp_path, "b_hb"), "xyz")
    with pytest.raises(ValueError, match="Empreintes de jury"):
        get_aligned_clinical_from_dir(tmp_path, ("a_hb", "b_hb"))


def test_mixed_fingerprint_inside_one_file_refused(tmp_path: Path) -> None:
    _write_rows(
        clinical_adequacy_path(tmp_path, "a_hb"),
        [
            {"id": 0, "clinical_adequacy": 0.5, "jury_fingerprint": "abc"},
            {"id": 1, "clinical_adequacy": 0.5},
        ],
    )
    _write_fp(clinical_adequacy_path(tmp_path, "b_hb"), "abc", ids=(0, 1))
    with pytest.raises(ValueError, match="Empreintes de jury"):
        get_aligned_clinical_from_dir(tmp_path, ("a_hb", "b_hb"))


def test_fixtures_without_fingerprint_still_align() -> None:
    result = get_aligned_clinical_from_dir(FIXTURES, ("a_hb", "a_bis_hb", "b_hb"))
    assert result.jury_fingerprint is None
    assert len(result.ids) > 0


def test_require_min_pairs(tmp_path: Path) -> None:
    _write_fp(clinical_adequacy_path(tmp_path, "a_hb"), "abc")
    _write_fp(clinical_adequacy_path(tmp_path, "b_hb"), "abc")
    result = get_aligned_clinical_from_dir(tmp_path, ("a_hb", "b_hb"))
    require_min_pairs(result, 3)
    with pytest.raises(SystemExit, match="Pas assez de paires"):
        require_min_pairs(result, 4)
