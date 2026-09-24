"""Direction bootstrap et run Richter clinique, sans OPENROUTER_API_KEY."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from drift_audit.config import AUDIT_BATCH_SIZE, DATA_DIR
from drift_audit.direction import direction_stats
from drift_audit.evaluate_clinical import write_synthetic_clinical
from experiments.phase3_clinical import (
    DEFAULT_OUT_DIR,
    format_pair_line,
    run_clinical_audit,
)


def test_direction_import_without_openrouter_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import importlib

    import drift_audit.direction as direction
    import experiments.phase3_clinical as phase3

    importlib.reload(direction)
    importlib.reload(phase3)
    assert hasattr(direction, "direction_stats")
    assert hasattr(phase3, "run_clinical_audit")


def test_direction_shift_ci_excludes_zero() -> None:
    ref = [0.50 + 0.004 * i for i in range(80)]
    cur = [value - 0.18 + ((i % 7) - 3) * 0.01 for i, value in enumerate(ref)]
    stats = direction_stats(ref, cur, n_boot=500, seed=0)
    assert stats["delta"] == pytest.approx(-0.18, abs=0.02)
    assert stats["ci95"][1] < 0
    assert stats["ci95"][0] < stats["ci95"][1]


def test_direction_no_shift_ci_contains_zero() -> None:
    scores = [0.1, 0.4, 0.7, 0.9] * 20
    stats = direction_stats(scores, scores, n_boot=400, seed=1)
    assert stats["delta"] == pytest.approx(0.0)
    assert stats["ci95"][0] <= 0.0 <= stats["ci95"][1]


def test_phase3_h1_detects_and_writes_outside_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scores_dir = tmp_path / "scores"
    out_dir = tmp_path / "audit"
    write_synthetic_clinical(scores_dir, n=120, h1_shift=0.25, noise_std=0.01)
    payload = run_clinical_audit(
        scores_dir=scores_dir,
        out_dir=out_dir,
        run_id="unit",
        torch_seed=0,
        overwrite=True,
        verbose=False,
    )
    out_path = out_dir / "audit_unit.json"
    assert out_path.exists()
    assert DATA_DIR / "results" not in out_path.parents
    loaded = json.loads(out_path.read_text())
    assert loaded["h1"]["detected"] is True
    assert loaded["h1"]["lot"] == loaded["h1"]["detected_at"] // AUDIT_BATCH_SIZE
    assert loaded["h1"]["direction"]["delta"] < 0
    assert payload["h0"]["detected"] is False
    printed = capsys.readouterr().out
    assert "détecté=non" in printed
    assert "détecté=oui" in printed
    assert "H1" in format_pair_line("H1", payload["h1"])


def test_default_out_dir_is_not_official_results() -> None:
    official = DATA_DIR / "results"
    assert DEFAULT_OUT_DIR.resolve() != official.resolve()
    assert "outputs/results" not in str(DEFAULT_OUT_DIR)
