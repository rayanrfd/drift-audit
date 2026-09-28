"""Exécute le replay features sans OPENROUTER_API_KEY ni scispaCy."""

from __future__ import annotations

import json

import pytest

from drift_audit.replay_features import (
    load_aligned_feature_matrices,
    replay_healthbench_features,
    run_pipeline_a,
    write_replay,
)


def test_import_without_openrouter_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import importlib

    import drift_audit.replay_features as replay

    importlib.reload(replay)
    assert hasattr(replay, "replay_healthbench_features")


def test_load_aligned_and_pipeline_a(tmp_path) -> None:
    scores = tmp_path / "scores"
    responses = tmp_path / "responses"
    scores.mkdir()
    responses.mkdir()
    n, d = 40, 3
    for name, shift in (("a_hb", 0.1), ("a_bis_hb", 0.1), ("b_hb", 0.8)):
        score_lines = []
        resp_lines = []
        for i in range(n):
            features = [shift] * d
            score_lines.append(json.dumps({"id": i, "features": features}))
            resp_lines.append(json.dumps({"id": i, "response": "x" * 25}))
        (scores / f"{name}.jsonl").write_text("\n".join(score_lines) + "\n")
        (responses / f"{name}.jsonl").write_text("\n".join(resp_lines) + "\n")

    matrices, ids = load_aligned_feature_matrices(
        ("a_hb", "a_bis_hb", "b_hb"), scores, responses
    )
    assert len(ids) == n
    assert len(matrices[0][0]) == d

    h0 = run_pipeline_a(matrices[0], matrices[1], seed=0, batch_size=5)
    h1 = run_pipeline_a(matrices[0], matrices[2], seed=0, batch_size=5)
    assert h0["detected_at"] is None
    assert h1["detected_at"] is not None
    assert h1["lot"] == h1["detected_at"] // 5

    out = tmp_path / "rerun.json"
    result = replay_healthbench_features(
        scores_dir=scores, responses_dir=responses, seed=0, batch_size=5
    )
    write_replay(result, out)
    loaded = json.loads(out.read_text())
    assert loaded["h0"]["detected_at"] is None
    assert loaded["h1"]["detected_at"] is not None
    assert loaded["seed"] == 0
