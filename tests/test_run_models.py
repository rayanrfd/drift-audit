"""Modèles écrits dans les JSON de résultats : jamais un modèle inventé.

Bug corrigé : fpr_permutation recopiait les modèles mistral / dolphin du
registre pour des scores venus d'alive-drift (gpt-4.1-mini, Luna...), parce que
les fichiers s'y appellent a_hb, a_bis_hb, b_hb. Aucun appel réseau, pas de torch.
"""

from __future__ import annotations

import json

import pytest

from drift_audit.config import CONFIGS_BY_NAME, run_models
from drift_audit.storage import distinct_values


def test_scores_externes_aucun_modele_ecrit():
    out = run_models("a_hb", "a_bis_hb", "b_hb", external_scores=True)
    for key in ("model_a", "model_a_bis", "model_b"):
        assert out[key] is None
        assert out[f"{key}_system_prompt"] is None
    assert "--scores-dir" in out["models_note"]
    assert "mistral" not in json.dumps(out)


def test_scores_externes_noms_hors_registre_acceptes():
    # alive-drift peut un jour écrire d'autres noms : pas de KeyError
    out = run_models("L", "L_bis", "M", external_scores=True)
    assert out["model_b"] is None


def test_scores_de_drift_audit_modeles_du_registre():
    out = run_models("a", "a_bis", "b", external_scores=False)
    assert out["model_a"] == CONFIGS_BY_NAME["a"].model_id
    assert out["model_a_bis_system_prompt"] == CONFIGS_BY_NAME["a_bis"].system_prompt
    assert out["model_b"] == CONFIGS_BY_NAME["b"].model_id
    assert "models_note" not in out


def test_scores_de_drift_audit_nom_inconnu_refuse():
    with pytest.raises(KeyError):
        run_models("a", "a_bis", "inconnu", external_scores=False)


def test_distinct_values_lit_le_champ_config(tmp_path):
    path = tmp_path / "b_hb_clinical_adequacy.jsonl"
    rows = [{"id": 0, "config": "M"}, {"id": 1, "config": "M"}, {"id": 2},
            {"id": 3, "config": None}, {"id": 4, "config": "C"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert distinct_values(path, "config") == ["C", "M"]


def test_distinct_values_fichier_absent(tmp_path):
    assert distinct_values(tmp_path / "absent.jsonl", "config") == []
