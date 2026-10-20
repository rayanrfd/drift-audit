"""Tests de experiments/criteria_audit.py (morceau 39, étape 1).

La logique (paires par critère, ordre des questions, temps en questions, Bonferroni,
résumés) est testée avec de faux tests de Richter, rapides et prévisibles. Un dernier test
lance les vrais tests de Richter (torch) sur de petites données.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from drift_audit.paths import PROJECT_ROOT


def _load():
    path = PROJECT_ROOT / "experiments" / "criteria_audit.py"
    spec = importlib.util.spec_from_file_location("criteria_audit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ca = _load()
NAMES = ["c1", "c2", "c3"]


def row(config, qid, values, judges=("j",), grid="g"):
    """Une ligne de scores d'alive-drift : values = valeurs des critères (None = N/A)."""
    criteria = dict(zip(NAMES, values))
    kept = [v for v in values if v is not None]
    return {"question_id": str(qid), "config": config, "judges": list(judges), "grid": grid,
            "criteria": criteria, "score": sum(kept) / len(kept) if kept else None}


def rows(config, table):
    """{qid: ligne} à partir de {qid: valeurs}."""
    return {q: row(config, q, v) for q, v in table.items()}


def write_scores(directory: Path, config: str, table: dict, **kw):
    directory.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row(config, q, v, **kw)) for q, v in table.items()]
    (directory / f"{config}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


class FakeRunners:
    """Faux tests : détecte à la moitié de la série si la moyenne baisse de plus de 0.2.

    Garde chaque appel pour vérifier ce que reçoit chaque test.
    """

    def __init__(self):
        self.calls = []

    def _detect(self, kind, x, y, alpha, seed):
        self.calls.append((kind, list(x), list(y), alpha, seed))
        if not x:
            return None
        mean = lambda v: sum(v) / len(v)
        flat = lambda m: [sum(r) / len(r) for r in m] if m and isinstance(m[0], list) else m
        drop = mean(flat(x)) - mean(flat(y))
        return max(1, len(x) // 2) if drop > 0.2 else None

    def criterion(self, x, y, alpha, seed):
        return self._detect("criterion", x, y, alpha, seed)

    def score(self, x, y, alpha, seed):
        return self._detect("score", x, y, alpha, seed)

    def phi_multi(self, X, Y, alpha, seed):
        return self._detect("phi_multi", X, Y, alpha, seed)

    def fusion_average(self, X, Y, alpha, seed):
        return self._detect("fusion_average", X, Y, alpha, seed)


# --- Statistiques -------------------------------------------------------------------------

def test_critere_h0_borne_basse_de_wilson():
    assert ca.h0_passes(12, 150) and not ca.h0_passes(13, 150)   # pré-enregistré : au plus 12/150
    assert ca.wilson(0, 150)[1] == pytest.approx(0.025, abs=5e-4)
    assert ca.h0_passes(0, 150)


def test_intervalle_bootstrap_apparie():
    low, high = ca.paired_ci([1, 1, 1, 1], [0, 0, 0, 0])
    assert low == high == -1.0
    low, high = ca.paired_ci([1, 0] * 50, [1, 0] * 50)
    assert low == high == 0.0


# --- Lecture et alignement ----------------------------------------------------------------

def test_lecture_et_alignement(tmp_path):
    write_scores(tmp_path, "R", {0: [1, 0, None], 1: [1, 1, 1], 2: [0, 0, 0]})
    write_scores(tmp_path, "N", {1: [0, 1, 1], 2: [0, 0, None]})
    data = {c: ca.load_scores(tmp_path, c) for c in ("R", "N")}
    ids, names = ca.align(data)
    assert ids == [1, 2] and names == NAMES                         # questions communes seulement


@pytest.mark.parametrize("bad, words", [
    ({"config": "X"}, "config 'X'"),
    ({"criteria": None}, "pas de critères"),
])
def test_lecture_refuse_une_ligne_fausse(tmp_path, bad, words):
    line = {**row("R", 0, [1, 1, 1]), **bad}
    (tmp_path / "R.jsonl").write_text(json.dumps(line) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=words):
        ca.load_scores(tmp_path, "R")


def test_lecture_refuse_une_question_en_double(tmp_path):
    line = json.dumps(row("R", 0, [1, 1, 1]))
    (tmp_path / "R.jsonl").write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="en double"):
        ca.load_scores(tmp_path, "R")


def test_alignement_refuse_deux_jurys(tmp_path):
    write_scores(tmp_path, "R", {0: [1, 1, 1]})
    write_scores(tmp_path, "N", {0: [1, 1, 1]}, judges=("autre",))
    with pytest.raises(ValueError, match="même jury"):
        ca.align({c: ca.load_scores(tmp_path, c) for c in ("R", "N")})


# --- Paires par critère, matrice remplie, temps en questions -----------------------------------

def test_paires_d_un_critere_et_positions():
    ref = rows("R", {0: [1, None, 1], 1: [0, 1, 1], 2: [1, 1, None], 3: [1, 0, 0]})
    cur = rows("N", {0: [1, 1, 1], 1: [None, 1, 1], 2: [0, 1, 1], 3: [0, 0, 0]})
    x, y, positions = ca.criterion_pairs(ref, cur, [3, 2, 1, 0], "c1")
    assert (x, y, positions) == ([1.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0, 1, 3])   # la question 1 a un N/A
    assert ca.question_time(2, positions) == 2       # 2e paire = 2e question parcourue
    assert ca.question_time(3, positions) == 4       # 3e paire = 4e question (la 3e a été sautée)
    assert ca.question_time(None, positions) is None


def test_matrice_remplie_na_vaut_un_demi():
    ref = rows("R", {0: [1, None, 0], 1: [None, None, None]})
    assert ca.filled_matrix(ref, [1, 0], NAMES) == [[0.5, 0.5, 0.5], [1.0, 0.5, 0.0]]


# --- Un run -------------------------------------------------------------------------------------

def campaign(n=40, drop_on=None):
    """R et N sur n questions ; N perd 1 -> 0 sur le critère `drop_on`."""
    ref = rows("R", {q: [1, 1, 1] for q in range(n)})
    cur = rows("N", {q: [0 if (drop_on == name) else 1 for name in NAMES] for q in range(n)})
    return ref, cur


def test_un_run_seuil_alpha_sur_k_et_bonferroni_est_le_premier_critere():
    ref, cur = campaign(drop_on="c2")
    fake = FakeRunners()
    result = ca.one_run(ref, cur, list(range(40)), NAMES, seed=7, runners=fake)
    assert result["per_criterion"] == {"c1": None, "c2": 20, "c3": None}
    assert result["global"]["bonferroni"] == 20
    criterion_calls = [c for c in fake.calls if c[0] == "criterion"]
    assert len(criterion_calls) == 3
    assert all(c[3] == pytest.approx(0.05 / 3) for c in criterion_calls)   # α/K pour chaque critère
    assert {c[4] for c in fake.calls} == {7}                               # même graine pour tous
    assert next(c for c in fake.calls if c[0] == "phi_multi")[3] == 0.05   # α pour les globaux


def test_un_run_permute_les_questions_avant_de_filtrer():
    # c1 n'a pas de valeur pour la question 0 : chaque critère doit suivre le MÊME ordre
    ref = rows("R", {q: [None if q == 0 else q / 10, q / 10, q / 10] for q in range(10)})
    cur = rows("N", {q: [q / 10] * 3 for q in range(10)})
    order = ca.permuted(list(range(10)), seed=3)
    fake = FakeRunners()
    ca.one_run(ref, cur, order, NAMES, seed=3, runners=fake)
    c1, c2 = [c for c in fake.calls if c[0] == "criterion"][:2]
    assert c2[1] == [q / 10 for q in order]                  # c2 : l'ordre permuté, complet
    assert c1[1] == [q / 10 for q in order if q != 0]        # c1 : le même ordre, sans la question 0


def test_le_score_saute_les_questions_sans_score():
    ref = rows("R", {0: [None, None, None], 1: [1, 1, 1], 2: [1, 1, 1], 3: [1, 1, 1]})
    cur = rows("N", {0: [0, 0, 0], 1: [0, 0, 0], 2: [0, 0, 0], 3: [0, 0, 0]})
    fake = FakeRunners()
    result = ca.one_run(ref, cur, [0, 1, 2, 3], NAMES, seed=0, runners=fake)
    score_call = next(c for c in fake.calls if c[0] == "score")
    assert len(score_call[1]) == 3                          # la question 0 (score null) est sautée
    assert result["global"]["score"] == 2                   # 1re paire gardée = 2e question


def test_bonferroni_prend_le_critere_qui_detecte_le_plus_tot():
    # c1 baisse sur 40 questions (détecté à la 20e) ; c3 baisse mais n'a de valeur que sur
    # les questions paires (20 paires : détecté à la 10e paire = 19e question).
    ref = rows("R", {q: [1, 1, 1 if q % 2 == 0 else None] for q in range(40)})
    cur = rows("N", {q: [0, 1, 0 if q % 2 == 0 else None] for q in range(40)})
    result = ca.one_run(ref, cur, list(range(40)), NAMES, seed=0, runners=FakeRunners())
    assert result["per_criterion"] == {"c1": 20, "c2": None, "c3": 19}
    assert result["global"]["bonferroni"] == 19


def test_les_permutations_suivent_leur_graine():
    ids = list(range(30))
    order = ca.permuted(ids, seed=5)
    assert sorted(order) == ids and order != ids and order == ca.permuted(ids, seed=5)
    ref = rows("R", {q: [q / 30] * 3 for q in ids})
    cur = rows("N", {q: [q / 30] * 3 for q in ids})
    fake = FakeRunners()
    ca.hypothesis(ref, cur, ids, NAMES, runs=2, seed0=4, runners=fake)
    first_c1 = [c for c in fake.calls if c[0] == "criterion"][::3]   # c1 de chaque run
    assert [c[4] for c in first_c1] == [4, 4, 5]                     # ordre des ids, puis graines 4 et 5
    assert first_c1[0][1] == [q / 30 for q in ids]
    assert first_c1[1][1] == [q / 30 for q in ca.permuted(ids, 4)]
    assert first_c1[2][1] == [q / 30 for q in ca.permuted(ids, 5)]


# --- Une hypothèse, l'analyse complète -----------------------------------------------------------

def test_hypothese_resume_et_compte_les_desigations_a_tort():
    ref, cur = campaign(drop_on="c3")
    out = ca.hypothesis(ref, cur, list(range(40)), NAMES, runs=5, seed0=0, runners=FakeRunners())
    c3 = out["per_criterion"]["c3"]
    assert c3["changed"] and c3["n_triggered"] == 5 and c3["delta"] == -1.0
    assert out["per_criterion"]["c1"]["n_triggered"] == 0
    assert out["any_criterion"]["n_with_any"] == 5
    assert out["global"]["bonferroni"]["n_triggered"] == 5


def test_analyse_et_commande(tmp_path, capsys):
    ref = {q: [1, 1, 1] for q in range(40)}
    write_scores(tmp_path / "s", "R", ref)
    write_scores(tmp_path / "s", "Rb", ref)
    write_scores(tmp_path / "s", "N", {q: [1, 0, 1] for q in range(40)})
    doc = ca.analyse(tmp_path / "s", "R", "Rb", "N", runs=4, seed0=0, runners=FakeRunners())
    assert doc["H0"]["any_criterion"]["n_with_any"] == 0 and doc["H0"]["any_criterion"]["h0_criterion_passes"]
    assert doc["H1"]["per_criterion"]["c2"]["changed"]
    assert not doc["H1"]["per_criterion"]["c1"]["changed"]
    assert doc["alpha_per_criterion"] == pytest.approx(0.05 / 3)


def test_refus_trois_configs_differentes(tmp_path):
    with pytest.raises(ValueError, match="trois configs différentes"):
        ca.analyse(tmp_path, "R", "R", "N", runs=1, seed0=0, runners=FakeRunners())


def test_n_ecrit_jamais_par_dessus_ni_dans_outputs_results(tmp_path):
    existing = tmp_path / "deja.json"
    existing.write_text("{}")
    with pytest.raises(ValueError, match="existe déjà"):
        ca.check_out_path(existing)
    with pytest.raises(ValueError, match="outputs/results"):
        ca.check_out_path(PROJECT_ROOT / "outputs" / "results" / "criteres_test_inexistant.json")
    assert ca.check_out_path(tmp_path / "nouveau.json") == (tmp_path / "nouveau.json").resolve()


# --- Les vrais tests de Richter (torch), sur de petites données ---------------------------------

def test_vrais_tests_de_richter_trouvent_le_critere_change(tmp_path):
    pytest.importorskip("torch")
    n = 300
    ref = {q: [1, 1, 1] for q in range(n)}
    write_scores(tmp_path, "R", ref)
    write_scores(tmp_path, "Rb", ref)
    write_scores(tmp_path, "N", {q: [1, 0, 1] for q in range(n)})      # c2 : oui -> non partout
    doc = ca.analyse(tmp_path, "R", "Rb", "N", runs=1, seed0=0)
    assert doc["H1"]["per_criterion"]["c2"]["changed"]
    assert not doc["H1"]["per_criterion"]["c1"]["changed"]
    assert not doc["H0"]["per_criterion"]["c2"]["changed"]
    assert doc["H1"]["global"]["score"]["id_order_detected_at"] is not None
