"""Tests de experiments/criteria_synthetic.py (morceau 39, étape 2).

On vérifie d'abord que les données fabriquées ressemblent à nos campagnes (taux de oui et de
N/A, N/A qui changent d'un côté à l'autre, critères liés), puis la logique des verdicts avec
de faux tests de Richter, et enfin un petit run avec les vrais (torch).
"""

from __future__ import annotations

import importlib.util
import functools
import itertools
import math

import pytest

from drift_audit.paths import PROJECT_ROOT
from test_criteria_audit import FakeRunners


def _load():
    path = PROJECT_ROOT / "experiments" / "criteria_synthetic.py"
    spec = importlib.util.spec_from_file_location("criteria_synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cs = _load()
NAMES = [name for name, _, _ in cs.RATES]


@functools.lru_cache(maxsize=1)
def big():
    """Un grand jeu sans changement, pour mesurer les taux (lent à fabriquer : une seule fois)."""
    return cs.make_dataset(seed=1, n_questions=8000)


def share(rows, name, value):
    vals = [r["criteria"][name] for r in rows.values()]
    return sum(v == value for v in vals) / len(vals)


# --- Les données fabriquées ressemblent à nos campagnes ---------------------------------------

def test_taux_de_oui_parmi_les_reponses_applicables():
    ref, cur, _ = big()
    for name, _, p_yes in cs.RATES:
        for rows in (ref, cur):
            applicable = [r["criteria"][name] for r in rows.values() if r["criteria"][name] is not None]
            if len(applicable) > 1000:
                assert sum(applicable) / len(applicable) == pytest.approx(p_yes, abs=0.03), name


def test_taux_de_na_et_na_qui_changent_d_un_cote_a_l_autre():
    ref, cur, _ = big()
    for name, p_na, _ in cs.RATES:
        expected = p_na * (1 - cs.NA_FLIP) + (1 - p_na) * cs.NA_FLIP if p_na > 0.01 else p_na
        assert share(ref, name, None) == pytest.approx(expected, abs=0.02), name
    differ = sum((ref[q]["criteria"][n] is None) != (cur[q]["criteria"][n] is None)
                 for q in ref for n in NAMES) / (len(ref) * len(NAMES))
    assert differ == pytest.approx(0.05, abs=0.01)            # mesuré entre L et L_bis : 0,051


def test_les_criteres_d_une_reponse_sont_lies():
    ref, _, _ = big()
    corrs = []
    for a, b in itertools.combinations(NAMES, 2):
        pairs = [(r["criteria"][a], r["criteria"][b]) for r in ref.values()
                 if r["criteria"][a] is not None and r["criteria"][b] is not None]
        xa, xb = [p[0] for p in pairs], [p[1] for p in pairs]
        ma, mb = sum(xa) / len(xa), sum(xb) / len(xb)
        sa = math.sqrt(sum((x - ma) ** 2 for x in xa) / len(xa))
        sb = math.sqrt(sum((x - mb) ** 2 for x in xb) / len(xb))
        corrs.append(sum((x - ma) * (y - mb) for x, y in pairs) / len(pairs) / (sa * sb))
    assert 0.05 < sum(corrs) / len(corrs) < 0.25               # mesuré dans nos données : 0,13


def test_le_changement_ne_touche_que_le_critere_choisi():
    ref, cur, _ = cs.make_dataset(seed=2, n_questions=6000, shift=0.15, shift_criterion=5)
    for i, (name, _, p_yes) in enumerate(cs.RATES, start=1):
        applicable = [r["criteria"][name] for r in cur.values() if r["criteria"][name] is not None]
        target = p_yes - 0.15 if i == 5 else p_yes
        assert sum(applicable) / len(applicable) == pytest.approx(target, abs=0.03), name


def test_meme_graine_memes_donnees():
    assert cs.make_dataset(seed=3, n_questions=50) == cs.make_dataset(seed=3, n_questions=50)
    assert cs.make_dataset(seed=3, n_questions=50) != cs.make_dataset(seed=4, n_questions=50)


# --- Les verdicts du pré-enregistrement (§7) ----------------------------------------------------

def fake_result(designated=(), global_hits=()):
    return {"per_criterion": {n: (100 if n in designated else None) for n in NAMES},
            "global": {m: (100 if m in global_hits else None)
                       for m in ("score", "bonferroni", "phi_multi", "fusion_average")}}


def test_verdict_sans_changement():
    results = [fake_result()] * 91 + [fake_result(designated=[NAMES[2]])] * 9
    out = cs.summarize(results, NAMES, None)
    assert out["datasets_with_wrong_designation"] == 9 and out["validation_passes"]
    results = [fake_result()] * 90 + [fake_result(designated=[NAMES[2]])] * 10
    assert not cs.summarize(results, NAMES, None)["validation_passes"]      # 10/100 : borne basse 5,5 %
    results = [fake_result()] * 90 + [fake_result(global_hits=["phi_multi"])] * 10
    out = cs.summarize(results, NAMES, None)
    assert not out["global_methods_pass_h0"]["phi_multi"] and not out["validation_passes"]


def test_verdict_un_critere_change():
    c5 = NAMES[4]
    results = [fake_result(designated=[c5])] * 90 + [fake_result()] * 10
    out = cs.summarize(results, NAMES, 5)
    assert out["changed_found_rate"] == 0.90 and out["datasets_with_wrong_designation"] == 0
    assert out["validation_passes"]
    results = [fake_result(designated=[c5])] * 89 + [fake_result()] * 11
    assert not cs.summarize(results, NAMES, 5)["validation_passes"]         # trouvé 89 % < 90 %
    results = [fake_result(designated=[c5, NAMES[0]])] * 10 + [fake_result(designated=[c5])] * 90
    assert not cs.summarize(results, NAMES, 5)["validation_passes"]         # 10 désignations à tort


# --- Les jeux, avec de faux tests puis les vrais -------------------------------------------------

def test_jeux_avec_faux_tests():
    found = cs.run_datasets(4, 200, shift=0.6, shift_criterion=1, runners=FakeRunners())
    assert all(r["per_criterion"][NAMES[0]] is not None for r in found)
    nothing = cs.run_datasets(4, 200, shift=0.0, shift_criterion=None, runners=FakeRunners())
    assert all(t is None for r in nothing for t in r["per_criterion"].values())


@pytest.mark.parametrize("args, words", [
    (["--shift", "0.15"], "--shift-criterion"),
    (["--shift", "0", "--shift-criterion", "5"], "--shift-criterion"),
    (["--shift", "0.15", "--shift-criterion", "9"], "entre 1 et 8"),
])
def test_commande_refuse(tmp_path, capsys, args, words):
    assert cs.main([*args, "--out", str(tmp_path / "o.json")]) == 2
    assert words in capsys.readouterr().out


def test_vrais_tests_sur_un_jeu_fabrique(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "v.json"
    code = cs.main(["--datasets", "1", "--questions", "400", "--shift", "0.5",
                    "--shift-criterion", "1", "--out", str(out)])
    assert code in (0, 1)                                    # 1 jeu : on vérifie que tout tourne
    import json
    doc = json.loads(out.read_text())
    assert doc["per_criterion"][NAMES[0]] == 1               # un gros changement est trouvé
