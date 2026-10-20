"""Tests des règles de fusion (merge.py) : ce qui les rend valides ou non (morceau 39, étape 3).

Pas de torch : les règles ne font que combiner des log-richesses.
"""

from __future__ import annotations

import math
import random

import pytest

from drift_audit.audit.merge import MERGE_RULES

LOG20 = math.log(20)


def test_moyenne_et_bonferroni_en_log():
    # richesses 2, 30, 1 : moyenne 11, max / 3 = 10, produit 60
    logs = [math.log(2), math.log(30), math.log(1)]
    assert math.exp(MERGE_RULES["average"](logs)) == pytest.approx(11)
    assert math.exp(MERGE_RULES["bonferroni"](logs)) == pytest.approx(10)
    assert math.exp(MERGE_RULES["product"](logs)) == pytest.approx(60)


def test_bonferroni_jamais_au_dessus_de_la_moyenne():
    # max / k <= moyenne : bonferroni ne peut pas déclencher plus souvent que average
    rng = random.Random(0)
    for _ in range(1000):
        logs = [rng.uniform(-5, 6) for _ in range(rng.randint(1, 8))]
        assert MERGE_RULES["bonferroni"](logs) <= MERGE_RULES["average"](logs) + 1e-12


def test_produit_de_deux_flux_identiques_abaisse_le_seuil():
    # Deux flux identiques : le produit vaut W², il dépasse 20 dès que W dépasse √20 ≈ 4,5.
    # Ville ne garantit alors plus que 1/4,5 ≈ 22 % de fausses alarmes : pas 5 %.
    w = math.log(4.6)
    assert MERGE_RULES["product"]([w, w]) >= LOG20          # le produit déclenche
    assert MERGE_RULES["average"]([w, w]) < LOG20           # la moyenne non (elle vaut 4,6)
    # balanced = moitié moyenne + moitié produit : gonflé par le produit (12,9 au lieu de 4,6)
    assert MERGE_RULES["balanced"]([w, w]) > MERGE_RULES["average"]([w, w])
