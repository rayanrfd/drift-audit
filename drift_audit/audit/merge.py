"""merge.py — regles de fusion de martingales (Bharti et al., 2602.21479).

Toutes les fonctions prennent une liste de log-richesses individuelles au
temps t et renvoient la log-richesse fusionnee. Le calcul reste en espace log
de bout en bout : avec k flux dont certains peuvent atteindre exp(10), un
calcul naif en echelle lineaire deborderait.

Validite (corrige le 2026-10-20, morceau 39) :
  - moyenne et bonferroni : TOUJOURS valides. Une moyenne de martingales de
    test (memes donnees, memes instants) est une martingale de test, quelle
    que soit la dependance entre flux (linearite de l'esperance) ; et
    max / k <= moyenne. L'inegalite de Ville s'applique a la richesse fusionnee.
  - produit et equilibre : valides SEULEMENT si les flux sont independants
    (la moyenne d'un produit n'est le produit des moyennes que pour des
    quantites independantes). Contre-exemple : deux flux identiques, produit
    = W^2 ; W^2 >= 1/alpha revient a W >= 1/sqrt(alpha), soit jusqu'a
    sqrt(alpha) de fausses alarmes (22 % pour alpha = 0,05). L'ancienne phrase
    « le produit et la moyenne restent des martingales de test » etait fausse
    pour des flux dependants (criteres d'une meme reponse, features liees).

Regimes (Table 1 du papier, k grand et alpha petit) :
  - produit    : bon en regime dense (beaucoup de flux non-nuls)
  - moyenne    : bon en regime creux (quelques flux non-nuls)
  - equilibre  : min des deux bornes, sans connaitre le regime a l'avance
  - bonferroni : max des richesses / k, la reference standard
"""

import math

LOG_HALF = math.log(0.5)


def _logsumexp(values: list[float]) -> float:
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def merge_product(log_wealths: list[float]) -> float:
    """W_prod = prod(W_i)  ->  log W_prod = sum(log W_i). Flux independants seulement."""
    return sum(log_wealths)


def merge_average(log_wealths: list[float]) -> float:
    """W_ave = (1/k) * sum(W_i)."""
    return _logsumexp(log_wealths) - math.log(len(log_wealths))


def merge_balanced(log_wealths: list[float]) -> float:
    """W_balance = 0.5 * W_ave + 0.5 * W_prod. Contient le produit : flux independants seulement."""
    log_ave = merge_average(log_wealths)
    log_prod = merge_product(log_wealths)
    return _logsumexp([log_ave + LOG_HALF, log_prod + LOG_HALF])


def merge_bonferroni(log_wealths: list[float]) -> float:
    """W_bonf = (1/k) * max(W_i). La reference a battre."""
    return max(log_wealths) - math.log(len(log_wealths))


MERGE_RULES = {
    "product": merge_product,
    "average": merge_average,
    "balanced": merge_balanced,
    "bonferroni": merge_bonferroni,
}
