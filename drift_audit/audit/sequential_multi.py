"""audit_multi.py — variantes multidimensionnelles du test d'audit.

Deux strategies pour aboutir a UN verdict global a partir de d comportements :

  audit_multi   : un seul phi sur les d features (Richter, annexe C.5).
                  Une richesse, un seuil. Le reseau combine les dimensions
                  en interne.

  audit_merged  : k flux separes, k phi, k richesses, fusionnees par une
                  regle de merge.py (Bharti et al.). Chaque flux peut etre
                  scalaire (d_i = 1) ou multidimensionnel (d_i > 1).

Dans les deux cas l'ordre des operations est identique a audit.py et
critique : on parie avec phi tel qu'il est, on met a jour la richesse, on
teste le seuil, et SEULEMENT ENSUITE phi apprend sur le lot ecoule.
Entrainer phi sur le lot avant de parier dessus casserait l'independance
entre W_{t-1} et S_t, et avec elle la garantie de Ville.
"""

import math

import torch

from drift_audit.config import ALPHA, AUDIT_BATCH_SIZE, AUDIT_EPS, PHI_EPOCHS, PHI_LR
from drift_audit.audit.merge import merge_balanced
from drift_audit.audit.phi import PhiMulti
from drift_audit.audit.train_phi import train_phi, vectors_to_tensor


def _log_betting_score(phi, b: torch.Tensor, bp: torch.Tensor, eps: float) -> float:
    """log S_t pour un lot, calcule sans toucher a phi."""
    phi.eval()
    with torch.no_grad():
        factors = (1 + phi(b) - phi(bp)) / math.exp(eps)
        return torch.log(factors).sum().item()


def audit_multi(
    vectors_m: list[list[float]],
    vectors_mp: list[list[float]],
    phi: PhiMulti,
    alpha: float = ALPHA,
    eps: float = AUDIT_EPS,
    batch_size: int = AUDIT_BATCH_SIZE,
    verbose: bool = True,
) -> tuple[list[float], int | None]:
    """Pipeline A : un phi unique sur toutes les features."""
    log_threshold = math.log(1.0 / alpha)
    log_wealth = 0.0
    history = [log_wealth]
    b_hist: list[torch.Tensor] = []
    bp_hist: list[torch.Tensor] = []
    detected_at: int | None = None

    n_batches = len(vectors_m) // batch_size

    for t in range(n_batches):
        sl = slice(t * batch_size, (t + 1) * batch_size)
        b = vectors_to_tensor(vectors_m[sl])
        bp = vectors_to_tensor(vectors_mp[sl])

        log_wealth += _log_betting_score(phi, b, bp, eps)
        history.append(log_wealth)

        if verbose:
            print(f"batch {t}: log W = {log_wealth:.3f} (seuil {log_threshold:.3f})")

        if log_wealth >= log_threshold:
            detected_at = (t + 1) * batch_size
            break

        b_hist.append(b)
        bp_hist.append(bp)
        train_phi(phi, torch.cat(b_hist), torch.cat(bp_hist),
                  epochs=PHI_EPOCHS, lr=PHI_LR)

    return history, detected_at


def audit_merged(
    streams_m: dict[str, list[list[float]]],
    streams_mp: dict[str, list[list[float]]],
    merge_fn=merge_balanced,
    alpha: float = ALPHA,
    eps: float = AUDIT_EPS,
    batch_size: int = AUDIT_BATCH_SIZE,
    verbose: bool = True,
) -> tuple[list[float], int | None, dict[str, list[float]]]:
    """Pipelines B et C : k flux fusionnes en un seul test.

    streams_m / streams_mp : dict nom_de_flux -> matrice (N, d_i).
    Pour le pipeline B, chaque d_i vaut 1 (une feature par flux).
    Pour le pipeline C, d_i est la taille du groupe.

    Renvoie (historique fusionne, indice de detection, historiques par flux).

    Attention : la regle par defaut (merge_balanced) n'est valide que si les
    flux sont independants (voir merge.py). Pour des flux lies, passer
    merge_fn=MERGE_RULES["average"] ou ["bonferroni"]. Le defaut n'est pas
    change pour ne pas modifier les experiences deja faites (phase 2).
    """
    names = list(streams_m.keys())
    log_threshold = math.log(1.0 / alpha)

    phis = {n: PhiMulti(n_features=len(streams_m[n][0])) for n in names}
    log_wealths = {n: 0.0 for n in names}
    per_stream: dict[str, list[float]] = {n: [0.0] for n in names}
    b_hist: dict[str, list[torch.Tensor]] = {n: [] for n in names}
    bp_hist: dict[str, list[torch.Tensor]] = {n: [] for n in names}

    merged_history = [merge_fn([0.0] * len(names))]
    detected_at: int | None = None

    n_batches = min(len(streams_m[n]) for n in names) // batch_size

    for t in range(n_batches):
        sl = slice(t * batch_size, (t + 1) * batch_size)
        batch = {}

        # --- 1. PARI sur chaque flux, avec les phi tels qu'ils sont ---
        for n in names:
            b = vectors_to_tensor(streams_m[n][sl])
            bp = vectors_to_tensor(streams_mp[n][sl])
            batch[n] = (b, bp)
            log_wealths[n] += _log_betting_score(phis[n], b, bp, eps)
            per_stream[n].append(log_wealths[n])

        # --- 2. FUSION puis test du seuil ---
        merged = merge_fn([log_wealths[n] for n in names])
        merged_history.append(merged)

        if verbose:
            print(f"batch {t}: log W fusionne = {merged:.3f} "
                  f"(seuil {log_threshold:.3f})")

        if merged >= log_threshold:
            detected_at = (t + 1) * batch_size
            break

        # --- 3. SEULEMENT MAINTENANT : chaque phi apprend sur son flux ---
        for n in names:
            b, bp = batch[n]
            b_hist[n].append(b)
            bp_hist[n].append(bp)
            train_phi(phis[n], torch.cat(b_hist[n]), torch.cat(bp_hist[n]),
                      epochs=PHI_EPOCHS, lr=PHI_LR)

    return merged_history, detected_at, per_stream
