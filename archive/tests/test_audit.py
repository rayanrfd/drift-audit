# consolidate_phase1.py
#
# ATTENTION : malgre son nom, ce fichier n'est pas une suite de tests mais une
# experience de consolidation de la phase 1 : 100 audits de 2000 echantillons
# pour estimer le taux de faux positifs. Duree : plusieurs dizaines de minutes.
# Le corps a ete place sous `if __name__ == "__main__"` pour que la collecte
# pytest du dossier tests/ ne le declenche pas. Aucun calcul n'a change.
# Voir docs/TODO_naming.md.
import numpy as np

from drift_audit.audit.phi import Phi
from drift_audit.audit.sequential import audit_testing


def make_scores(n, a, b_):
    import torch
    return torch.tensor(np.random.beta(a, b_, n), dtype=torch.float32).unsqueeze(1)


def main() -> None:
    n_fp = 0
    for i in range(100):
        _, at = audit_testing(make_scores(2000, 2, 8), make_scores(2000, 2, 8), Phi(), verbose=False)
        if at is not None:
            n_fp += 1
        if (i + 1) % 10 == 0:
            print(f"{i+1}/100, faux positifs: {n_fp}")

    print(f"taux final: {n_fp}/100 = {n_fp/100:.1%}")


if __name__ == "__main__":
    main()
