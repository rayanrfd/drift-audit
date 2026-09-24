import torch

from drift_audit.config import PHI_EPOCHS, PHI_LR
from drift_audit.audit.phi import Phi


def scores_to_tensor(scores: list[float] | torch.Tensor) -> torch.Tensor:
    """Scores scalaires -> tenseur (N, 1)."""
    if isinstance(scores, torch.Tensor):
        if scores.ndim == 1:
            return scores.float().unsqueeze(1)
        return scores.float()
    return torch.tensor(scores, dtype=torch.float32).unsqueeze(1)


def vectors_to_tensor(vectors: list[list[float]] | torch.Tensor) -> torch.Tensor:
    """Vecteurs de features -> tenseur (N, d).

    Contrairement a scores_to_tensor, ne fait PAS de unsqueeze : les donnees
    sont deja bidimensionnelles. Passer une liste de listes a
    scores_to_tensor produirait un tenseur (N, d, 1), silencieusement faux.
    """
    if isinstance(vectors, torch.Tensor):
        return vectors.float()
    return torch.tensor(vectors, dtype=torch.float32)


def train_phi(
    phi: Phi,
    b_hist: list[float] | torch.Tensor,
    bp_hist: list[float] | torch.Tensor,
    epochs: int = PHI_EPOCHS,
    lr: float = PHI_LR,
) -> Phi:
    """Montee de gradient sur E[log(1 + phi(b) - phi(bp))].

    Fonctionne pour Phi (entree (N,1)) comme pour PhiMulti (entree (N,d)) :
    si b_hist est deja un tenseur 2D, scores_to_tensor le laisse intact.

    Pas de labels : le signal d'apprentissage est la POSITION des arguments
    (b vient de M, bp vient de M').
    """
    b_hist = scores_to_tensor(b_hist)
    bp_hist = scores_to_tensor(bp_hist)

    phi.train()
    opt = torch.optim.Adam(phi.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        # -log because we maximize 1 + phi(b) - phi(bp)
        loss = -torch.log(1 + phi(b_hist) - phi(bp_hist)).mean()
        loss.backward()
        opt.step()
    return phi