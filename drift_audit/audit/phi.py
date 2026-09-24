import torch
from torch import nn

from drift_audit.config import PHI_DROPOUT, PHI_HIDDEN, PHI_Q


class Phi(nn.Module):
    """Reseau de pari scalaire : [0,1] -> (-q, q).

    Assumption 1 de Richter et al. : |phi(s)| <= q avec q dans (0, 1/2).
    Garantie par la sortie q * tanh(...).
    """

    def __init__(
        self,
        hidden: int = PHI_HIDDEN,
        q: float = PHI_Q,
        p_drop: float = PHI_DROPOUT,
    ) -> None:
        super().__init__()
        self.q = q
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # s: (N, 1), scores in [0, 1]
        return self.q * torch.tanh(self.net(s))  # output in (-q, q)


class PhiMulti(nn.Module):
    """Reseau de pari multidimensionnel : [0,1]^d -> (-q, q).

    Extension a plusieurs comportements decrite en annexe C.5 de Richter et
    al. : "the only modification necessary is the betting score network, with
    phi now taking in scores from [0,1]^d". La sortie reste scalaire, donc un
    seul processus de richesse.

    Identique a Phi a la dimension d'entree pres : la contrainte de
    l'Assumption 1 porte sur la sortie, pas sur l'entree.
    """

    def __init__(
        self,
        n_features: int,
        hidden: int = PHI_HIDDEN,
        q: float = PHI_Q,
        p_drop: float = PHI_DROPOUT,
    ) -> None:
        super().__init__()
        self.q = q
        self.n_features = n_features
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden, 1),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        # s: (N, d), chaque composante dans [0, 1]
        return self.q * torch.tanh(self.net(s))  # output in (-q, q)