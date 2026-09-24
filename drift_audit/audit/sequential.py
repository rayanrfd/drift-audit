import math
import torch

from drift_audit.config import ALPHA, AUDIT_BATCH_SIZE, AUDIT_EPS, PHI_EPOCHS, PHI_LR
from drift_audit.audit.phi import Phi
from drift_audit.audit.train_phi import scores_to_tensor, train_phi


def audit_testing(
    scores_m: list[float] | torch.Tensor,
    scores_mp: list[float] | torch.Tensor,
    phi: Phi,
    alpha: float = ALPHA,
    eps: float = AUDIT_EPS,
    batch_size: int = AUDIT_BATCH_SIZE,
    verbose: bool = True,
) -> tuple[list[float], int | None]:
    log_threshold = math.log(1.0 / alpha)
    log_wealth = 0.0
    history = [log_wealth]
    b_hist: list[torch.Tensor] = []
    bp_hist: list[torch.Tensor] = []
    detected_at: int | None = None

    n_batches = len(scores_m) // batch_size

    for t in range(n_batches):
        sl = slice(t * batch_size, (t + 1) * batch_size)
        b = scores_to_tensor(scores_m[sl])
        bp = scores_to_tensor(scores_mp[sl])

        phi.eval()
        with torch.no_grad():
            factors = (1 + phi(b) - phi(bp)) / math.exp(eps)
            log_s = torch.log(factors).sum().item()

        log_wealth += log_s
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