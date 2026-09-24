# inspect_scores.py
import matplotlib.pyplot as plt
from drift_audit.config import FIGURES_DIR, MODEL_A, MODEL_A_BIS, MODEL_B
from drift_audit.evaluate import get_scores

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, cfg in zip(axes, (MODEL_A, MODEL_A_BIS, MODEL_B)):
    scores = get_scores(cfg)
    ax.hist(scores, bins=30)
    ax.set_title(f"{cfg.name} (n={len(scores)})")
plt.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
OUT_FIG = FIGURES_DIR / "score_histograms.png"
plt.savefig(OUT_FIG)
print(f"saved to {OUT_FIG}")