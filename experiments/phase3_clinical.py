"""Run Richter unique sur les scores cliniques (H0 et H1).

Aucun appel API. Lit `{cfg}_clinical_adequacy.jsonl` via evaluate_clinical,
n'importe pas `drift_audit.evaluate`.

Par défaut : fixtures synthétiques, sorties dans tests/results/phase3_clinical/
(pas outputs/results/).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from drift_audit.audit.phi import Phi
from drift_audit.audit.sequential import audit_testing
from drift_audit.config import (
    ALPHA,
    AUDIT_BATCH_SIZE,
    AUDIT_EPS,
    PHI_DROPOUT,
    PHI_EPOCHS,
    PHI_HIDDEN,
    PHI_LR,
    PHI_Q,
)
from drift_audit.direction import direction_stats
from drift_audit.evaluate_clinical import (
    DEFAULT_CONFIGS,
    format_alignment_report,
    get_aligned_clinical_from_dir,
    require_min_pairs,
)
from drift_audit.paths import PROJECT_ROOT
from drift_audit.storage import require_overwrite

DEFAULT_SCORES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "synthetic_clinical"
DEFAULT_OUT_DIR = PROJECT_ROOT / "tests" / "results" / "phase3_clinical"
DEFAULT_RUN_ID = "synthetic"
DEFAULT_TORCH_SEED = 0


def _lot(detected_at: int | None, batch_size: int) -> int | None:
    if detected_at is None:
        return None
    return detected_at // batch_size


def _run_pair(
    scores_ref: list[float],
    scores_cur: list[float],
    *,
    seed: int,
    verbose: bool,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    history, detected_at = audit_testing(
        scores_ref,
        scores_cur,
        Phi(),
        alpha=ALPHA,
        eps=AUDIT_EPS,
        batch_size=AUDIT_BATCH_SIZE,
        verbose=verbose,
    )
    direction = direction_stats(scores_ref, scores_cur, seed=seed)
    return {
        "detected": detected_at is not None,
        "detected_at": detected_at,
        "lot": _lot(detected_at, AUDIT_BATCH_SIZE),
        "log_wealth_final": history[-1] if history else 0.0,
        "n_batches": max(0, len(history) - 1),
        "history": history,
        "direction": direction,
    }


def _pair_payload(
    ref_name: str,
    cur_name: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "ref_config": ref_name,
        "cur_config": cur_name,
        **result,
    }


def format_pair_line(label: str, payload: dict[str, Any]) -> str:
    detected = "oui" if payload["detected"] else "non"
    lot = payload["lot"]
    lot_txt = "—" if lot is None else str(lot)
    direction = payload["direction"]
    ci = direction["ci95"]
    return (
        f"{label}  {payload['ref_config']} vs {payload['cur_config']}  "
        f"détecté={detected}  lot={lot_txt}  "
        f"logW={payload['log_wealth_final']:.3f}  "
        f"Δ={direction['delta']:+.4f}  "
        f"IC95=[{ci[0]:+.4f}, {ci[1]:+.4f}]"
    )


def run_clinical_audit(
    *,
    scores_dir: Path,
    out_dir: Path,
    run_id: str = DEFAULT_RUN_ID,
    torch_seed: int = DEFAULT_TORCH_SEED,
    overwrite: bool = False,
    verbose: bool = True,
    config_names: tuple[str, ...] = DEFAULT_CONFIGS,
    responses_dir: Path | None = None,
    min_pairs: int = AUDIT_BATCH_SIZE,
) -> dict[str, Any]:
    aligned = get_aligned_clinical_from_dir(
        scores_dir, config_names, responses_dir=responses_dir
    )
    if verbose:
        print(format_alignment_report(aligned))
    require_min_pairs(aligned, min_pairs)

    names = aligned.config_names
    if len(names) < 3:
        raise SystemExit("Il faut trois configs : ref, H0, H1 (a_hb a_bis_hb b_hb).")
    ref_name, h0_name, h1_name = names[0], names[1], names[2]
    scores_ref, scores_h0, scores_h1 = aligned.scores

    if verbose:
        print("\n--- H0 ---")
    h0 = _run_pair(scores_ref, scores_h0, seed=torch_seed, verbose=verbose)
    if verbose:
        print("\n--- H1 ---")
    h1 = _run_pair(scores_ref, scores_h1, seed=torch_seed, verbose=verbose)

    payload = {
        "run_id": run_id,
        "mode": "paired",
        "rubric_source": "synthetic" if aligned.jury_fingerprint is None else "physician",
        "jury_fingerprint": aligned.jury_fingerprint,
        "scores_dir": str(scores_dir),
        "n_aligned": len(aligned.ids),
        "min_pairs": min_pairs,
        "n_excluded_by_reason": aligned.exclusions["by_reason"],
        "alpha": ALPHA,
        "eps": AUDIT_EPS,
        "batch_size": AUDIT_BATCH_SIZE,
        "log_threshold": math.log(1.0 / ALPHA),
        "phi": {
            "hidden": PHI_HIDDEN,
            "q": PHI_Q,
            "dropout": PHI_DROPOUT,
            "epochs": PHI_EPOCHS,
            "lr": PHI_LR,
        },
        "torch_seed": torch_seed,
        "h0": _pair_payload(ref_name, h0_name, h0),
        "h1": _pair_payload(ref_name, h1_name, h1),
    }

    out_dir = Path(out_dir)
    out_path = out_dir / f"audit_{run_id}.json"
    require_overwrite([out_path], overwrite=overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    payload["out_path"] = str(out_path)

    print("\n" + "=" * 72)
    print(format_pair_line("H0", payload["h0"]))
    print(format_pair_line("H1", payload["h1"]))
    print(f"wrote {out_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--torch-seed", type=int, default=DEFAULT_TORCH_SEED)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--responses-dir",
        type=Path,
        default=None,
        help="Si omis, pas de filtre short_response.",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=AUDIT_BATCH_SIZE,
        help="Nombre minimal de paires alignées (fixé avant de regarder les "
        "résultats). Défaut : un lot.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    results_official = PROJECT_ROOT / "outputs" / "results"
    if Path(args.out_dir).resolve() == results_official.resolve():
        raise SystemExit(
            "Refus d'écrire dans outputs/results/. "
            "Utiliser --out-dir tests/results/phase3_clinical"
        )
    return run_clinical_audit(
        scores_dir=args.scores_dir,
        out_dir=args.out_dir,
        run_id=args.run_id,
        torch_seed=args.torch_seed,
        overwrite=args.overwrite,
        verbose=not args.quiet,
        responses_dir=args.responses_dir,
        min_pairs=args.min_pairs,
    )


if __name__ == "__main__":
    main()
