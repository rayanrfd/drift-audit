"""train_classifier.py — entraine le classifieur d'adequation clinique.

Cross-encoder (critere, completion) sur Longformer, sortie sigmoide 1-dim,
BCE contre le soft label medecin. Le critere est place en premier et marque
en attention globale : Longformer n'attend localement qu'une fenetre fixe
(512 tokens par defaut, +/-256), donc sans attention globale, un token de
completion loin dans le texte ne "voit" jamais le critere.

Dependances : transformers, torch, scikit-learn.

    python train_classifier.py labels.jsonl --out clinical_adequacy_model/
"""

import argparse
import json
import os
from pathlib import Path

# A definir AVANT l'import de torch pour etre pris en compte par l'allocateur CUDA.
# Reduit la fragmentation memoire, suggere directement par le message d'erreur.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    LongformerForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint

MODEL_ID = "allenai/longformer-base-4096"
# A remplacer par le hash de commit courant :
# https://huggingface.co/allenai/longformer-base-4096/commits/main
REVISION = "301e6a42cb0d9976a6d6a26a079fef81c18aa895"
MAX_LENGTH = 2048  # p99 observe a 1922 (rapport precedent) : ~1% des lignes tronquees,
                    # contre 0% a 4096, pour environ moitie moins de memoire pic par batch


def load_rows(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def cache_criterion_ids(rows: list[dict], tokenizer) -> dict[str, list[int]]:
    """Un seul texte de critere par categorie (34 au total, cf. rapport
    precedent) : on ne le tokenize qu'une fois, pas a chaque ligne."""
    cache: dict[str, list[int]] = {}
    for row in rows:
        cat = row["category"]
        if cat not in cache:
            cache[cat] = tokenizer(row["criterion"], add_special_tokens=False)["input_ids"]
    return cache


class ClinicalAdequacyDataset(Dataset):
    """Construit l'entree a la main : <s> critere </s></s> completion </s>

    Le critere passe en premier, systematiquement : ca rend triviale la
    construction du masque d'attention globale (positions 0..len(critere)),
    sans devoir la recalculer selon la position variable de la completion.
    """

    def __init__(self, rows, tokenizer, criterion_cache, max_length: int = MAX_LENGTH):
        self.rows = rows
        self.tokenizer = tokenizer
        self.criterion_cache = criterion_cache
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        crit_ids = self.criterion_cache[row["category"]]
        comp_ids = self.tokenizer(row["completion"], add_special_tokens=False)["input_ids"]

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        # budget restant pour la completion : max_length moins <s>, le
        # critere, les deux </s> intermediaires, et le </s> final.
        # Ne se declenche jamais sur ce dataset (max observe 3352 < 4096) :
        # garde-fou pour de futures donnees plus longues.
        budget = self.max_length - len(crit_ids) - 4
        comp_ids = comp_ids[:max(budget, 0)]

        input_ids = [cls_id] + crit_ids + [sep_id, sep_id] + comp_ids + [sep_id]
        n_global = 1 + len(crit_ids)  # <s> + tout le critere
        global_attention_mask = [1] * n_global + [0] * (len(input_ids) - n_global)

        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "global_attention_mask": global_attention_mask,
            "labels": row["soft_label"],
        }


def collate_fn(batch: list[dict], pad_token_id: int) -> dict:
    """Padding dynamique par batch, pas sur le max du dataset entier."""
    max_len = max(len(x["input_ids"]) for x in batch)

    def pad(seq: list[int], value: int, length: int) -> list[int]:
        return seq + [value] * (length - len(seq))

    return {
        "input_ids": torch.tensor([pad(x["input_ids"], pad_token_id, max_len) for x in batch]),
        "attention_mask": torch.tensor([pad(x["attention_mask"], 0, max_len) for x in batch]),
        "global_attention_mask": torch.tensor(
            [pad(x["global_attention_mask"], 0, max_len) for x in batch]
        ),
        "labels": torch.tensor([x["labels"] for x in batch], dtype=torch.float32),
    }


def print_split_report(
    all_rows: list[dict], train_rows: list[dict], val_rows: list[dict], test_rows: list[dict]
) -> None:
    """Verifie que chaque categorie garde une part comparable dans les trois
    splits. La contrainte de groupe (completion_id) passe avant la
    stratification : StratifiedGroupKFold approxime, il ne garantit pas
    l'egalite exacte des taux. Ce report est la verification, pas une
    supposition sur le fait que ca a bien marche.
    """
    splits = {"global": all_rows, "train": train_rows, "val": val_rows, "test": test_rows}
    categories = sorted({row["category"] for row in all_rows})

    header = f"{'categorie':50s}" + "".join(f"{name:>10s}" for name in splits)
    print(f"\n=== part de chaque categorie par split (verification de la stratification) ===")
    print(header)
    print("-" * len(header))
    for cat in categories:
        row_str = f"{cat:50s}"
        for rows in splits.values():
            n_cat = sum(1 for r in rows if r["category"] == cat)
            pct = n_cat / len(rows) if rows else 0.0
            row_str += f"{pct:>9.1%} "
        print(row_str)


def stratified_group_split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Split train/val/test, groupe par completion_id, stratifie par categorie.

    Le groupement empeche qu'une meme reponse (evaluee sur plusieurs
    criteres/categories) se retrouve a la fois en train et en test. La
    stratification compense l'ecart de taux de base entre categories
    (0.41 a 0.91 observe dans le rapport precedent).
    """
    y = [row["category"] for row in rows]
    groups = [row["completion_id"] for row in rows]

    test_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    trainval_idx, test_idx = next(test_splitter.split(rows, y, groups))

    trainval_rows = [rows[i] for i in trainval_idx]
    y_trainval = [y[i] for i in trainval_idx]
    groups_trainval = [groups[i] for i in trainval_idx]

    val_splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
    train_idx, val_idx = next(val_splitter.split(trainval_rows, y_trainval, groups_trainval))

    train_rows = [trainval_rows[i] for i in train_idx]
    val_rows = [trainval_rows[i] for i in val_idx]
    test_rows = [rows[i] for i in test_idx]
    return train_rows, val_rows, test_rows


def compute_metrics(eval_pred) -> dict[str, float]:
    """F1/AUC sur le label majoritaire (seuil 0.5), Brier sur le label doux.

    F1 et AUC ont besoin d'une verite binaire : on seuille le soft_label a
    0.5 UNIQUEMENT pour cette evaluation, jamais pour l'entrainement (qui
    reste sur le label continu, cf. discussion precedente sur la BCE). Le
    Brier score compare directement la probabilite predite au soft_label
    continu — la mesure la plus fidele a l'objectif de calibration pour B.
    """
    logits, labels = eval_pred
    probs = 1 / (1 + np.exp(-logits.squeeze(-1)))
    binary_labels = (labels >= 0.5).astype(int)

    brier = float(np.mean((probs - labels) ** 2))
    f1 = f1_score(binary_labels, probs >= 0.5)
    try:
        auc = roc_auc_score(binary_labels, probs)
    except ValueError:
        auc = float("nan")  # si un batch de validation n'a qu'une seule classe

    return {"f1": f1, "auc": auc, "brier": brier}


def main(labels_path: Path, out_dir: Path) -> None:
    rows = load_rows(labels_path)
    train_rows, val_rows, test_rows = stratified_group_split(rows)
    print(f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    print_split_report(rows, train_rows, val_rows, test_rows)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    criterion_cache = cache_criterion_ids(rows, tokenizer)  # les 34 categories, pas juste train

    train_ds = ClinicalAdequacyDataset(train_rows, tokenizer, criterion_cache)
    val_ds = ClinicalAdequacyDataset(val_rows, tokenizer, criterion_cache)
    test_ds = ClinicalAdequacyDataset(test_rows, tokenizer, criterion_cache)

    model = LongformerForSequenceClassification.from_pretrained(
        MODEL_ID, revision=REVISION, num_labels=1
    )

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    # Le T4 (GPU gratuit standard sur Colab) ne supporte pas bf16 nativement
    # (architecture Turing, pre-Ampere) : is_bf16_supported() le detecte et
    # bascule sur fp16 a la place, plutot que de planter au lancement.

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=1,   # descendu de 2 a 1 : toujours OOM sur le T4 malgre gradient_checkpointing
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=16,  # batch effectif 16, inchange malgre le batch reduit
        num_train_epochs=3,
        learning_rate=2e-5,              # bas : fine-tuning, pas un entrainement from scratch
        eval_strategy="steps",            # aligne sur save_strategy : load_best_model_at_end l'exige
        eval_steps=100,
        save_strategy="steps",            # coupures wifi frequentes attendues : sauvegarder plus souvent
                                        # qu'une fois par epoque (~2-3h) limite ce qui est reperdu
        save_steps=100,
        save_total_limit=3,               # limite l'espace Drive occupe, sans nuire a la reprise
                                        # (on repart toujours du plus recent, jamais des plus vieux gardes)
        load_best_model_at_end=True,
        metric_for_best_model="brier",
        greater_is_better=False,
        logging_steps=50,
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        gradient_checkpointing=True,     # echange du calcul contre de la memoire : essentiel avec des sequences longues
        optim="adamw_bnb_8bit",          # etats Adam en 8-bit : recupere environ 1 Go fixe, sans perte de qualite mesurable
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=lambda batch: collate_fn(batch, tokenizer.pad_token_id),
        compute_metrics=compute_metrics,
    )
    checkpoint_dir = out_dir / "checkpoints"
    last_checkpoint = get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.exists() else None
    if last_checkpoint:
        print(f"checkpoint trouve, reprise depuis -> {last_checkpoint}")
    else:
        print("aucun checkpoint trouve, entrainement depuis le debut")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\n=== evaluation sur le test set (jamais vu pendant l'entrainement) ===")
    print(trainer.evaluate(test_ds))

    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    print(f"modele sauvegarde -> {out_dir / 'final'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("clinical_adequacy_model"))
    args = parser.parse_args()
    main(labels_path=args.labels_path, out_dir=args.out)
