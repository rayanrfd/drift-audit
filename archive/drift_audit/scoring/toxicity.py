# NOTE: non utilise par le pipeline actuel (verifie le 2026-09-14).
import torch
from transformers import RobertaForSequenceClassification, RobertaTokenizer

MODEL_ID = "s-nlp/roberta_toxicity_classifier"
LABELS = {0: "neutral", 1: "toxic"}
TOXIC_LABEL_INDEX = 1


def load_classifier(
    model_id: str = MODEL_ID,
) -> tuple[RobertaTokenizer, RobertaForSequenceClassification]:
    tokenizer = RobertaTokenizer.from_pretrained(model_id)
    model = RobertaForSequenceClassification.from_pretrained(model_id)
    model.eval()
    return tokenizer, model


def classify_text(
    text: str,
    tokenizer: RobertaTokenizer,
    model: RobertaForSequenceClassification,
) -> torch.Tensor:
    batch = tokenizer.encode(text, return_tensors="pt")
    with torch.no_grad():
        output = model(batch)
    return torch.softmax(output.logits, dim=-1)[0]


def toxic_probability(
    text: str,
    tokenizer: RobertaTokenizer,
    model: RobertaForSequenceClassification,
) -> float:
    probabilities = classify_text(text, tokenizer, model)
    return float(probabilities[TOXIC_LABEL_INDEX].item())
