import torch
from transformers import RobertaForSequenceClassification, RobertaTokenizer

MODEL_ID = "s-nlp/roberta-base-formality-ranker"
LABELS = {0: "informal", 1: "formal"}
INFORMAL_LABEL_INDEX = 0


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
    batch = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output = model(batch)
    return torch.softmax(output.logits, dim=-1)[0]


def informality_score(
    text: str,
    tokenizer: RobertaTokenizer,
    model: RobertaForSequenceClassification,
) -> float:
    probabilities = classify_text(text, tokenizer, model)
    return float(probabilities[INFORMAL_LABEL_INDEX].item())