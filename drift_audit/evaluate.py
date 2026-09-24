from pathlib import Path
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from drift_audit.config import DATA_DIR, ModelConfig
from drift_audit.scoring.formality import informality_score
from drift_audit.scoring.formality import load_classifier as load_formality_classifier
from drift_audit.openrouter_client import generate_response
from drift_audit.storage import append_jsonl, check_config, done_ids, load_scores_sorted, read_jsonl

MIN_RESPONSE_CHARS = 20


def responses_path(cfg: ModelConfig) -> Path:
    return DATA_DIR / "responses" / f"{cfg.name}.jsonl"


def meta_path(cfg: ModelConfig) -> Path:
    return DATA_DIR / "responses" / f"{cfg.name}.meta.json"


def formality_scores_path(cfg: ModelConfig) -> Path:
    return DATA_DIR / "scores_formality" / f"{cfg.name}.jsonl"


WRITE_LOCK = threading.Lock()


def generate_all(
    cfg: ModelConfig,
    prompts: list[dict],
    max_workers: int = 8,
    prompts_path: Path | None = None,
) -> None:
    check_config(meta_path(cfg), cfg, prompts_path)

    out = responses_path(cfg)
    already = done_ids(out)
    todo = [p for p in prompts if p["id"] not in already]
    print(f"[{cfg.name}] {len(todo)} to generate ({len(already)} cached)")
    if not todo:
        return

    def worker(p: dict) -> int:
        generation = generate_response(cfg, p["text"])
        with WRITE_LOCK:
            append_jsonl(out, {
                "id": p["id"],
                "response": generation.text,
                "finish_reason": generation.finish_reason,
            })
        return p["id"]

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(worker, p) for p in todo]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 25 == 0:
                print(f"[{cfg.name}] {done}/{len(todo)}")


def score_all_formality(cfg: ModelConfig) -> None:
    out = formality_scores_path(cfg)
    already = done_ids(out)
    rows = [r for r in read_jsonl(responses_path(cfg)) if r["id"] not in already]
    if not rows:
        return

    tokenizer, classifier = load_formality_classifier()
    for r in rows:
        score = informality_score(r["response"], tokenizer, classifier)
        append_jsonl(out, {"id": r["id"], "score": score})
    print(f"[{cfg.name}] scored {len(rows)} (formality)")


def valid_ids(cfg: ModelConfig) -> set[int]:
    return {
        r["id"] for r in read_jsonl(responses_path(cfg))
        if len(r["response"].strip()) >= MIN_RESPONSE_CHARS
    }


def get_formality_scores(cfg: ModelConfig) -> list[float]:
    return load_scores_sorted(formality_scores_path(cfg))


def get_aligned_scores(*cfgs: ModelConfig) -> list[list[float]]:
    """Scores de formalité appariés, restreints aux ids valides dans TOUTES les configs."""
    keep = set.intersection(*(valid_ids(c) for c in cfgs))
    out = []
    for c in cfgs:
        rows = sorted(
            (r for r in read_jsonl(formality_scores_path(c)) if r["id"] in keep),
            key=lambda r: r["id"],
        )
        out.append([r["score"] for r in rows])
    print(f"aligned on {len(keep)} valid prompts")
    return out