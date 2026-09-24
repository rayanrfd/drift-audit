import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI, RateLimitError

from drift_audit.config import ModelConfig
from drift_audit.paths import PROJECT_ROOT


@dataclass(frozen=True)
class Generation:
    """Reponse du modele et sa cause d'arret.

    `finish_reason` vaut "length" quand la reponse a ete tronquee par
    max_tokens : sans lui, la troncature est indetectable en aval.
    """

    text: str
    finish_reason: str

ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)

api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY is missing.")

client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)


def generate_response(
    model_config: ModelConfig, user_prompt: str, max_retries: int = 6
) -> Generation:
    messages = [{"role": "user", "content": user_prompt}]
    if model_config.system_prompt:
        messages.insert(0, {"role": "system", "content": model_config.system_prompt})

    delay = 2.0
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model_config.model_id,
                temperature=model_config.temperature,
                max_tokens=model_config.max_tokens,
                messages=messages,
            )
            choice = completion.choices[0]
            return Generation(
                text=choice.message.content or "",
                finish_reason=choice.finish_reason or "unknown",
            )
        except RateLimitError:
            print(f"  rate limit, retry in {delay:.1f}s ({attempt + 1}/{max_retries})")
            time.sleep(delay)
            delay *= 2
        except APIStatusError as e:
            if e.status_code != 429:
                raise
            print(f"  429, retry in {delay:.1f}s ({attempt + 1}/{max_retries})")
            time.sleep(delay)
            delay *= 2

    raise RuntimeError(f"Rate limit persists after {max_retries} retries.")