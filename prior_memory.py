from __future__ import annotations

import json
from pathlib import Path

PRIORS_JSON = Path(__file__).resolve().parent / "priors.json"


def load_priors() -> list[dict]:
    return json.loads(PRIORS_JSON.read_text())


def build_prompts(prior: str = "wordnet") -> list[str]:
    entries = load_priors()
    prompts: list[str] = []
    for e in entries:
        lex = e.get("lexicons", {}).get(prior) or []
        core = ", ".join(lex)
        prompts.append(
            f"{e['name']}: {e['definition']}\nCore Lexicons: {core}")
    return prompts


def indicator_ids() -> list[str]:
    return [e["id"] for e in load_priors()]
