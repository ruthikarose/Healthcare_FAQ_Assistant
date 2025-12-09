# src/openai_helper.py
from __future__ import annotations

import json
import pathlib
from functools import lru_cache
from typing import Any, Dict, List

# Project root and path to intents.json
ROOT = pathlib.Path(__file__).resolve().parents[1]
INTENTS_PATH = ROOT / "data" / "intents.json"


@lru_cache(maxsize=1)
def _load_intents() -> List[Dict[str, Any]]:
    """Load all intents once and cache them in memory."""
    with open(INTENTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("intents", [])


def _best_matching_intent(user_query: str) -> Dict[str, Any] | None:
    """
    Find the best matching first-aid intent for the given user query
    using simple pattern / word overlap.
    """
    q = user_query.lower()
    intents = _load_intents()

    best: Dict[str, Any] | None = None
    best_score: float = 0.0

    for intent in intents:
        patterns = intent.get("patterns", []) or []
        for pat in patterns:
            p = pat.lower().strip()
            if not p:
                continue

            # Score 1: exact substring match
            if p in q:
                score = float(len(p))
            else:
                # Score 2: count overlapping words of length >= 3
                words = [w for w in p.split() if len(w) >= 3]
                overlap = sum(1 for w in words if w in q)
                score = float(overlap)

            if score > best_score:
                best_score = score
                best = intent

    return best


def generate_dynamic_response(user_query: str, intent_label: str | None = None) -> str:
    """
    Generate a friendly, conversational first-aid style answer
    using only local data from intents.json (no OpenAI, no API calls).

    Style ≈ Option C you chose:
    - Short intro
    - Natural paragraph with steps
    - Safety disclaimer at the end
    """
    # If somehow called for non–first-aid intents, fall back safely
    if intent_label != "first_aid_minor":
        return (
            "I'm not sure this is a minor first-aid situation. "
            "If this feels serious, please contact a medical professional "
            "or emergency services."
        )

    intent = _best_matching_intent(user_query)

    if not intent:
        tag_label = "this situation"
        core_text = (
            "I don't have specific step-by-step guidance saved for that, "
            "but for minor issues it's usually helpful to gently clean the area, "
            "avoid further injury, and keep an eye on how your symptoms change."
        )
    else:
        tag_raw = intent.get("tag", "this situation")
        tag_label = tag_raw.replace("_", " ")
        responses = [r.strip() for r in intent.get("responses", []) if r.strip()]

        if responses:
            # Join all response sentences into a single conversational paragraph
            core_text = " ".join(responses)
        else:
            core_text = (
                "I don't have detailed instructions saved for this, "
                "but try basic first-aid: gently clean the area, protect it with a bandage, "
                "and watch for any signs of infection or worsening symptoms."
            )

    disclaimer = (
        "\n\n⚠️ This is general first-aid information, not a diagnosis. "
        "If your symptoms are severe, getting worse, involve heavy bleeding, "
        "trouble breathing, chest pain, loss of consciousness, or you feel unsafe, "
        "please call 911 or seek emergency care immediately."
    )

    result = (
        f'You said: "{user_query}"\n\n'
        f"Here is some basic first-aid guidance for {tag_label}:\n\n"
        f"{core_text}{disclaimer}"
    )

    return result
