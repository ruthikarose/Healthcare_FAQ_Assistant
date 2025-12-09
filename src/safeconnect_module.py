# src/safeconnect_module.py

import json
import pathlib
from typing import List

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_INTENTS_PATH = ROOT / "data" / "intents.json"


class SafeConnect:
    """
    Simple safety / first-aid helper module.
    Uses intents.json patterns to give minor first-aid advice,
    and a fixed message for emergencies.
    """

    def __init__(self, intents_path: str | None = None):
        if intents_path is None:
            intents_path = DEFAULT_INTENTS_PATH

        self.intents_path = pathlib.Path(intents_path)
        with open(self.intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.intents: List[dict] = data.get("intents", [])

    def handle_first_aid(self, text: str) -> str:
        """
        Return a first-aid style response based on pattern matching.
        """
        text_low = text.lower()

        for intent in self.intents:
            patterns = intent.get("patterns", [])
            responses = intent.get("responses", [])
            for p in patterns:
                if p.lower() in text_low and responses:
                    # use first response for now
                    return responses[0]

        # fallback generic first-aid style response
        return (
            "For minor issues, keep the area clean, avoid further injury, and monitor your symptoms. "
            "If pain, bleeding, or other symptoms worsen or you are worried, please seek professional medical care."
        )

    def emergency_protocol(self, text: str) -> str:
        """
        Return a strong emergency warning.
        """
        return (
            "⚠ This may be an emergency. Please call 911 or your local emergency number immediately, "
            "or go to the nearest emergency department. Do NOT rely on this chatbot for life-threatening conditions."
        )
