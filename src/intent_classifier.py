# src/intent_classifier.py

import json
import re
from typing import Literal

import pathlib

IntentType = Literal["faq", "first_aid_minor", "emergency_red_flag"]

# Project root and default intents path
ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_INTENTS_PATH = ROOT / "data" / "intents.json"


class IntentClassifier:
    def __init__(self, first_aid_intents_path: str | None = None):
        """
        Simple rule-based intent classifier.

        Args:
            first_aid_intents_path: path to JSON with first-aid intents
                                    (defaults to data/intents.json under project root).
        """
        if first_aid_intents_path is None:
            first_aid_intents_path = DEFAULT_INTENTS_PATH

        self.first_aid_intents_path = pathlib.Path(first_aid_intents_path)

        with open(self.first_aid_intents_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Collect first-aid keywords from tags and patterns
        self.first_aid_keywords: set[str] = set()
        for item in data.get("intents", []):
            tag = item.get("tag", "")
            if tag:
                self.first_aid_keywords.add(tag.lower())

            for p in item.get("patterns", []):
                # words of length >= 3
                for w in re.findall(r"\b[a-zA-Z]{3,}\b", p):
                    self.first_aid_keywords.add(w.lower())

        # Emergency red-flag phrases/words (safety first)
        self.emergency_keywords: set[str] = {
            "unconscious",
            "not breathing",
            "cannot breathe",
            "can't breathe",
            "heart attack",
            "stroke",
            "heavy bleeding",
            "severe bleeding",
            "bleeding a lot",
            "choking",
            "no pulse",
            "severe burn",
            "burning severely",
            "crushing chest pain",
            "chest pain and shortness of breath",
            "suicidal",
            "self harm",
            "kill myself",
        }

        # Simple FAQ-related terms
        self.faq_keywords: set[str] = {
            "insurance",
            "appointment",
            "clinic",
            "counseling",
            "hours",
            "doctor",
            "health",
            "center",
            "wellness",
        }

    def predict_intent(self, text: str) -> IntentType:
        """
        Predict high-level intent for a given user query.
        """
        text_low = text.lower()

        # 1) Emergency check (highest priority)
        if any(phrase in text_low for phrase in self.emergency_keywords):
            return "emergency_red_flag"

        # 2) First-aid check
        if any(word in text_low for word in self.first_aid_keywords):
            return "first_aid_minor"

        # 3) FAQ check
        if any(word in text_low for word in self.faq_keywords):
            return "faq"

        # 4) Default → treat as FAQ (safer than ignoring)
        return "faq"


if __name__ == "__main__":
    clf = IntentClassifier()

    test_queries = [
        "My friend is unconscious what should I do?",
        "How to treat a small burn on my hand?",
        "Where is the student clinic?",
        "Can I book a counseling appointment?",
        "I have chest pain and can't breathe well.",
    ]

    for q in test_queries:
        print(f"{q:70s} →  {clf.predict_intent(q)}")
