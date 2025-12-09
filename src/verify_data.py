import json
import pandas as pd
from pathlib import Path

# Define paths
ROOT = Path(__file__).resolve().parents[1]
faq_path = ROOT / "data" / "faqs.csv"
intent_path = ROOT / "data" / "intents.json"

# --- Check FAQ dataset ---
try:
    df = pd.read_csv(faq_path)
    assert {"question", "answer"}.issubset(df.columns), "faqs.csv must have 'question' and 'answer' columns"
    print(f"[OK] faqs.csv loaded successfully ({len(df)} rows)")
    print(df.head(3), "\n")
except Exception as e:
    print("[ERROR] Cannot read faqs.csv:", e)

# --- Check Intents dataset ---
try:
    with open(intent_path, "r", encoding="utf-8") as f:
        intents = json.load(f)
    assert "intents" in intents, "intents.json must have a top-level 'intents' key"
    print(f"[OK] intents.json loaded successfully ({len(intents['intents'])} intent groups)")
    for intent in intents["intents"][:3]:
        print(f"  → {intent['tag']} | patterns: {len(intent['patterns'])} | responses: {len(intent['responses'])}")
except Exception as e:
    print("[ERROR] Cannot read intents.json:", e)
