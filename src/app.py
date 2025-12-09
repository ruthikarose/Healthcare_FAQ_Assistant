print("✅ Modules imported successfully")
import pandas as pd
from intent_classifier import IntentClassifier
from faq_retrieval import FAQRetriever
from safeconnect_module import SafeConnectLite

# ------------- Load models and data -------------
faq_path = "data/faqs.csv"
intent_path = "data/intents.json"

# FAQ Retriever
df = pd.read_csv(faq_path)
faq_bot = FAQRetriever(df).build().load()

# Intent Classifier
intent_clf = IntentClassifier(intent_path)

# SafeConnect-Lite
safeconnect = SafeConnectLite(intent_path)

# ------------- Chat Loop -------------
def handle_query(user_query: str):
    intent = intent_clf.predict_intent(user_query)

    if intent == "emergency_red_flag":
        print("\n🚨 Emergency detected!")
        print("Please call 911 or campus emergency services immediately.\n")

    elif intent == "first_aid_minor":
        print("\n🩹 SafeConnect-Lite activated:")
        safeconnect.show_first_aid(user_query)

    else:  # FAQ
        print("\n💬 FAQ Mode:")
        results = faq_bot.search(user_query, k=3)
        if not results:
            print("Sorry, I couldn't find an answer.")
        else:
            for r in results:
                print(f"• {r['answer']}")
        print("\n")

# ------------- Run Demo -------------
if __name__ == "__main__":
    print("=== Healthcare FAQ Assistant with SafeConnect-Lite ===")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("You: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye! Stay healthy 💙")
            break
        handle_query(user_query)
