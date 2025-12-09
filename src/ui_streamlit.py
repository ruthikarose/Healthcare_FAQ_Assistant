# src/ui_streamlit.py

import pathlib

import pandas as pd
import streamlit as st

from faq_retrieval import FAQRetriever
from intent_classifier import IntentClassifier
from openai_helper import generate_dynamic_response


# --------------------------
# Paths
# --------------------------
ROOT = pathlib.Path(__file__).resolve().parents[1]
FAQ_PATH = ROOT / "data" / "faqs.csv"
INTENTS_PATH = ROOT / "data" / "intents.json"


# --------------------------
# Cached components
# --------------------------
@st.cache_resource
def load_components():
    # Load FAQ dataframe
    df = pd.read_csv(FAQ_PATH)

    # Create retriever with df
    retriever = FAQRetriever(df)

    # Try to load existing FAISS index; if fail, build then load
    try:
        retriever.load()
    except Exception:
        retriever.build().load()

    # Intent classifier uses intents.json
    clf = IntentClassifier(str(INTENTS_PATH))

    return retriever, clf


faq_retriever, intent_classifier = load_components()


# --------------------------
# Page config + custom CSS
# --------------------------
st.set_page_config(
    page_title="Healthcare FAQ Assistant",
    page_icon="💉",
    layout="centered",
)

# Custom styling
st.markdown(
    """
    <style>
    /* Make main area a bit wider and centered */
    .main > div {
        max-width: 900px;
        margin: 0 auto;
    }

    /* Title + subtitle */
    .app-title {
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 0.25rem;
    }
    .app-subtitle {
        color: #9ca3af;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    /* Card that holds the assistant response */
    .chat-card {
        background: #020617;
        padding: 1.4rem 1.6rem;
        border-radius: 1rem;
        border: 1px solid #1f2937;
        margin-top: 1.0rem;
    }

    /* Intent “pill” labels */
    .pill-intent {
        display: inline-block;
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .pill-intent-emergency {
        background: #7f1d1d;
        color: #fecaca;
        border: 1px solid #fecaca33;
    }
    .pill-intent-minor {
        background: #064e3b;
        color: #a7f3d0;
        border: 1px solid #6ee7b733;
    }
    .pill-intent-faq {
        background: #111827;
        color: #e5e7eb;
        border: 1px solid #4b556333;
    }

    /* Small “closest FAQ” line */
    .faq-match {
        font-size: 0.82rem;
        color: #9ca3af;
        margin-top: 0.7rem;
    }

    /* Disclaimer box */
    .disclaimer-box {
        margin-top: 0.9rem;
        font-size: 0.8rem;
        padding: 0.7rem 0.9rem;
        border-radius: 0.8rem;
        border: 1px solid #374151;
        background: #030712;
    }

    /* Make the Ask button rounded */
    button[kind="primary"] {
        border-radius: 999px !important;
        padding: 0.30rem 1.4rem !important;
        font-weight: 600 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------
# Sidebar "About" section
# --------------------------
st.sidebar.title("About this prototype")
st.sidebar.markdown(
    """
- **SafeConnect-Lite** style demo for CU Denver  
- Combines:
  - Sentence-Transformers + **FAISS** for FAQ retrieval  
  - A rule-based **intent classifier**  
  - A first-aid engine using your custom `intents.json`  

⚠️ This is **not** a doctor and **not** for emergencies.
If you are in danger or feel very unwell, call **911** or your local emergency number.
"""
)


# --------------------------
# Main header
# --------------------------
st.markdown('<div class="app-title">💉 Healthcare FAQ Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">'
    'SafeConnect-Lite prototype for CU Denver health FAQs and first-aid guidance.'
    ' This is **not** a substitute for a doctor or emergency services.'
    '</div>',
    unsafe_allow_html=True,
)


# --------------------------
# Query form
# --------------------------
with st.form("query_form"):
    user_query = st.text_input(
        "Ask a health-related question:",
        placeholder="e.g., I cut my finger, what should I do?",
    )
    submitted = st.form_submit_button("Ask")


# --------------------------
# Core logic
# --------------------------
if submitted and user_query.strip():
    query_clean = user_query.strip()

    with st.spinner("Thinking..."):
        # 1) Intent detection
        intent = intent_classifier.predict_intent(query_clean)

        # 2) FAQ retrieval (for context / fallback)
        results = faq_retriever.search(query_clean, k=1)
        if results:
            faq_answer = results[0]["answer"]
            faq_question = results[0]["question"]
        else:
            faq_answer = None
            faq_question = None

        # 3) Decide response text
        if intent == "emergency_red_flag":
            assistant_text = (
                "⚠️ **This might be an emergency.**\n\n"
                "Please **call 911 or your local emergency number immediately**, "
                "or go to the nearest emergency department.\n\n"
                "Do not rely on this chatbot for life-threatening symptoms such as "
                "severe chest pain, trouble breathing, heavy bleeding, or loss of consciousness."
            )
            intent_label = "Emergency warning"
            intent_class = "emergency"

        elif intent == "first_aid_minor":
            # Use your helper that reads from intents.json and builds a nice message
            assistant_text = generate_dynamic_response(query_clean, intent_label=intent)
            intent_label = "First-aid guidance"
            intent_class = "minor"

        else:
            # FAQ / general health info
            if faq_answer:
                assistant_text = faq_answer
            else:
                assistant_text = (
                    "I couldn't find a matching FAQ for this question. "
                    "Please try rephrasing, or contact a healthcare professional for detailed advice."
                )
            intent_label = "FAQ answer"
            intent_class = "faq"

    # Prepare HTML-safe text
    answer_html = assistant_text.replace("\n", "<br/>")
    user_html = query_clean.replace("\n", " ")

    pill_cls = {
        "emergency": "pill-intent-emergency",
        "minor": "pill-intent-minor",
        "faq": "pill-intent-faq",
    }[intent_class]

    # --------------------------
    # Render nice assistant card
    # --------------------------
    st.markdown(
        f"""
        <div class="chat-card">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
            <div style="font-weight:600; font-size:1.05rem;">Assistant</div>
            <span class="pill-intent {pill_cls}">{intent_label}</span>
          </div>

          <div style="font-size:0.9rem; color:#9ca3af; margin-bottom:0.4rem;">
            You said: “{user_html}”
          </div>

          <div style="font-size:0.95rem; line-height:1.55;">
            {answer_html}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Closest FAQ (for transparency)
    if faq_question:
        st.markdown(
            f"""
            <div class="faq-match">
              <strong>Closest FAQ match:</strong> {faq_question}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Small bottom line with raw intent name
    st.caption(f"Detected intent: `{intent}`")
