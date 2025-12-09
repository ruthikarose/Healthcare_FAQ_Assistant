# Healthcare FAQ & First-Aid Assistant (SafeConnect-Lite)

Author: **Ruthika Bolla**

This project is a prototype healthcare assistant for CU Denver–style settings.  
It combines:

- A **semantic FAQ retriever** (Sentence-Transformers + FAISS)
- A simple **rule-based intent classifier** (FAQ vs minor first-aid vs emergency)
- A **first-aid guidance engine** driven by `intents.json`
- A **Streamlit UI** for interactive use

⚠️ **Disclaimer:** This tool is for educational purposes only. It is **not** a medical device, diagnosis tool, or emergency service. Users are always advised to call 911 or seek professional care for serious symptoms.

---

## 1. Project Structure

```text
Healthcare_FAQ_Assistant/
├── data/
│   ├── faqs.csv              # FAQ questions + answers
│   ├── intents.json          # First-aid patterns + responses
│   ├── faiss_index.bin       # (optional) saved FAISS index
│   └── faq_emb.npy           # (optional) saved embeddings
├── src/
│   ├── ui_streamlit.py       # Main Streamlit app
│   ├── faq_retrieval.py      # FAQRetriever (embeddings + FAISS)
│   ├── intent_classifier.py  # Rule-based intent classifier
│   ├── safeconnect_module.py # Safety / routing logic (if used)
│   ├── verify_data.py        # Optional data checks
│   └── openai_helper.py      # Local helper for first-aid messaging
├── requirements.txt
└── README.md
