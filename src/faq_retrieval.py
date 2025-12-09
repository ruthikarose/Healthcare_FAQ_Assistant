# src/faq_retrieval.py

import pathlib
from typing import List, Dict

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss

# Paths
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "faqs.csv"
INDEX_PATH = ROOT / "data" / "faiss_index.bin"
EMB_PATH = ROOT / "data" / "faq_emb.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class FAQRetriever:
    """
    Semantic FAQ retriever using Sentence-Transformers + FAISS.
    """

    def __init__(self, df: pd.DataFrame, model_name: str = MODEL_NAME):
        self.df = df.reset_index(drop=True)
        self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.dim = self.model.get_sentence_embedding_dimension()

    def build(self) -> "FAQRetriever":
        """
        Build a FAISS index from the FAQ dataframe and save embeddings + index.
        """
        questions: List[str] = self.df["question"].astype(str).tolist()

        # Encode and normalize (so inner product ~= cosine similarity)
        embs = self.model.encode(
            questions,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Save embeddings
        np.save(EMB_PATH, embs)

        # Build FAISS index
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embs.astype(np.float32))

        # Save index to disk
        faiss.write_index(self.index, str(INDEX_PATH))
        return self

    def load(self) -> "FAQRetriever":
        """
        Load an existing FAISS index from disk.
        """
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {INDEX_PATH}. "
                f"Call build() first to create it."
            )
        self.index = faiss.read_index(str(INDEX_PATH))
        return self

    def ensure_index(self) -> "FAQRetriever":
        """
        Build the index if it doesn't exist yet, otherwise load it.
        """
        if INDEX_PATH.exists():
            return self.load()
        else:
            return self.build()

    def search(self, query: str, k: int = 3) -> List[Dict]:
        """
        Search for the top-k most similar FAQ entries.
        """
        if self.index is None:
            raise RuntimeError("Index is not loaded. Call ensure_index(), build() or load() first.")

        q_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        scores, idxs = self.index.search(q_emb, k)  # inner product ~ cosine
        results: List[Dict] = []

        for rank, (i, s) in enumerate(zip(idxs[0], scores[0]), start=1):
            row = self.df.iloc[int(i)]
            results.append(
                {
                    "rank": rank,
                    "score": float(s),
                    "question": str(row["question"]),
                    "answer": str(row["answer"]),
                }
            )
        return results


if __name__ == "__main__":
    # Load FAQ data
    df = pd.read_csv(DATA_PATH)
    assert {"question", "answer"}.issubset(df.columns), "faqs.csv must have 'question' and 'answer' columns."

    retriever = FAQRetriever(df).ensure_index()

    # Quick manual tests
    test_queries = [
        "How do I book a counseling appointment?",
        "What are the wellness center hours?",
        "Is student health insurance required?",
    ]

    for q in test_queries:
        print(f"\nQ: {q}")
        for r in retriever.search(q, k=3):
            print(f"  {r['rank']}. (score={r['score']:.3f}) {r['question']}  →  {r['answer'][:90]}...")
