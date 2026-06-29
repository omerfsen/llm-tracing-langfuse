import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Optional


class InMemoryVectorStore:
    """Simple TF-IDF based in-memory vector store — no external API needed."""

    def __init__(self):
        self.documents: list[dict] = []
        self.vectors: Optional[np.ndarray] = None
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self._fitted = False

    def add_documents(self, documents: list[dict]) -> None:
        """Add documents (list of dicts with 'text' and optional 'metadata')."""
        self.documents.extend(documents)
        texts = [doc["text"] for doc in self.documents]
        self.vectors = self.vectorizer.fit_transform(texts).toarray()
        self._fitted = True

    def similarity_search(self, query: str, k: int = 3) -> list[dict]:
        """Return top-k most similar documents with scores."""
        if not self._fitted or len(self.documents) == 0:
            return []

        query_vec = self.vectorizer.transform([query]).toarray()
        scores = cosine_similarity(query_vec, self.vectors)[0]
        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "text": self.documents[idx]["text"],
                    "metadata": self.documents[idx].get("metadata", {}),
                    "score": float(scores[idx]),
                })
        return results
