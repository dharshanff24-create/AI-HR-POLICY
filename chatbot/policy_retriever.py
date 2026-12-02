"""Policy Retrieval Engine using TF-IDF Vectorization and Cosine Similarity."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .nlp_processor import NLPProcessor


class PolicyRetriever:
    """Retrieves the most relevant HR policies or uploaded document chunks."""

    def __init__(
        self,
        nlp_processor: NLPProcessor,
        similarity_threshold: float = 0.15,
    ) -> None:
        self.nlp = nlp_processor
        self.similarity_threshold = similarity_threshold
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.documents: List[Dict] = []
        self.tfidf_matrix = None

    def _build_searchable_text(self, item: Dict) -> str:
        """Combine title, category, sample questions, and answer for rich matching."""
        parts = [
            item.get("title", ""),
            item.get("category", ""),
            " ".join(item.get("sample_questions", [])),
            item.get("answer", ""),
        ]
        raw_combined = " ".join(p for p in parts if p)
        return self.nlp.preprocess_text(raw_combined)

    def fit(
        self,
        policies: List[Dict],
        uploaded_chunks: Optional[List[Dict]] = None,
    ) -> None:
        """Index both core HR policies and optional uploaded document chunks."""
        combined_docs: List[Dict] = []

        for policy in policies:
            combined_docs.append(
                {
                    "id": policy.get("id", ""),
                    "category": policy.get("category", "General"),
                    "intent": policy.get("intent", "general_faq"),
                    "title": policy.get("title", ""),
                    "title_ta": policy.get("title_ta", ""),
                    "answer": policy.get("answer", ""),
                    "answer_ta": policy.get("answer_ta", ""),
                    "sample_questions": policy.get("sample_questions", []),
                    "source": policy.get("source", "sample_internship_policy"),
                    "verified": False,
                }
            )

        if uploaded_chunks:
            for chunk in uploaded_chunks:
                combined_docs.append(
                    {
                        "id": chunk.get("id", ""),
                        "category": "Uploaded Document",
                        "intent": "uploaded_document",
                        "title": chunk.get("title", "Uploaded Policy Excerpt"),
                        "title_ta": "பதிவேற்றப்பட்ட ஆவணப் பகுதி",
                        "answer": chunk.get("content", ""),
                        "answer_ta": chunk.get("content", ""),
                        "sample_questions": [],
                        "source": "uploaded_document",
                        "filename": chunk.get("filename", "document"),
                        "verified": False,
                    }
                )

        self.documents = combined_docs
        if not self.documents:
            self.tfidf_matrix = None
            return

        corpus = [self._build_searchable_text(doc) for doc in self.documents]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """Return top-k matching policies/chunks sorted by cosine similarity."""
        if self.tfidf_matrix is None or not self.documents:
            return []

        processed_query = self.nlp.preprocess_text(query)
        if not processed_query:
            return []

        query_vec = self.vectorizer.transform([processed_query])
        if query_vec.nnz == 0:
            return []

        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results: List[Dict] = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score <= 0.0:
                continue
            doc = self.documents[int(idx)]
            results.append(
                {
                    "policy": doc,
                    "similarity_score": round(score, 4),
                    "meets_threshold": score >= self.similarity_threshold,
                }
            )
        return results
