"""Intent Classification Module using TF-IDF + Logistic Regression."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .nlp_processor import NLPProcessor

CONVERSATIONAL_INTENTS: Dict[str, List[str]] = {
    "greeting": [
        "hi",
        "hello",
        "hey",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
        "hi assistant",
        "hello hr bot",
        "greetings",
        "vanakkam",
    ],
    "thanks": [
        "thank you",
        "thanks",
        "thanks a lot",
        "thank you so much",
        "appreciate your help",
        "that was helpful",
        "great thanks",
        "nandri",
    ],
    "help": [
        "help",
        "help me",
        "what can you do",
        "how can you help me",
        "what topics do you cover",
        "show commands",
        "list hr policies",
        "how to use this assistant",
    ],
}


class IntentClassifier:
    """Classifies user queries into HR policy or conversational intents."""

    def __init__(self, nlp_processor: NLPProcessor) -> None:
        self.nlp = nlp_processor
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.classifier = LogisticRegression(max_iter=1000, C=5.0, random_state=42)
        self.is_trained = False
        self.classes_: List[str] = []

    def train(self, policies: List[Dict]) -> None:
        """Train intent classifier using conversational examples and policy questions."""
        texts: List[str] = []
        labels: List[str] = []

        for intent, phrases in CONVERSATIONAL_INTENTS.items():
            for phrase in phrases:
                processed = self.nlp.preprocess_text(phrase)
                if processed:
                    texts.append(processed)
                    labels.append(intent)

        for policy in policies:
            intent = policy.get("intent", "general_faq")
            # Avoid colliding 'general_faq' with 'help' unless distinct
            candidates = list(policy.get("sample_questions", []))
            if policy.get("title"):
                candidates.append(policy["title"])
            for q in candidates:
                processed = self.nlp.preprocess_text(q)
                if processed:
                    texts.append(processed)
                    labels.append(intent)

        if not texts:
            self.is_trained = False
            return

        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.classes_ = list(self.classifier.classes_)
        self.is_trained = True

    def predict(self, query: str) -> Tuple[str, float, Dict[str, float]]:
        """Predict intent and confidence for a raw user query."""
        if not self.is_trained:
            return "unknown", 0.0, {}

        processed = self.nlp.preprocess_text(query)
        if not processed:
            return "unknown", 0.0, {}

        X = self.vectorizer.transform([processed])
        # If no known vocabulary terms matched at all, return unknown
        if X.nnz == 0:
            return "unknown", 0.0, {}

        probs = self.classifier.predict_proba(X)[0]
        best_idx = int(np.argmax(probs))
        best_intent = str(self.classes_[best_idx])
        best_conf = float(probs[best_idx])

        prob_map = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(self.classes_, probs)
        }
        return best_intent, round(best_conf, 4), prob_map
