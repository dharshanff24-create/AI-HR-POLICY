"""NLP Preprocessing Pipeline using NLTK.

Implements:
1. Lowercasing
2. Special character removal
3. Tokenization
4. Stopword removal
5. Lemmatization
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

PROJECT_NLTK_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nltk_data")
)
if PROJECT_NLTK_DIR not in nltk.data.path:
    nltk.data.path.insert(0, PROJECT_NLTK_DIR)

REQUIRED_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]

# Fallback minimal English stopwords if NLTK corpus download is unavailable offline
FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "this", "that", "these",
    "those", "i", "me", "my", "we", "our", "you", "your", "he", "she", "it",
    "they", "them", "what", "which", "who", "whom", "when", "where", "why",
    "how", "and", "or", "but", "if", "so", "than", "too", "very", "just",
}


def ensure_nltk_data() -> Dict[str, bool]:
    """Ensure required NLTK datasets are available, downloading if missing."""
    os.makedirs(PROJECT_NLTK_DIR, exist_ok=True)
    status: Dict[str, bool] = {}
    for resource_path, package_name in REQUIRED_NLTK_RESOURCES:
        found = False
        for candidate in (resource_path, f"{resource_path}.zip"):
            try:
                nltk.data.find(candidate)
                found = True
                break
            except (LookupError, PermissionError, OSError):
                continue
        if found:
            status[package_name] = True
            continue
        try:
            downloaded = nltk.download(
                package_name, download_dir=PROJECT_NLTK_DIR, quiet=True
            )
            status[package_name] = bool(downloaded)
            if not downloaded:
                logger.warning(
                    "Failed to download NLTK resource '%s'. Using fallback if needed.",
                    package_name,
                )
        except Exception as exc:
            logger.warning(
                "Error downloading NLTK resource '%s': %s. Using fallback if needed.",
                package_name,
                exc,
            )
            status[package_name] = False
    return status


class NLPProcessor:
    """Handles text normalization, tokenization, stopword removal, and lemmatization."""

    def __init__(self, auto_download: bool = True) -> None:
        self.nltk_status: Dict[str, bool] = {}
        if auto_download:
            self.nltk_status = ensure_nltk_data()

        try:
            stop_words = set(stopwords.words("english"))
        except (LookupError, PermissionError, OSError):
            logger.warning("NLTK stopwords unavailable; falling back to built-in set.")
            stop_words = set(FALLBACK_STOPWORDS)

        # Preserve domain-relevant words like 'off' (e.g., "comp off", "time off")
        stop_words.discard("off")
        stop_words.discard("no")
        stop_words.discard("not")
        self.stop_words = stop_words

        self.lemmatizer = WordNetLemmatizer()

    @staticmethod
    def to_lowercase(text: str) -> str:
        return text.lower().strip()

    @staticmethod
    def remove_special_characters(text: str) -> str:
        # Keep letters, digits, and whitespace; collapse multiple spaces
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text)
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def tokenize(text: str) -> List[str]:
        if not text:
            return []
        try:
            return word_tokenize(text)
        except (LookupError, PermissionError, OSError):
            return text.split()

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        return [tok for tok in tokens if tok not in self.stop_words and len(tok) > 1]

    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        lemmatized: List[str] = []
        for tok in tokens:
            try:
                # Lemmatize as verb first if applicable, then noun
                lemma = self.lemmatizer.lemmatize(tok, pos="v")
                if lemma == tok:
                    lemma = self.lemmatizer.lemmatize(tok, pos="n")
                lemmatized.append(lemma)
            except (LookupError, PermissionError, OSError):
                lemmatized.append(tok)
        return lemmatized

    def preprocess(self, text: str) -> Dict[str, object]:
        """Run the full 5-step NLP preprocessing pipeline on input text."""
        if not isinstance(text, str):
            text = str(text or "")

        lowered = self.to_lowercase(text)
        cleaned = self.remove_special_characters(lowered)
        tokens = self.tokenize(cleaned)
        filtered = self.remove_stopwords(tokens)
        lemmatized = self.lemmatize_tokens(filtered)

        return {
            "raw": text,
            "lowercase": lowered,
            "cleaned": cleaned,
            "tokens": tokens,
            "filtered_tokens": filtered,
            "lemmatized_tokens": lemmatized,
            "processed_text": " ".join(lemmatized),
        }

    def preprocess_text(self, text: str) -> str:
        """Convenience method returning only the final preprocessed string."""
        return str(self.preprocess(text)["processed_text"])
