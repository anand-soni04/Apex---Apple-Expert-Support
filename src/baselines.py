"""Baseline models for benchmarking intent classification, escalation, and reply generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.retriever import HistoricalResolutionRetriever
from src.utils import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_GOLDEN_SET_PATH,
    infer_weak_intent,
    load_training_corpus,
)

TRIVIAL_STATIC_TEMPLATE = (
    "Thanks for reaching out! We'd like to help you with your device. "
    "Please send us a DM with your exact device model and iOS version: https://support.apple.com/contact"
)


class TrivialBaseline:
    """Majority-class intent baseline that auto-handles every query with a fixed template."""

    def __init__(self):
        self.majority_intent = "OS_SOFTWARE_UPDATE"

    def predict(self, customer_text: str) -> Dict[str, Any]:
        return {
            "predicted_intent": self.majority_intent,
            "confidence": 0.54,
            "should_escalate": False,
            "escalation_reason": "NONE_AUTO_HANDLE",
            "stated_explanation": "Trivial baseline default auto-handle.",
            "draft_reply": TRIVIAL_STATIC_TEMPLATE,
            "grounding_exemplars": [],
        }

    def batch_predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict(t) for t in texts]


class SimpleBaseline:
    """Word-level TF-IDF classifier, 4-keyword escalation heuristic, and 1-NN verbatim reply."""

    _NAIVE_KEYWORDS = ("broken", "refund", "locked", "sue")

    def __init__(
        self,
        corpus_path: Optional[Path] = None,
        golden_set_path: Optional[Path] = None,
    ):
        self.corpus_path = corpus_path or DEFAULT_CORPUS_PATH
        self.golden_set_path = golden_set_path or DEFAULT_GOLDEN_SET_PATH
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = LogisticRegression(max_iter=500)
        self.retriever = HistoricalResolutionRetriever(
            self.corpus_path, self.golden_set_path
        )
        self._is_trained = False

    def train(self) -> None:
        records = load_training_corpus(
            corpus_path=self.corpus_path,
            golden_set_path=self.golden_set_path,
            min_words=3,
        )
        texts = [rec["clean_customer_text"] for rec in records]
        labels = [infer_weak_intent(t) for t in texts]

        features = self.vectorizer.fit_transform(texts)
        self.model.fit(features, labels)
        self.retriever.build_index()
        self._is_trained = True

    def predict(self, customer_text: str) -> Dict[str, Any]:
        if not self._is_trained:
            self.train()

        lowered = customer_text.lower()
        features = self.vectorizer.transform([lowered])
        pred_intent = self.model.predict(features)[0]
        probs = self.model.predict_proba(features)[0]
        confidence = float(max(probs))

        should_escalate = any(kw in lowered for kw in self._NAIVE_KEYWORDS)
        reason = "NAIVE_KEYWORD_TRIGGER" if should_escalate else "NONE_AUTO_HANDLE"
        explanation = (
            "Triggered by naive keyword match in text."
            if should_escalate
            else "No naive keyword detected."
        )

        hits = self.retriever.retrieve(customer_text, top_k=1)
        if hits:
            draft_reply = hits[0]["historical_apple_reply"]
            exemplars = [hits[0]]
        else:
            draft_reply = TRIVIAL_STATIC_TEMPLATE
            exemplars = []

        return {
            "predicted_intent": pred_intent,
            "confidence": round(confidence, 4),
            "should_escalate": should_escalate,
            "escalation_reason": reason,
            "stated_explanation": explanation,
            "draft_reply": draft_reply,
            "grounding_exemplars": exemplars,
        }

    def batch_predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        if not self._is_trained:
            self.train()
        return [self.predict(t) for t in texts]
