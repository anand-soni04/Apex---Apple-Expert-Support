"""Intent classifier combining word n-grams and character boundary n-grams."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from src.utils import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_GOLDEN_SET_PATH,
    INTENT_TAXONOMY,
    clean_text,
    infer_weak_intent,
    load_training_corpus,
)

DEFAULT_FALLBACK_INTENT = "OS_SOFTWARE_UPDATE"


class IntentClassifier:
    """Balanced multinomial logistic regression over word and character TF-IDF features."""

    def __init__(
        self,
        corpus_path: Optional[Path] = None,
        golden_set_path: Optional[Path] = None,
    ):
        self.corpus_path = corpus_path or DEFAULT_CORPUS_PATH
        self.golden_set_path = golden_set_path or DEFAULT_GOLDEN_SET_PATH
        self.classes_ = INTENT_TAXONOMY
        self.model: Optional[LogisticRegression] = None
        self.vectorizer: Optional[FeatureUnion] = None
        self._is_trained = False

    def _train_from_corpus(self) -> None:
        records = load_training_corpus(
            corpus_path=self.corpus_path,
            golden_set_path=self.golden_set_path,
            min_words=3,
        )
        texts = [rec["clean_customer_text"] for rec in records]
        labels = [infer_weak_intent(t) for t in texts]

        self.vectorizer = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        sublinear_tf=True,
                        max_features=12000,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=3,
                        sublinear_tf=True,
                        max_features=18000,
                    ),
                ),
            ]
        )

        features = self.vectorizer.fit_transform(texts)
        self.model = LogisticRegression(
            C=2.5,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )
        self.model.fit(features, labels)
        self._is_trained = True

    def _format_prediction(self, probs_row) -> Dict[str, Any]:
        prob_dict = {
            cls: float(prob) for cls, prob in zip(self.model.classes_, probs_row)
        }
        sorted_probs = dict(
            sorted(prob_dict.items(), key=lambda item: item[1], reverse=True)
        )
        top_intent = next(iter(sorted_probs))
        confidence = sorted_probs[top_intent]
        return {
            "predicted_intent": top_intent,
            "confidence": round(confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in sorted_probs.items()},
        }

    def predict(self, text: str) -> Dict[str, Any]:
        if not self._is_trained:
            self._train_from_corpus()

        cleaned = clean_text(text)
        if not cleaned:
            uniform = round(1.0 / len(INTENT_TAXONOMY), 4)
            return {
                "predicted_intent": DEFAULT_FALLBACK_INTENT,
                "confidence": 0.0,
                "probabilities": {intent: uniform for intent in INTENT_TAXONOMY},
            }

        features = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(features)[0]
        return self._format_prediction(probs)

    def batch_predict(self, texts: List[str]) -> List[Dict[str, Any]]:
        if not self._is_trained:
            self._train_from_corpus()
        if not texts:
            return []

        cleaned_texts = [clean_text(t) for t in texts]
        features = self.vectorizer.transform(cleaned_texts)
        probs_matrix = self.model.predict_proba(features)

        results: List[Dict[str, Any]] = []
        uniform = round(1.0 / len(INTENT_TAXONOMY), 4)
        for cleaned, probs_row in zip(cleaned_texts, probs_matrix):
            if not cleaned:
                results.append(
                    {
                        "predicted_intent": DEFAULT_FALLBACK_INTENT,
                        "confidence": 0.0,
                        "probabilities": {intent: uniform for intent in INTENT_TAXONOMY},
                    }
                )
            else:
                results.append(self._format_prediction(probs_row))
        return results
