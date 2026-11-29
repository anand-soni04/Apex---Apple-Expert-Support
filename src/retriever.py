"""Hybrid lexical (TF-IDF) and latent semantic (TruncatedSVD) historical resolution retriever."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer

from src.utils import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_GOLDEN_SET_PATH,
    clean_text,
    load_training_corpus,
)


class HistoricalResolutionRetriever:
    """Retrieves top-k historical Apple Support replies using hybrid lexical + LSA similarity."""

    def __init__(
        self,
        corpus_path: Optional[Path] = None,
        golden_set_path: Optional[Path] = None,
        max_index_size: int = 5000,
        lexical_weight: float = 0.65,
        semantic_weight: float = 0.35,
    ):
        self.corpus_path = corpus_path or DEFAULT_CORPUS_PATH
        self.golden_set_path = golden_set_path or DEFAULT_GOLDEN_SET_PATH
        self.max_index_size = max_index_size
        self.lexical_weight = lexical_weight
        self.semantic_weight = semantic_weight

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.svd: Optional[TruncatedSVD] = None
        self.normalizer = Normalizer(copy=False)
        self.lexical_matrix = None
        self.semantic_matrix: Optional[np.ndarray] = None
        self.indexed_items: List[Dict[str, str]] = []
        self._is_indexed = False

    def build_index(self) -> None:
        records = load_training_corpus(
            corpus_path=self.corpus_path,
            golden_set_path=self.golden_set_path,
            min_words=3,
        )

        documents: List[str] = []
        self.indexed_items = []
        for rec in records:
            agent_reply = rec["clean_agent_text"]
            if len(agent_reply) < 15:
                continue
            documents.append(rec["clean_customer_text"])
            self.indexed_items.append(
                {
                    "customer_tweet_id": rec["customer_tweet_id"],
                    "customer_query": rec["raw_customer_text"],
                    "historical_reply": agent_reply,
                    "created_at": rec["created_at"],
                }
            )
            if len(self.indexed_items) >= self.max_index_size:
                break

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.85,
            sublinear_tf=True,
        )
        self.lexical_matrix = self.vectorizer.fit_transform(documents)

        n_components = min(128, max(2, self.lexical_matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        dense_proj = self.svd.fit_transform(self.lexical_matrix)
        self.semantic_matrix = self.normalizer.fit_transform(dense_proj)
        self._is_indexed = True

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self._is_indexed:
            self.build_index()

        cleaned_query = clean_text(query)
        if not cleaned_query or not self.indexed_items:
            return []

        q_lex = self.vectorizer.transform([cleaned_query])
        lex_scores = cosine_similarity(q_lex, self.lexical_matrix)[0]

        q_sem = self.normalizer.transform(self.svd.transform(q_lex))
        sem_scores = (q_sem @ self.semantic_matrix.T)[0]

        blended_scores = (
            self.lexical_weight * lex_scores + self.semantic_weight * sem_scores
        )
        top_indices = blended_scores.argsort()[::-1][:top_k]

        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            score = float(blended_scores[idx])
            if score > 0.08:
                match = self.indexed_items[idx]
                results.append(
                    {
                        "customer_tweet_id": match["customer_tweet_id"],
                        "historical_customer_query": match["customer_query"],
                        "historical_apple_reply": match["historical_reply"],
                        "similarity_score": round(score, 4),
                        "lexical_score": round(float(lex_scores[idx]), 4),
                        "semantic_score": round(float(sem_scores[idx]), 4),
                    }
                )
        return results
