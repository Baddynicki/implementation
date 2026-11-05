from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from slm_legal_bench.text_prep import preprocess_text


@dataclass
class BM25Document:
    doc_id: str
    text: str


class AILABM25Retriever:
    def __init__(self, documents: Sequence[BM25Document]):
        self.documents = list(documents)
        self.doc_ids = [d.doc_id for d in self.documents]
        self.tokenized_corpus = [preprocess_text(d.text) for d in self.documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query_text: str, top_k: int = 100) -> List[Tuple[str, float]]:
        query_tokens = preprocess_text(query_text)
        scores = self.bm25.get_scores(query_tokens)
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.doc_ids[i], float(scores[i])) for i in ranked_idx]