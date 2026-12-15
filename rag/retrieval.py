"""Hybrid retrieval: dense (Gemini embeddings + FAISS) + sparse (BM25), fused with RRF or weighted scores."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .store import Chunk, VectorStore

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "these", "those", "as", "at", "by", "from", "what", "which",
    "who", "how", "do", "does", "did", "i", "you", "we", "they", "he", "she",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None

    def to_dict(self, idx: int) -> dict:
        return {
            "n": idx,
            "source": self.chunk.doc_name,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
        }


class HybridRetriever:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[int] = []
        self._token_cache: dict[int, list[str]] = {}
        self._sig: Optional[tuple[int, int]] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ BM25 lifecycle
    def _ensure_bm25(self) -> None:
        with self._lock:
            sig = self.store.signature()
            if sig == self._sig:
                return
            rows = self.store.all_texts()
            live_ids = {cid for cid, _ in rows}
            # Prune deleted chunk IDs and tokenize only newly added chunks.
            self._token_cache = {cid: toks for cid, toks in self._token_cache.items() if cid in live_ids}
            corpus: list[list[str]] = []
            self._bm25_ids = []
            for cid, text in rows:
                toks = self._token_cache.get(cid)
                if toks is None:
                    toks = tokenize(text) or ["_"]
                    self._token_cache[cid] = toks
                self._bm25_ids.append(cid)
                corpus.append(toks)
            self._bm25 = BM25Okapi(corpus) if corpus else None
            self._sig = sig

    def _sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        self._ensure_bm25()
        tokens = tokenize(query)
        if self._bm25 is None or not tokens or k <= 0:
            return []
        scores = self._bm25.get_scores(tokens)
        n = len(scores)
        if n > k:
            top_idx = np.argpartition(-scores, k - 1)[:k]
            order = top_idx[np.argsort(-scores[top_idx])]
        else:
            order = np.argsort(-scores)
        return [(self._bm25_ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.store.vector_count() == 0:
            return []
        qvec = self.client.embed([query], "RETRIEVAL_QUERY")[0]
        return self.store.search(qvec, k)

    # ------------------------------------------------------------------ public
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
    ) -> list[Hit]:
        top_k = top_k or self.s.top_k
        alpha = self.s.alpha if alpha is None else alpha
        fusion = fusion or self.s.fusion
        fetch_k = max(top_k * self.s.candidate_multiplier, 20)

        dense = self._dense(query, fetch_k) if alpha > 0 else []
        sparse = self._sparse(query, fetch_k) if alpha < 1 else []

        d_rank = {cid: r for r, (cid, _) in enumerate(dense, 1)}
        s_rank = {cid: r for r, (cid, _) in enumerate(sparse, 1)}
        d_score, s_score = dict(dense), dict(sparse)
        candidates = set(d_rank) | set(s_rank)

        fused: dict[int, float] = {}
        if fusion == "weighted":
            def norm(m: dict[int, float]) -> dict[int, float]:
                if not m:
                    return {}
                lo, hi = min(m.values()), max(m.values())
                return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in m.items()}

            dn, sn = norm(d_score), norm(s_score)
            for cid in candidates:
                fused[cid] = alpha * dn.get(cid, 0.0) + (1 - alpha) * sn.get(cid, 0.0)
        else:  # Reciprocal Rank Fusion
            k_rrf = self.s.rrf_k
            for cid in candidates:
                fused[cid] = (
                    alpha * (1 / (k_rrf + d_rank[cid]) if cid in d_rank else 0.0)
                    + (1 - alpha) * (1 / (k_rrf + s_rank[cid]) if cid in s_rank else 0.0)
                )

        top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        chunks = self.store.get_chunks([cid for cid, _ in top])
        return [
            Hit(
                chunk=chunks[cid],
                score=score,
                dense_score=d_score.get(cid),
                dense_rank=d_rank.get(cid),
                bm25_score=s_score.get(cid),
                bm25_rank=s_rank.get(cid),
            )
            for cid, score in top
            if cid in chunks
        ]
