"""In-memory simulation of Azure AI Search hybrid retrieval.

Mirrors the Azure AI Search pattern:
- keyword search with BM25 ranking (implemented manually, no dependencies);
- vector search with cosine similarity over embeddings;
- hybrid search combining both ranked lists with Reciprocal Rank Fusion
  (RRF, k=60 — the same constant Azure AI Search uses);
- an optional semantic-rerank stub that boosts title/heading matches,
  standing in for the Azure AI Search semantic ranker.

The index lives in memory. In Azure, the same schema (see index-schema.json)
would be created on an Azure AI Search service and queried over REST/SDK.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .documents import Chunk
from .embeddings import STOPWORDS, cosine_similarity, embed

# Keyword tokenization keeps hyphenated identifiers (e.g. error code
# "VPN-503") as single tokens so exact-code queries match exactly.
_KEYWORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

RRF_K = 60


def tokenize_keyword(text: str) -> list[str]:
    return [
        token
        for token in _KEYWORD_RE.findall(text.lower())
        if token not in STOPWORDS
    ]


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    keyword_rank: int | None = None
    vector_rank: int | None = None

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "source": self.chunk.source,
            "text": self.chunk.text,
            "score": round(self.score, 6),
            "keyword_rank": self.keyword_rank,
            "vector_rank": self.vector_rank,
        }


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]], k: int = RRF_K
) -> dict[str, float]:
    """RRF score per id: sum over lists of 1 / (k + rank), rank 1-based."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


class SearchIndex:
    """BM25 + vector index over document chunks."""

    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks: list[Chunk] = []
        self._term_freqs: list[Counter] = []
        self._doc_freq: Counter = Counter()
        self._embeddings: list[list[float]] = []
        self._avg_doc_len = 0.0
        if chunks:
            self.add_chunks(chunks)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        for chunk in chunks:
            tokens = tokenize_keyword(f"{chunk.title} {chunk.text}")
            term_freq = Counter(tokens)
            self.chunks.append(chunk)
            self._term_freqs.append(term_freq)
            for term in term_freq:
                self._doc_freq[term] += 1
            self._embeddings.append(embed(f"{chunk.title} {chunk.text}"))
        total_len = sum(sum(tf.values()) for tf in self._term_freqs)
        self._avg_doc_len = total_len / len(self.chunks) if self.chunks else 0.0
        return len(chunks)

    def __len__(self) -> int:
        return len(self.chunks)

    # -- keyword (BM25) ----------------------------------------------------
    def keyword_search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        query_terms = tokenize_keyword(query)
        if not query_terms or not self.chunks:
            return []
        n_docs = len(self.chunks)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for idx, term_freq in enumerate(self._term_freqs):
            doc_len = sum(term_freq.values()) or 1
            score = 0.0
            for term in query_terms:
                tf = term_freq.get(term, 0)
                if tf == 0:
                    continue
                df = self._doc_freq[term]
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1 - b + b * doc_len / self._avg_doc_len)
                score += idf * (tf * (k1 + 1)) / denom
            if score > 0:
                scored.append((score, idx))
        scored.sort(reverse=True)
        return [
            SearchResult(
                chunk=self.chunks[idx], score=score, keyword_rank=rank
            )
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]

    # -- vector -------------------------------------------------------------
    def vector_search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.chunks:
            return []
        query_vector = embed(query)
        if all(v == 0 for v in query_vector):
            return []
        scored = [
            (cosine_similarity(query_vector, vector), idx)
            for idx, vector in enumerate(self._embeddings)
        ]
        scored = [(s, i) for s, i in scored if s > 0]
        scored.sort(reverse=True)
        return [
            SearchResult(chunk=self.chunks[idx], score=score, vector_rank=rank)
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]

    # -- hybrid (RRF + optional semantic rerank stub) -----------------------
    def hybrid_search(
        self, query: str, top_k: int = 5, semantic_rerank: bool = True
    ) -> list[SearchResult]:
        # Fuse the full ranked lists, not just the top_k, like Azure AI
        # Search does internally before returning the requested page.
        keyword_results = self.keyword_search(query, top_k=len(self.chunks))
        vector_results = self.vector_search(query, top_k=len(self.chunks))
        keyword_rank = {r.chunk.chunk_id: r.keyword_rank for r in keyword_results}
        vector_rank = {r.chunk.chunk_id: r.vector_rank for r in vector_results}
        fused = reciprocal_rank_fusion(
            [
                [r.chunk.chunk_id for r in keyword_results],
                [r.chunk.chunk_id for r in vector_results],
            ]
        )
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        results = [
            SearchResult(
                chunk=by_id[chunk_id],
                score=score,
                keyword_rank=keyword_rank.get(chunk_id),
                vector_rank=vector_rank.get(chunk_id),
            )
            for chunk_id, score in fused.items()
        ]
        if semantic_rerank:
            results = self._semantic_rerank(query, results)
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def _semantic_rerank(
        self, query: str, results: list[SearchResult]
    ) -> list[SearchResult]:
        """Stub for the Azure AI Search semantic ranker: boost results whose
        title contains query terms (title/heading relevance signal)."""
        query_terms = set(tokenize_keyword(query))
        for result in results:
            title_terms = set(tokenize_keyword(result.chunk.title))
            matches = len(query_terms & title_terms)
            if matches:
                result.score *= 1 + 0.15 * matches
        return results

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        semantic_rerank: bool = True,
    ) -> list[SearchResult]:
        if mode == "keyword":
            return self.keyword_search(query, top_k=top_k)
        if mode == "vector":
            return self.vector_search(query, top_k=top_k)
        if mode == "hybrid":
            return self.hybrid_search(
                query, top_k=top_k, semantic_rerank=semantic_rerank
            )
        raise ValueError(f"unknown search mode: {mode!r}")
