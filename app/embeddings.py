"""Hash-based demo embeddings.

In production this module would call an Azure OpenAI embedding deployment
(e.g. text-embedding-3-small) through Azure AI Foundry. Locally it produces
deterministic 512-dimensional feature-hashing vectors so the vector-search
mechanics (cosine similarity, hybrid fusion) work with no API keys.

512 dimensions is deliberate: a sibling demo used 64 dimensions and suffered
ranking collisions between unrelated passages.

Two demo-only touches make the vectors behave a little more like semantic
embeddings than raw keyword counts:
- a small synonym map canonicalizes related terms (vacation / holiday / PTO
  all map to one concept token), so vector search can match paraphrases that
  keyword search misses;
- tokens containing digits (error codes, IDs) are dropped, mirroring how
  semantic embeddings are weak on exact identifiers — which is exactly why
  Azure AI Search hybrid search pairs vectors with BM25 keyword search.
"""

from __future__ import annotations

import hashlib
import math
import re

EMBEDDING_DIM = 512

STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "for", "in", "on", "at",
    "is", "are", "was", "were", "be", "been", "do", "does", "did", "how",
    "what", "when", "where", "who", "why", "can", "i", "my", "me", "we",
    "you", "your", "it", "this", "that", "with", "from", "by", "as", "if",
    "up", "so", "much", "many",
}

# Demo synonym canonicalization: surface form -> concept token.
SYNONYMS = {
    "pto": "concept_leave",
    "vacation": "concept_leave",
    "holiday": "concept_leave",
    "leave": "concept_leave",
    "healthcare": "concept_benefits",
    "insurance": "concept_benefits",
    "medical": "concept_benefits",
    "benefits": "concept_benefits",
    "credential": "concept_auth",
    "credentials": "concept_auth",
    "password": "concept_auth",
    "authenticator": "concept_auth",
    "mfa": "concept_auth",
    "reimbursement": "concept_expense",
    "expense": "concept_expense",
    "expenses": "concept_expense",
    "receipt": "concept_expense",
    "receipts": "concept_expense",
    "onboarding": "concept_onboarding",
    "orientation": "concept_onboarding",
    "laptop": "concept_device",
    "notebook": "concept_device",
    "computer": "concept_device",
    "phishing": "concept_security",
    "security": "concept_security",
    "remote": "concept_remote",
    "hybrid": "concept_remote",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize_for_embedding(text: str) -> list[str]:
    """Lowercase word tokens, stopwords and digit-bearing tokens removed,
    synonyms canonicalized to concept tokens.

    Digit-bearing tokens (error codes like "VPN-503", IDs, numbers) are
    dropped whole rather than split, so exact identifiers only match through
    keyword search — the reason hybrid search pairs the two.
    """
    tokens = []
    for token in _TOKEN_RE.findall(text.lower()):
        if token in STOPWORDS or any(ch.isdigit() for ch in token):
            continue
        tokens.append(SYNONYMS.get(token, token))
    return tokens


def embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Feature-hashing embedding, L2-normalized. Deterministic."""
    vector = [0.0] * dim
    counts: dict[str, int] = {}
    for token in tokenize_for_embedding(text):
        counts[token] = counts.get(token, 0) + 1
    for token, count in counts.items():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        # Sublinear term frequency so repeated words don't dominate.
        vector[index] += 1.0 + math.log(count)
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    # Vectors from embed() are already normalized, but compute the full
    # cosine so this also works on unnormalized inputs.
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
