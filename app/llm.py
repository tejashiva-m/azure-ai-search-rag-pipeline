"""Answer generation: Azure OpenAI interface with extractive fallback.

The integration pattern mirrors a production Azure AI Foundry / Azure OpenAI
deployment: configuration comes from environment variables
(AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, AZURE_OPENAI_DEPLOYMENT), retrieved
chunks are passed as grounding context, and the answer must cite them.

With no environment variables set — the default for this local demo — no
network call is made and the answer is composed extractively from the top
retrieved chunks, with citations. If the variables are set but the call
fails, it also falls back to the extractive answer rather than erroring.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .search import SearchResult, tokenize_keyword

API_VERSION = "2024-10-21"


@dataclass
class AzureOpenAIConfig:
    endpoint: str
    api_key: str
    deployment: str

    @classmethod
    def from_env(cls) -> "AzureOpenAIConfig | None":
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
        api_key = os.environ.get("AZURE_OPENAI_KEY", "").strip()
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "").strip()
        if endpoint and api_key and deployment:
            return cls(
                endpoint=endpoint.rstrip("/"),
                api_key=api_key,
                deployment=deployment,
            )
        return None


def _citations(results: list[SearchResult]) -> list[dict]:
    return [
        {
            "doc_id": r.chunk.doc_id,
            "title": r.chunk.title,
            "source": r.chunk.source,
            "chunk_id": r.chunk.chunk_id,
            "snippet": r.chunk.text[:240],
        }
        for r in results
    ]


def _extractive_answer(question: str, results: list[SearchResult]) -> str:
    if not results:
        return (
            "I could not find anything in the indexed documents that answers "
            "that question."
        )
    query_terms = set(tokenize_keyword(question))
    parts: list[str] = []
    seen_doc_ids: set[str] = set()
    for result in results:
        if result.chunk.doc_id in seen_doc_ids or len(parts) >= 2:
            continue
        seen_doc_ids.add(result.chunk.doc_id)
        sentences = re.split(r"(?<=[.!?])\s+", result.chunk.text)
        relevant = [
            s
            for s in sentences
            if query_terms & set(tokenize_keyword(s))
        ] or sentences[:1]
        parts.append(
            f"According to {result.chunk.title} [{result.chunk.doc_id}]: "
            + " ".join(relevant[:2])
        )
    return " ".join(parts)


def _azure_openai_answer(
    config: AzureOpenAIConfig, question: str, results: list[SearchResult]
) -> str:
    """Call Azure OpenAI chat completions with retrieved chunks as context.

    Only reached when all three AZURE_OPENAI_* environment variables are set.
    In a managed-identity deployment the api-key header would be replaced by
    an Entra ID bearer token (see infra/main.bicep role assignments).
    """
    import httpx

    context = "\n\n".join(
        f"[{r.chunk.doc_id}] {r.chunk.title}\n{r.chunk.text}" for r in results
    )
    response = httpx.post(
        f"{config.endpoint}/openai/deployments/{config.deployment}"
        f"/chat/completions",
        params={"api-version": API_VERSION},
        headers={"api-key": config.api_key, "Content-Type": "application/json"},
        json={
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Answer using only the provided sources. Cite sources "
                        "by their bracketed document id, e.g. [hr-pto-policy]. "
                        "If the sources do not answer the question, say so."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Sources:\n{context}\n\nQuestion: {question}",
                },
            ],
            "temperature": 0.2,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def generate_answer(
    question: str, results: list[SearchResult]
) -> dict:
    """Return {answer, citations, mode} where mode is 'azure-openai' or
    'extractive-fallback'."""
    citations = _citations(results)
    config = AzureOpenAIConfig.from_env()
    if config is not None and results:
        try:
            answer = _azure_openai_answer(config, question, results)
            return {"answer": answer, "citations": citations, "mode": "azure-openai"}
        except Exception:
            # Never fail the request because the model call failed; fall
            # through to the extractive answer.
            pass
    return {
        "answer": _extractive_answer(question, results),
        "citations": citations,
        "mode": "extractive-fallback",
    }
