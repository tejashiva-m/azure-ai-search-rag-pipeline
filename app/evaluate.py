"""Small labeled evaluation harness for retrieval quality.

Computes recall@k (is the expected source document in the top-k results?)
and citation presence (does the generated answer carry citations?) over a
hand-labeled query set. Runnable as a script:

    python -m app.evaluate

and exposed through GET /evaluate.
"""

from __future__ import annotations

from .llm import generate_answer
from .search import SearchIndex

# query -> expected source document id
LABELED_QUERIES: list[dict] = [
    {"query": "How much PTO do employees accrue each year?",
     "expected_doc_id": "hr-pto-policy"},
    # Paraphrase: the policy says "PTO"/"leave", never "vacation allowance".
    # Keyword search misses this; vector/hybrid should not.
    {"query": "vacation allowance",
     "expected_doc_id": "hr-pto-policy"},
    {"query": "How do I reset my password and set up MFA?",
     "expected_doc_id": "it-support-vpn-password"},
    {"query": "What is the health insurance enrollment deadline?",
     "expected_doc_id": "benefits-enrollment"},
    {"query": "How do I submit expense receipts for reimbursement?",
     "expected_doc_id": "expense-policy"},
    {"query": "What happens during new hire onboarding in the first week?",
     "expected_doc_id": "onboarding-guide"},
    {"query": "How do I report a phishing email?",
     "expected_doc_id": "security-policy"},
]


def evaluate(index: SearchIndex, top_k: int = 3, mode: str = "hybrid") -> dict:
    per_query = []
    hits = 0
    cited = 0
    for item in LABELED_QUERIES:
        results = index.search(item["query"], mode=mode, top_k=top_k)
        retrieved_doc_ids = [r.chunk.doc_id for r in results]
        hit = item["expected_doc_id"] in retrieved_doc_ids
        hits += int(hit)
        answer = generate_answer(item["query"], results)
        has_citation = bool(answer["citations"])
        cited += int(has_citation)
        per_query.append(
            {
                "query": item["query"],
                "expected_doc_id": item["expected_doc_id"],
                "retrieved_doc_ids": retrieved_doc_ids,
                "hit": hit,
                "has_citation": has_citation,
            }
        )
    total = len(LABELED_QUERIES)
    return {
        "mode": mode,
        "top_k": top_k,
        "queries": total,
        f"recall@{top_k}": round(hits / total, 4) if total else 0.0,
        "citation_rate": round(cited / total, 4) if total else 0.0,
        "per_query": per_query,
    }


def evaluate_all_modes(index: SearchIndex, top_k: int = 3) -> dict:
    return {
        mode: evaluate(index, top_k=top_k, mode=mode)
        for mode in ("keyword", "vector", "hybrid")
    }


def _main() -> None:
    from .documents import SAMPLE_DOCUMENTS, chunk_documents

    index = SearchIndex(chunk_documents(SAMPLE_DOCUMENTS))
    for mode, report in evaluate_all_modes(index).items():
        print(
            f"{mode:8s} recall@3={report['recall@3']:.2f} "
            f"citation_rate={report['citation_rate']:.2f}"
        )
        for row in report["per_query"]:
            mark = "HIT " if row["hit"] else "MISS"
            print(f"  [{mark}] {row['query']!r} -> {row['retrieved_doc_ids']}")


if __name__ == "__main__":
    _main()
