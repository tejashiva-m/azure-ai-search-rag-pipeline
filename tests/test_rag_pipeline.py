"""Tests for chunking, embeddings, hybrid search, answers, evaluation, API."""

import math

import pytest
from fastapi.testclient import TestClient

from app.documents import (
    SAMPLE_DOCUMENTS,
    Document,
    chunk_document,
    chunk_documents,
    chunk_text,
)
from app.embeddings import EMBEDDING_DIM, cosine_similarity, embed
from app.evaluate import evaluate, evaluate_all_modes
from app.llm import AzureOpenAIConfig, generate_answer
from app.main import app
from app.search import SearchIndex, reciprocal_rank_fusion


@pytest.fixture(scope="module")
def sample_index() -> SearchIndex:
    return SearchIndex(chunk_documents(SAMPLE_DOCUMENTS))


# -- chunking ---------------------------------------------------------------

def test_chunking_splits_long_text_within_size():
    text = " ".join(f"Sentence number {i} about enterprise policy." for i in range(60))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)


def test_chunking_overlap_shares_content():
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, chunk_size=200, overlap=80)
    assert len(chunks) > 1
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert first_words & second_words, "consecutive chunks should overlap"


def test_chunking_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, overlap=100)


def test_chunk_metadata_and_ids():
    doc = Document(id="doc-1", title="Doc One", text="alpha beta gamma " * 40,
                   source="unit-test")
    chunks = chunk_document(doc, chunk_size=120, overlap=30)
    assert len(chunks) > 1
    assert chunks[0].chunk_id == "doc-1::chunk-0"
    assert all(c.doc_id == "doc-1" and c.title == "Doc One" for c in chunks)
    assert all(c.source == "unit-test" for c in chunks)
    assert chunks[0].metadata["total_chunks"] == len(chunks)


def test_sample_documents_cover_enterprise_topics():
    ids = {d.id for d in SAMPLE_DOCUMENTS}
    assert len(SAMPLE_DOCUMENTS) >= 8
    assert {"hr-pto-policy", "it-support-vpn-password", "security-policy"} <= ids


# -- embeddings ---------------------------------------------------------------

def test_embedding_dimension_and_normalization():
    vector = embed("employees accrue PTO days every year")
    assert len(vector) == EMBEDDING_DIM == 512
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, abs_tol=1e-9)


def test_embedding_synonym_similarity():
    # "vacation" and "PTO" canonicalize to the same concept token.
    vacation = embed("vacation")
    pto = embed("PTO")
    unrelated = embed("invoice")
    assert cosine_similarity(vacation, pto) > cosine_similarity(vacation, unrelated)


# -- search modes ---------------------------------------------------------------

def test_keyword_search_finds_exact_error_code(sample_index):
    results = sample_index.keyword_search("VPN-503", top_k=3)
    assert results
    assert results[0].chunk.doc_id == "it-support-vpn-password"


def test_vector_search_matches_paraphrase_keyword_misses(sample_index):
    # The PTO policy never says "vacation" or "allowance".
    keyword_results = sample_index.keyword_search("vacation allowance", top_k=3)
    vector_results = sample_index.vector_search("vacation allowance", top_k=3)
    assert all(r.chunk.doc_id != "hr-pto-policy" for r in keyword_results)
    assert vector_results[0].chunk.doc_id == "hr-pto-policy"


def test_reciprocal_rank_fusion_scores():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    # b: rank2 + rank1; a: rank1 + rank2 -> equal, both beat c and d.
    assert fused["a"] == pytest.approx(fused["b"])
    assert fused["a"] > fused["c"]
    assert fused["a"] > fused["d"]


def test_hybrid_beats_keyword_and_vector_alone():
    """Controlled corpus: the correct doc is #2 in both single-mode lists,
    so RRF promotes it to #1 — hybrid beats either mode alone.

    - keyword trap: repeats the exact error code, no leave concept
      (digit-bearing tokens are dropped from embeddings, so it is invisible
      to vector search);
    - vector trap: repeats a leave synonym, no error code, and never uses
      the query word "vacation" (invisible to keyword search);
    - correct doc: error code once + PTO (leave concept) once.
    """
    docs = [
        Document(id="keyword-trap", title="Gateway Notes",
                 text="VPN-503 VPN-503 VPN-503 gateway tunnel restart procedure."),
        Document(id="vector-trap", title="Calendar Notes",
                 text="holiday holiday holiday schedule planning calendar."),
        Document(id="correct", title="Remote Access Guide",
                 text="If VPN-503 appears while requesting PTO, contact IT "
                      "before your trip so access is restored in time."),
    ]
    index = SearchIndex(chunk_documents(docs, chunk_size=1000, overlap=0))
    query = "VPN-503 vacation"

    keyword_top = index.keyword_search(query, top_k=3)[0].chunk.doc_id
    vector_top = index.vector_search(query, top_k=3)[0].chunk.doc_id
    hybrid = index.hybrid_search(query, top_k=3, semantic_rerank=False)

    assert keyword_top == "keyword-trap"
    assert vector_top == "vector-trap"
    assert hybrid[0].chunk.doc_id == "correct"
    assert hybrid[0].keyword_rank == 2
    assert hybrid[0].vector_rank == 2


def test_semantic_rerank_boosts_title_match():
    docs = [
        Document(id="body-match", title="General Notes",
                 text="password password reset instructions for everyone."),
        Document(id="title-match", title="Password Reset",
                 text="password reset instructions for everyone here."),
    ]
    index = SearchIndex(chunk_documents(docs, chunk_size=1000, overlap=0))
    plain = index.hybrid_search("password reset", top_k=2, semantic_rerank=False)
    reranked = index.hybrid_search("password reset", top_k=2, semantic_rerank=True)
    plain_score = {r.chunk.doc_id: r.score for r in plain}["title-match"]
    reranked_score = {r.chunk.doc_id: r.score for r in reranked}["title-match"]
    assert reranked_score > plain_score
    assert reranked[0].chunk.doc_id == "title-match"


def test_search_no_match_returns_empty(sample_index):
    assert sample_index.keyword_search("xylophone zebra quantum", top_k=3) == []
    with pytest.raises(ValueError):
        sample_index.search("pto", mode="bogus")


# -- answers --------------------------------------------------------------------

def test_ask_answer_has_citations(sample_index, monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT", raising=False)
    results = sample_index.hybrid_search("How much PTO do employees accrue?")
    generated = generate_answer("How much PTO do employees accrue?", results)
    assert generated["mode"] == "extractive-fallback"
    assert generated["citations"]
    assert generated["citations"][0]["doc_id"] == "hr-pto-policy"
    assert "hr-pto-policy" in generated["answer"]


def test_azure_openai_config_requires_all_env_vars(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT", raising=False)
    assert AzureOpenAIConfig.from_env() is None
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    config = AzureOpenAIConfig.from_env()
    assert config is not None
    assert config.endpoint == "https://example.openai.azure.com"
    assert config.deployment == "gpt-4o-mini"


# -- evaluation -------------------------------------------------------------------

def test_evaluation_hybrid_recall_and_citations(sample_index):
    report = evaluate(sample_index, top_k=3, mode="hybrid")
    assert report["recall@3"] == 1.0
    assert report["citation_rate"] == 1.0
    assert report["queries"] >= 6


def test_evaluation_hybrid_at_least_as_good_as_single_modes(sample_index):
    reports = evaluate_all_modes(sample_index, top_k=3)
    assert reports["hybrid"]["recall@3"] >= reports["keyword"]["recall@3"]
    assert reports["hybrid"]["recall@3"] >= reports["vector"]["recall@3"]
    # The paraphrase query is a keyword miss, so hybrid strictly beats keyword.
    assert reports["hybrid"]["recall@3"] > reports["keyword"]["recall@3"]


# -- API ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_api_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 8
    assert body["chunks"] >= body["documents"]


def test_api_search_modes(client):
    for mode in ("keyword", "vector", "hybrid"):
        response = client.post(
            "/search", json={"query": "password reset MFA", "mode": mode, "top_k": 3}
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert results
        assert "chunk_id" in results[0] and "score" in results[0]
    hybrid = client.post(
        "/search", json={"query": "vacation allowance", "mode": "hybrid"}
    ).json()
    assert hybrid["results"][0]["doc_id"] == "hr-pto-policy"


def test_api_ask_returns_citations(client):
    response = client.post(
        "/ask", json={"query": "How do I report a phishing email?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["citations"]
    assert body["citations"][0]["doc_id"] == "security-policy"


def test_api_ingest_custom_documents_then_restore(client):
    payload = {
        "documents": [
            {"id": "custom-1", "title": "Custom Doc",
             "text": "The quarterly planning offsite is held in Austin."}
        ]
    }
    response = client.post("/ingest", json=payload)
    assert response.status_code == 200
    assert response.json()["documents_indexed"] == 1
    found = client.post(
        "/search", json={"query": "quarterly planning offsite", "mode": "hybrid"}
    ).json()
    assert found["results"][0]["doc_id"] == "custom-1"
    # Restore the sample corpus for other tests / a clean demo state.
    restored = client.post("/ingest", json={})
    assert restored.json()["documents_indexed"] >= 8


def test_api_evaluate(client):
    response = client.get("/evaluate")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"keyword", "vector", "hybrid"}
    assert body["hybrid"]["recall@3"] == 1.0
