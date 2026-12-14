"""FastAPI app for the Azure AI Search-style RAG pipeline demo.

Endpoints:
- GET  /health    service status and index size
- POST /ingest    (re)build the index from sample or supplied documents
- POST /search    keyword | vector | hybrid search
- POST /ask       grounded answer with citations
- GET  /evaluate  recall@k + citation rate per search mode

Run locally:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .documents import SAMPLE_DOCUMENTS, Document, chunk_documents
from .evaluate import evaluate_all_modes
from .llm import AzureOpenAIConfig, generate_answer
from .search import SearchIndex

app = FastAPI(
    title="Azure AI Search RAG Pipeline (local demo)",
    description=(
        "Hybrid keyword + vector search with Reciprocal Rank Fusion, "
        "mirroring Azure AI Search / Azure OpenAI RAG patterns. "
        "Runs fully locally; no real Azure calls."
    ),
    version="0.1.0",
)

_index = SearchIndex(chunk_documents(SAMPLE_DOCUMENTS))
_document_count = len(SAMPLE_DOCUMENTS)


class IngestDocument(BaseModel):
    id: str
    title: str
    text: str
    source: str = "api-ingest"


class IngestRequest(BaseModel):
    documents: list[IngestDocument] | None = Field(
        default=None,
        description="Documents to index. Omit to (re)index the bundled samples.",
    )
    chunk_size: int = 400
    overlap: int = 80


class SearchRequest(BaseModel):
    query: str
    mode: str = Field(default="hybrid", pattern="^(keyword|vector|hybrid)$")
    top_k: int = Field(default=5, ge=1, le=50)
    semantic_rerank: bool = True


class AskRequest(BaseModel):
    query: str
    top_k: int = Field(default=3, ge=1, le=20)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents": _document_count,
        "chunks": len(_index),
        "azure_openai_configured": AzureOpenAIConfig.from_env() is not None,
        "answer_mode": (
            "azure-openai"
            if AzureOpenAIConfig.from_env() is not None
            else "extractive-fallback"
        ),
    }


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    global _index, _document_count
    if request.documents:
        documents = [
            Document(id=d.id, title=d.title, text=d.text, source=d.source)
            for d in request.documents
        ]
    else:
        documents = SAMPLE_DOCUMENTS
    chunks = chunk_documents(
        documents, chunk_size=request.chunk_size, overlap=request.overlap
    )
    _index = SearchIndex(chunks)
    _document_count = len(documents)
    return {
        "documents_indexed": _document_count,
        "chunks_indexed": len(_index),
        "chunk_size": request.chunk_size,
        "overlap": request.overlap,
    }


@app.post("/search")
def search(request: SearchRequest) -> dict:
    results = _index.search(
        request.query,
        mode=request.mode,
        top_k=request.top_k,
        semantic_rerank=request.semantic_rerank,
    )
    return {
        "query": request.query,
        "mode": request.mode,
        "results": [r.to_dict() for r in results],
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    results = _index.hybrid_search(request.query, top_k=request.top_k)
    generated = generate_answer(request.query, results)
    return {"query": request.query, **generated}


@app.get("/evaluate")
def evaluate(top_k: int = 3) -> dict:
    return evaluate_all_modes(_index, top_k=top_k)
