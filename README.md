# Azure AI Search RAG Pipeline (Local Demo)

A working Retrieval-Augmented Generation (RAG) pipeline that **mirrors the
Azure AI Search / Azure OpenAI patterns** used in enterprise AI solutions:
document ingestion and chunking, hybrid keyword + vector search with
Reciprocal Rank Fusion, grounded answers with citations, and a labeled
evaluation harness — served as a FastAPI backend.

It runs **fully locally with no Azure account and no API keys**. The search
index is an in-memory simulation of Azure AI Search behavior, and the Azure
deployment it mirrors is described as reference artifacts
(`index-schema.json`, `infra/main.bicep`). See [Demo limits](#demo-limits)
for exactly what is real and what is simulated.

## What it does

- **Ingestion**: 8 bundled sample enterprise documents (HR PTO policy,
  benefits enrollment, IT support/VPN, security policy, onboarding, expenses,
  remote work, SharePoint document management), chunked with configurable
  size/overlap and metadata (source, title, chunk id). Custom documents can
  be ingested through the API.
- **Hybrid search** simulating Azure AI Search:
  - keyword search with a hand-implemented **BM25** ranker (exact terms and
    identifiers like error code `VPN-503`);
  - **vector search** with cosine similarity over 512-dimensional
    hash-based demo embeddings, including a small synonym map so paraphrases
    match (query "vacation allowance" finds the PTO policy, which never uses
    those words);
  - **Reciprocal Rank Fusion** (k=60, the Azure AI Search constant) to
    combine both ranked lists;
  - an optional **semantic-rerank stub** that boosts title matches, standing
    in for the Azure AI Search semantic ranker.
  - A unit test proves hybrid beats either mode alone on a controlled
    corpus: the correct document ranks #2 in both single-mode lists and RRF
    promotes it to #1.
- **Grounded answers with citations**: `/ask` retrieves chunks and composes
  an answer that cites source documents. If `AZURE_OPENAI_ENDPOINT`,
  `AZURE_OPENAI_KEY`, and `AZURE_OPENAI_DEPLOYMENT` are set, it calls Azure
  OpenAI chat completions with the chunks as grounding context; otherwise it
  falls back to extractive answer composition. The integration pattern is
  isolated in `app/llm.py`.
- **Evaluation harness**: 7 hand-labeled queries with expected source
  documents; computes recall@k and citation rate per search mode.
  Current results on the sample corpus: keyword recall@3 = **0.86**,
  vector = **1.00**, hybrid = **1.00**, hybrid citation rate = **1.00**
  (the keyword miss is the "vacation allowance" paraphrase).
- **Reference Azure artifacts**: `index-schema.json` (Azure AI Search index
  definition with HNSW vector config and semantic configuration) and
  `infra/main.bicep` (AI Search, Azure OpenAI, Storage, Key Vault, App
  Service with managed identity and least-privilege RBAC role assignments).

## Architecture

```
                ┌────────────────────────────────────────────┐
  documents ───▶│ ingestion: chunking + metadata             │
  (sample /     │ (mirrors: Blob/SharePoint indexer)         │
   API)         └──────────────┬─────────────────────────────┘
                               ▼
                ┌────────────────────────────────────────────┐
                │ in-memory index (simulates Azure AI Search)│
                │  ├─ BM25 keyword index                     │
                │  └─ 512-dim hash embeddings (vector index) │
                └──────────────┬─────────────────────────────┘
                               ▼
   query ──────▶ hybrid search: BM25 + vector ─▶ RRF fusion
                               │        └─▶ semantic rerank stub (title boost)
                               ▼
                ┌────────────────────────────────────────────┐
                │ answer generation (app/llm.py)             │
                │  ├─ Azure OpenAI if env vars configured    │
                │  └─ extractive fallback with citations     │
                └────────────────────────────────────────────┘
```

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# run the API
uvicorn app.main:app --reload
# interactive docs at http://127.0.0.1:8000/docs
```

Try it:

```bash
curl http://127.0.0.1:8000/health

# hybrid search — paraphrase query keyword search alone would miss
curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "vacation allowance", "mode": "hybrid", "top_k": 3}'

# exact identifier — keyword search territory
curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "VPN-503", "mode": "keyword"}'

# grounded answer with citations
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query": "How much PTO do employees accrue?"}'

# ingest your own documents (omit "documents" to restore the samples)
curl -X POST http://127.0.0.1:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"documents": [{"id": "doc-1", "title": "My Doc",
        "text": "Quarterly planning happens in Austin."}],
       "chunk_size": 400, "overlap": 80}'

# retrieval evaluation: recall@k + citation rate per mode
curl http://127.0.0.1:8000/evaluate
python -m app.evaluate   # same harness as a script
```

Optional Azure OpenAI wiring (not required; without these the extractive
fallback is used and no network call is made):

```bash
export AZURE_OPENAI_ENDPOINT="https://<resource>.openai.azure.com"
export AZURE_OPENAI_KEY="<key>"
export AZURE_OPENAI_DEPLOYMENT="<chat-deployment-name>"
```

Tests (22 tests):

```bash
python -m pytest -q
```

Docker:

```bash
docker build -t azure-ai-search-rag-pipeline .
docker run -p 8000:8000 azure-ai-search-rag-pipeline
```

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Status, document/chunk counts, answer mode |
| `POST /ingest` | (Re)build the index from supplied or sample documents; configurable `chunk_size`/`overlap` |
| `POST /search` | `mode`: `keyword` \| `vector` \| `hybrid`; optional `semantic_rerank` |
| `POST /ask` | Hybrid retrieval + grounded answer with citations |
| `GET /evaluate` | recall@k and citation rate for all three modes |

## How this maps to the AI Solutions Architect role

This project was built to demonstrate the solution patterns in an
AI Solutions Architect (Contractor) role focused on Microsoft Azure,
Azure AI Foundry, and Copilot Studio. It mirrors the patterns; it is not a
production Azure deployment (see Demo limits).

| Role area | Where it shows up here |
| --- | --- |
| RAG with Azure AI Search and enterprise data sources | Hybrid BM25 + vector search with RRF and semantic rerank (`app/search.py`); `index-schema.json` mirrors the Azure AI Search index definition (fields, HNSW vector config, semantic configuration); sample corpus stands in for SharePoint/Blob enterprise sources |
| Azure AI Foundry / Azure OpenAI application development | `app/llm.py` isolates the Azure OpenAI chat-completions integration (env-based config, grounding context, citation instructions) with a working extractive fallback |
| Backend services and APIs for AI applications | FastAPI service (`app/main.py`) with ingestion, search, ask, and evaluation endpoints |
| Document processing and data retrieval workflows | Chunking with size/overlap and metadata (`app/documents.py`), ingestion API, source/title/chunk-id citation metadata |
| Testing, evaluation, production readiness | 22-test pytest suite, labeled evaluation harness (recall@k, citation rate) runnable as script and API, GitHub Actions CI |
| Azure infrastructure: App Services, Storage, Key Vault, Entra ID / Managed Identities / RBAC | `infra/main.bicep` reference template: AI Search, Azure OpenAI (local auth disabled), Storage, Key Vault (RBAC model), App Service with system-assigned managed identity and Search Index Data Contributor / Cognitive Services OpenAI User / Key Vault Secrets User role assignments |
| CI/CD with GitHub Actions | `.github/workflows/ci.yml` runs the test suite on push/PR |
| Copilot Studio vs. custom Azure-hosted solutions | This is the custom Azure-hosted side of that decision: a code-first RAG backend an agent (Copilot Studio custom connector/action, or any client) could call over REST |

## Demo limits

Read this before drawing conclusions about production experience:

- **Embeddings are hash-based demo embeddings** (512-dimensional feature
  hashing with a small hand-written synonym map), not a real embedding
  model. 512 dimensions is deliberate — 64 dimensions caused ranking
  collisions in a sibling demo. A production version would call an Azure
  OpenAI embedding deployment through Azure AI Foundry.
- **The search index is an in-memory simulation** of Azure AI Search
  behavior (BM25, cosine vector search, RRF, title-boost rerank stub). No
  Azure AI Search service is contacted. `index-schema.json` is the index
  definition this simulation mirrors.
- **Answers are extractive unless Azure OpenAI environment variables are
  configured.** With no env vars, no network call is made; the answer is
  composed from retrieved sentences with citations. The Azure OpenAI code
  path follows the standard chat-completions pattern but is untested
  against a live resource here.
- **The Bicep template is uncompiled** (no Azure CLI in the authoring
  environment) and has never been deployed. Review SKUs, names, and role
  assignments, and run `az bicep build`, before any real use.
- The sample documents are fictional, written for this demo. The synonym
  map and evaluation queries are tuned to this small corpus, so the recall
  numbers demonstrate the harness, not production retrieval quality.
- Nothing here claims production Azure AI Search or Azure AI Foundry
  experience; it demonstrates the architecture and implementation patterns
  locally.

## Repository structure

```
.
├── app/
│   ├── main.py          # FastAPI app: /health /ingest /search /ask /evaluate
│   ├── documents.py     # sample enterprise docs + chunking with metadata
│   ├── embeddings.py    # 512-dim hash embeddings + synonym canonicalization
│   ├── search.py        # BM25 + vector + RRF hybrid index (AI Search simulation)
│   ├── llm.py           # Azure OpenAI interface + extractive fallback
│   └── evaluate.py      # labeled evaluation harness (recall@k, citations)
├── tests/
│   └── test_rag_pipeline.py
├── infra/
│   └── main.bicep       # reference Azure infrastructure (uncompiled)
├── index-schema.json    # reference Azure AI Search index definition
├── .github/workflows/ci.yml
├── Dockerfile
├── requirements.txt
└── README.md
```
