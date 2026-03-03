# RAG System

A retrieval-augmented generation pipeline with intelligent query routing and cost optimisation. Built to answer questions over a document corpus using semantic search, with automatic model selection based on query complexity.

## What it does

Standard RAG systems send every query to the same model regardless of complexity. This system classifies each query first, then routes it to the appropriate model — reducing cost by 60-80% without sacrificing answer quality.

## Architecture

```
User query
    ↓
Query classifier    → simple / complex
    ↓
Router
    ├── Simple query  → Claude Haiku  (fast, cheap)
    └── Complex query → Claude Sonnet (slower, better reasoning)
    ↓
ChromaDB vector search  → retrieve relevant document chunks
    ↓
LLM generates answer with context
    ↓
Response + cost logged to SQLite
```

## Key design decisions

**Multi-model routing** — not every query needs the most powerful model. A question like "what is the refund policy?" needs retrieval, not deep reasoning. Routing simple queries to Haiku achieves 15x cost reduction versus always using Sonnet.

**Cost tracking per query** — every query logs model used, tokens consumed, latency, and cost to SQLite. This enables data-driven decisions about routing thresholds.

**Semantic chunking** — documents are split into overlapping chunks before embedding, preserving context across chunk boundaries.

## Project structure

```
week3-rag-system/
    ingest.py       # Document ingestion and embedding
    query.py        # Query classification and retrieval
    router.py       # Model routing logic
    main.py         # FastAPI endpoints
    logs.db         # SQLite query log
```

## Running locally

```bash
pip install fastapi uvicorn anthropic chromadb pydantic

export ANTHROPIC_API_KEY="sk-ant-..."

# Ingest documents first
python ingest.py --docs ./documents/

# Run server
uvicorn main:app --reload
```

## Cost results

From live query logs:

| Model | Avg cost per query | Use case |
|-------|--------------------|----------|
| Haiku | $0.0005 | Simple factual queries |
| Sonnet | $0.008 | Complex reasoning queries |

Routing simple queries to Haiku = **15x cost reduction** on those queries.

## Tech stack

- Python, FastAPI
- ChromaDB (vector database)
- Anthropic API (multi-model)
- SQLite (query logging)
