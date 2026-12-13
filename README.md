<div align="center">

# LangGraph Hybrid RAG & Evaluation Engine

**Stateful LangGraph Hybrid RAG (BM25 + Dense Vector + RRF) with self-correcting relevance grading, inline citations, and automated LLM-as-a-Judge evaluation.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-7638FA?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-000000?style=for-the-badge&logo=nextdotjs&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

[**Live Interactive App**](https://lang-graph-hybrid-rag-evaluation-en.vercel.app/) • [**Live FastAPI Docs**](https://langgraph-hybrid-rag-evaluation-engine.onrender.com/docs)

---

### Demo Walkthrough



https://github.com/user-attachments/assets/1611897b-d7a4-4dd4-bce0-45f78e00d225





</div>

---

## What This Project Solves

Standard RAG prototypes fail in production in three predictable ways. Each component in this system directly solves one failure mode:

| Common RAG Failure | How This Engine Solves It |
| :--- | :--- |
| **Vector search misses exact codes & IDs** (e.g., `ERR-503-UPSTREAM`, `CVE-2026-4109`) | **Hybrid Retrieval (BM25 + 768-d Vector + RRF):** Combines exact keyword matching with semantic similarity using Reciprocal Rank Fusion (`k=60`). |
| **Bad initial queries retrieve irrelevant context** and cause hallucinations | **Self-Correcting LangGraph Loop:** Grades retrieved chunks before answering; if fewer than 2 pass relevance, it rewrites the query and searches again. |
| **No automated way to catch quality regressions** after code or prompt changes | **Built-In LLM-as-a-Judge & Golden Suite:** Scores every response (`Faithfulness`, `Context Precision`, `Answer Relevance`) and runs a 1-click benchmark suite. |

---

## Visual Architecture

### 1. LangGraph Self-Correcting StateGraph

```text
                       ┌─────────┐
                       │  START  │
                       └────┬────┘
                            │
                            ▼
                ┌───────────────────────┐
          ┌────►│       retrieve        │  (BM25 + Gemini Vector + RRF)
          │     └───────────┬───────────┘
          │                 │
          │                 ▼
          │     ┌───────────────────────┐
          │     │    grade_documents    │  (LLM Relevance Filter)
          │     └───────────┬───────────┘
          │                 │
          │        ┌────────┴────────┐
          │        │ < 2 relevant    │ >= 2 relevant
          │        │ & retries < 2   │ (or max retries)
          │        ▼                 ▼
┌─────────┴───────────┐   ┌───────────────────────┐
│    rewrite_query    │   │ generate_and_evaluate │  (Cited Answer + RAG Eval)
└─────────────────────┘   └───────────┬───────────┘
                                      │
                                      ▼
                                 ┌─────────┐
                                 │   END   │
                                 └─────────┘
```

### 2. Full-Stack System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                       Next.js Frontend (Vercel)                      │
│   Query Workbench  •  Eval Scorecards  •  RRF Chunk Inspector  •  UI │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ REST JSON / Multipart Upload
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│                       FastAPI Backend (Render)                       │
│     /query     •     /eval-suite     •     /upload     •     /health │
└──────┬───────────────────────────┬───────────────────────────┬───────┘
       │                           │                           │
       ▼                           ▼                           ▼
┌──────────────┐         ┌──────────────────┐        ┌─────────────────┐
│   SQLite DB  │         │  Hybrid Search   │        │   Google Gemini │
│ Docs & Chunks│         │ BM25 + Cosine RRF│        │ Embed + Judge   │
└──────────────┘         └──────────────────┘        └─────────────────┘
```

---

## Core Engineering Highlights

* **Zero-Dependency Hybrid Search (`backend/hybrid_store.py`):** Custom Okapi BM25 (`k1=1.5`, `b=0.75`) paired with L2-normalized 768-dimensional `gemini-embedding-001` vectors and Reciprocal Rank Fusion (`k=60`) stored in SQLite.
* **Stateful Cyclic Agent (`backend/rag_graph.py`):** Typed `StateGraph` with shared state reducer (`Annotated[list[str], operator.add]`), Pydantic-enforced structured outputs, and automatic model fallback handling.
* **Live Observability Workbench (`frontend/app/page.tsx`):** Displays real-time LangGraph step traces, retry counts, side-by-side BM25 vs. Vector rank breakdowns, inline chunk citations, and 3-metric RAG evaluation gauges.

---

## Local Setup

### 1. Backend (FastAPI)

```bash
cd backend
python -m venv venv
# Windows: .\venv\Scripts\activate  |  Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create `backend/.env`:

```env
GEMINI_API_KEY=your_google_gemini_api_key
ALLOWED_ORIGINS=http://localhost:3000
```

Run the API server:

```bash
uvicorn main:app --reload --port 8000
```

### 2. Frontend (Next.js)

```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:3000`** in your browser.
