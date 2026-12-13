import io
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader
import os

from hybrid_store import ensure_sample_corpus, ingest_document, list_documents
from rag_graph import RAGResponse, run_agentic_rag

BENCHMARK_QUESTIONS = [
    "Why does pure dense vector retrieval struggle with codes like ERR-503-UPSTREAM or CVE-2026-4109, and how does RRF solve score calibration?",
    "How does the LangGraph StateGraph prevent hallucinations when initial retrieval returns fewer than two relevant chunks?",
    "What are the exact production SLA thresholds for Faithfulness, Context Precision, and retrieval latency?",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_sample_corpus()
    yield


app = FastAPI(
    title="LangGraph Hybrid RAG & Evaluation Engine",
    description="Stateful LangGraph Hybrid RAG (BM25 + Dense Vector + Reciprocal Rank Fusion) with Self-Correcting Relevance Grading and Automated RAG Evaluation.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(default=4, ge=1, le=10)
    max_retries: int = Field(default=2, ge=0, le=3)


class BenchmarkSummary(BaseModel):
    total_questions: int
    avg_faithfulness: float
    avg_context_precision: float
    avg_answer_relevance: float
    avg_retrieval_latency_ms: float
    results: list[RAGResponse]


def _extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    if lower.endswith((".txt", ".md", ".csv", ".json")):
        return raw_bytes.decode("utf-8", errors="ignore").strip()
    raise HTTPException(
        status_code=415,
        detail="Unsupported file type. Upload a .pdf, .md, or .txt document.",
    )


@app.get("/")
def health_check():
    return {
        "status": "online",
        "service": "LangGraph Hybrid RAG & Evaluation Engine",
        "documents_indexed": len(list_documents()),
    }


@app.get("/documents")
def get_documents():
    return {"documents": list_documents()}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    raw_bytes = await file.read()
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

    extracted_text = _extract_text_from_upload(file.filename, raw_bytes)
    if not extracted_text:
        raise HTTPException(status_code=422, detail="Could not extract readable text from file.")

    try:
        stats = ingest_document(title=file.filename, content=extracted_text)
        return {"status": "indexed", **stats}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc


@app.post("/query", response_model=RAGResponse)
def query_rag(payload: QueryRequest):
    try:
        return run_agentic_rag(
            question=payload.question,
            top_k=payload.top_k,
            max_retries=payload.max_retries,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Agentic RAG execution failed: {exc}") from exc


@app.post("/eval-suite", response_model=BenchmarkSummary)
def run_benchmark_suite():
    try:
        runs = [run_agentic_rag(question=q, top_k=4, max_retries=2) for q in BENCHMARK_QUESTIONS]
        n = len(runs)
        return BenchmarkSummary(
            total_questions=n,
            avg_faithfulness=round(sum(r.evaluation.faithfulness for r in runs) / n, 3),
            avg_context_precision=round(sum(r.evaluation.context_precision for r in runs) / n, 3),
            avg_answer_relevance=round(sum(r.evaluation.answer_relevance for r in runs) / n, 3),
            avg_retrieval_latency_ms=round(sum(r.retrieval_latency_ms for r in runs) / n, 2),
            results=runs,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Benchmark suite failed: {exc}") from exc