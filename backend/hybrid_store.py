import json
import math
import os
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "hybrid_rag.db"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768

SAMPLE_TECH_DOCS = [
    {
        "title": "Hybrid_Search_and_RRF_Architecture_2026.md",
        "content": (
            "Pure dense vector retrieval struggles with exact alphanumeric identifiers, error codes "
            "(such as ERR-503-UPSTREAM or CVE-2026-4109), and domain-specific acronyms because subword "
            "embeddings smooth over rare tokens. Conversely, BM25 lexical search excels at exact term "
            "frequency matching (TF-IDF with document length normalization k1=1.5, b=0.75) but fails on "
            "conceptual paraphrases where zero keywords overlap.\n\n"
            "Reciprocal Rank Fusion (RRF) merges ranked lists from BM25 and dense cosine similarity "
            "without requiring fragile score calibration. For each document d, the fused score is "
            "RRF(d) = sum(1 / (k + rank_i(d))) with smoothing constant k=60. A chunk ranked #1 by BM25 "
            "and #4 by vector search receives 1/61 + 1/64 = 0.0320, reliably outranking single-signal noise."
        ),
    },
    {
        "title": "LangGraph_Self_Correcting_RAG_Spec.md",
        "content": (
            "Static RAG pipelines execute a rigid retrieve-then-generate chain that hallucinates whenever "
            "initial retrieval misses the target context. Using LangGraph StateGraph, an Agentic RAG "
            "pipeline models retrieval as a cyclic state machine.\n\n"
            "In a self-correcting graph, a Relevance Grader node inspects retrieved chunks against the "
            "user query using structured JSON output. If fewer than two chunks pass the relevance threshold, "
            "a conditional edge routes execution back to a Query Rewriter node that decomposes ambiguous "
            "terms and triggers a second hybrid retrieval pass (capped at max_retries=2 to bound p95 latency)."
        ),
    },
    {
        "title": "RAG_Evaluation_Metrics_and_SLAs.md",
        "content": (
            "Production RAG systems track three core evaluation dimensions on every trace: Context Precision "
            "(fraction of retrieved chunks that genuinely support the answer), Faithfulness or Groundedness "
            "(whether every claim in the generated answer is directly entailed by the cited chunks without "
            "fabrication), and Answer Relevance (how directly the final response addresses the user's intent).\n\n"
            "Our production SLA targets Faithfulness >= 0.90, Context Precision >= 0.75, and end-to-end "
            "retrieval latency under 450ms for corpora up to 50,000 chunks."
        ),
    },
]


class RetrievedChunk(BaseModel):
    chunk_id: int
    doc_title: str
    chunk_index: int
    content: str
    bm25_score: float
    bm25_rank: int | None
    vector_score: float
    vector_rank: int | None
    rrf_score: float


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                doc_title TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                tokens_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
            )
            """
        )


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 100) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            split_pos = max(
                cleaned.rfind("\n\n", start + chunk_size // 2, end),
                cleaned.rfind(". ", start + chunk_size // 2, end),
                cleaned.rfind(" ", start + chunk_size // 2, end),
            )
            if split_pos > start:
                end = split_pos + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from backend/.env")
    return genai.Client(api_key=api_key)


def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    client = _get_client()
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )
    if not result.embeddings:
        raise RuntimeError("Embedding API returned no vectors.")

    normalized_vectors: list[list[float]] = []
    for emb in result.embeddings:
        vec = np.array(emb.values, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        normalized_vectors.append(vec.tolist())
    return normalized_vectors


def ingest_document(title: str, content: str) -> dict[str, Any]:
    init_db()
    pieces = chunk_text(content)
    if not pieces:
        raise ValueError("Document contains no extractable text.")

    embeddings = embed_texts(pieces, task_type="RETRIEVAL_DOCUMENT")

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM chunks WHERE doc_title = ?", (title,))
        conn.execute("DELETE FROM documents WHERE title = ?", (title,))
        cursor = conn.execute("INSERT INTO documents (title) VALUES (?)", (title,))
        doc_id = cursor.lastrowid

        for idx, (piece, emb) in enumerate(zip(pieces, embeddings)):
            tokens = tokenize(piece)
            conn.execute(
                """
                INSERT INTO chunks (doc_id, doc_title, chunk_index, content, tokens_json, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, title, idx, piece, json.dumps(tokens), json.dumps(emb)),
            )

    return {"title": title, "chunks_indexed": len(pieces)}


def ensure_sample_corpus() -> list[dict[str, Any]]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if count > 0:
        return list_documents()

    for doc in SAMPLE_TECH_DOCS:
        ingest_document(doc["title"], doc["content"])
    return list_documents()


def list_documents() -> list[dict[str, Any]]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT d.id, d.title, d.created_at, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON d.id = c.doc_id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def hybrid_search(query: str, top_k: int = 4, rrf_k: int = 60) -> tuple[list[RetrievedChunk], float]:
    t0 = time.perf_counter()
    ensure_sample_corpus()

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, doc_title, chunk_index, content, tokens_json, embedding_json FROM chunks"
        ).fetchall()

    if not rows:
        return [], 0.0

    # 1. BM25 Lexical Scoring (k1=1.5, b=0.75)
    query_tokens = tokenize(query)
    doc_tokens_list = [json.loads(r["tokens_json"]) for r in rows]
    num_docs = len(doc_tokens_list)
    avg_dl = sum(len(t) for t in doc_tokens_list) / max(num_docs, 1)

    df: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        for term in set(tokens):
            df[term] += 1

    k1, b = 1.5, 0.75
    bm25_scores: dict[int, float] = {}
    for row, tokens in zip(rows, doc_tokens_list):
        cid = row["id"]
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for q_term in query_tokens:
            if q_term not in tf:
                continue
            n_q = df[q_term]
            idf = math.log((num_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            freq = tf[q_term]
            denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        bm25_scores[cid] = score

    bm25_ranked = [
        cid for cid, sc in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True) if sc > 0
    ]
    bm25_rank_map = {cid: rank + 1 for rank, cid in enumerate(bm25_ranked)}

    # 2. Dense Vector Cosine Similarity
    q_vec = np.array(embed_texts([query], task_type="RETRIEVAL_QUERY")[0], dtype=np.float32)
    vec_scores: dict[int, float] = {}
    for row in rows:
        cid = row["id"]
        d_vec = np.array(json.loads(row["embedding_json"]), dtype=np.float32)
        vec_scores[cid] = float(np.dot(q_vec, d_vec))

    vec_ranked = [cid for cid, _ in sorted(vec_scores.items(), key=lambda x: x[1], reverse=True)]
    vec_rank_map = {cid: rank + 1 for rank, cid in enumerate(vec_ranked)}

    # 3. Reciprocal Rank Fusion (RRF)
    results: list[RetrievedChunk] = []
    for row in rows:
        cid = row["id"]
        b_rank = bm25_rank_map.get(cid)
        v_rank = vec_rank_map.get(cid)
        rrf = 0.0
        if b_rank is not None:
            rrf += 1.0 / (rrf_k + b_rank)
        if v_rank is not None:
            rrf += 1.0 / (rrf_k + v_rank)

        results.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_title=row["doc_title"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                bm25_score=round(bm25_scores[cid], 4),
                bm25_rank=b_rank,
                vector_score=round(vec_scores[cid], 4),
                vector_rank=v_rank,
                rrf_score=round(rrf, 6),
            )
        )

    results.sort(key=lambda c: c.rrf_score, reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return results[:top_k], latency_ms