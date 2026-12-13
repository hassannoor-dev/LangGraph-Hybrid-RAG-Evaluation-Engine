import operator
import os
import time
from pathlib import Path
from typing import Annotated, TypeVar, TypedDict
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from hybrid_store import RetrievedChunk, hybrid_search

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

T = TypeVar("T", bound=BaseModel)

MODEL_CHAIN = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]


class ChunkGrade(BaseModel):
    chunk_id: int
    relevant: bool
    reason: str


class RelevanceBatch(BaseModel):
    grades: list[ChunkGrade]


class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(
        description="Expanded search query with concrete technical synonyms and keywords"
    )


class GroundedGeneration(BaseModel):
    answer: str = Field(
        description="Detailed answer grounded strictly in the retrieved chunks with inline citations like [Chunk #1]"
    )
    cited_chunk_ids: list[int] = Field(
        description="List of integer chunk_ids actually cited in the answer"
    )


class RAGEvalMetrics(BaseModel):
    context_precision: float = Field(
        description="Score from 0.0 to 1.0: fraction of retrieved chunks genuinely useful for answering the query"
    )
    faithfulness: float = Field(
        description="Score from 0.0 to 1.0: degree to which every claim in the answer is directly supported by the retrieved chunks"
    )
    answer_relevance: float = Field(
        description="Score from 0.0 to 1.0: how directly and completely the answer addresses the user's question"
    )
    critique: str = Field(
        description="One-sentence diagnostic summary of retrieval and grounding quality"
    )


class RAGResponse(BaseModel):
    question: str
    final_query: str
    retries_used: int
    execution_trace: list[str]
    retrieval_latency_ms: float
    total_latency_ms: float
    answer: str
    cited_chunk_ids: list[int]
    retrieved_chunks: list[RetrievedChunk]
    evaluation: RAGEvalMetrics


class RAGGraphState(TypedDict):
    question: str
    active_query: str
    top_k: int
    max_retries: int
    retries: int
    chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    retrieval_latency_ms: float
    answer: str
    cited_chunk_ids: list[int]
    evaluation: RAGEvalMetrics | None
    trace: Annotated[list[str], operator.add]


def _get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing from backend/.env")
    return genai.Client(api_key=api_key)


def _generate_structured(prompt: str, schema: type[T]) -> T:
    client = _get_client()
    last_error: Exception | None = None
    for model_name in MODEL_CHAIN:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.1,
                    ),
                )
                if isinstance(response.parsed, schema):
                    return response.parsed
                raise RuntimeError(f"Model {model_name} returned unparsed output.")
            except genai_errors.APIError as exc:
                last_error = exc
                if exc.code in (429, 503):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                raise
    raise RuntimeError(f"All fallback models unavailable: {last_error}") from last_error


def retrieve_node(state: RAGGraphState) -> dict:
    chunks, latency_ms = hybrid_search(query=state["active_query"], top_k=state["top_k"])
    return {
        "chunks": chunks,
        "retrieval_latency_ms": round(state.get("retrieval_latency_ms", 0.0) + latency_ms, 2),
        "trace": [
            f"Hybrid RRF Retrieval (pass {state['retries'] + 1}): fetched {len(chunks)} chunks in {latency_ms}ms"
        ],
    }


def grade_documents_node(state: RAGGraphState) -> dict:
    chunks = state["chunks"]
    if not chunks:
        return {
            "relevant_chunks": [],
            "trace": ["Relevance Grader: 0 chunks retrieved"],
        }

    formatted = "\n\n".join(
        f"[Chunk #{c.chunk_id} | {c.doc_title}]\n{c.content}" for c in chunks
    )
    prompt = (
        f"User Question: {state['question']}\n"
        f"Search Query Used: {state['active_query']}\n\n"
        f"Evaluate whether each retrieved chunk contains useful facts to answer the question.\n\n"
        f"{formatted}"
    )
    graded = _generate_structured(prompt, RelevanceBatch)
    relevant_ids = {g.chunk_id for g in graded.grades if g.relevant}
    filtered = [c for c in chunks if c.chunk_id in relevant_ids]

    return {
        "relevant_chunks": filtered,
        "trace": [
            f"Relevance Grader: {len(filtered)}/{len(chunks)} chunks passed relevance filter"
        ],
    }


def route_after_grading(state: RAGGraphState) -> str:
    min_required = min(2, state["top_k"])
    if len(state["relevant_chunks"]) >= min_required:
        return "generate_and_evaluate"
    if state["retries"] < state["max_retries"]:
        return "rewrite_query"
    return "generate_and_evaluate"


def rewrite_query_node(state: RAGGraphState) -> dict:
    prompt = (
        f"Original Question: {state['question']}\n"
        f"Previous Search Query: {state['active_query']}\n\n"
        "The previous hybrid search did not retrieve enough relevant passages. "
        "Rewrite the query to expand acronyms, add concrete technical keywords, "
        "and improve both BM25 lexical matching and dense semantic retrieval."
    )
    rewritten = _generate_structured(prompt, RewrittenQuery)
    next_retry = state["retries"] + 1
    return {
        "active_query": rewritten.rewritten_query,
        "retries": next_retry,
        "trace": [
            f"Query Rewriter (retry #{next_retry}): '{rewritten.rewritten_query}'"
        ],
    }


def generate_and_evaluate_node(state: RAGGraphState) -> dict:
    context_chunks = state["relevant_chunks"] if state["relevant_chunks"] else state["chunks"]
    context_block = "\n\n".join(
        f"[Chunk #{c.chunk_id} | Source: {c.doc_title} | RRF: {c.rrf_score}]\n{c.content}"
        for c in context_chunks
    )

    gen_prompt = (
        "You are a precision technical RAG assistant. Answer the user's question using ONLY "
        "the retrieved context below. Cite chunk IDs inline like [Chunk #1]. If the context "
        "does not contain enough evidence, state explicitly what is missing without inventing facts.\n\n"
        f"Question: {state['question']}\n\n"
        f"Retrieved Context:\n{context_block}"
    )
    generated = _generate_structured(gen_prompt, GroundedGeneration)

    eval_prompt = (
        "You are an automated RAG Evaluation Judge. Score the retrieval and generated answer "
        "strictly between 0.0 and 1.0 on context_precision, faithfulness, and answer_relevance.\n\n"
        f"Question: {state['question']}\n\n"
        f"Retrieved Chunks:\n{context_block}\n\n"
        f"Generated Answer:\n{generated.answer}"
    )
    metrics = _generate_structured(eval_prompt, RAGEvalMetrics)

    return {
        "answer": generated.answer,
        "cited_chunk_ids": generated.cited_chunk_ids,
        "evaluation": metrics,
        "trace": [
            f"Grounded Generator & Judge: Faithfulness={metrics.faithfulness:.2f}, "
            f"Precision={metrics.context_precision:.2f}, Relevance={metrics.answer_relevance:.2f}"
        ],
    }


def build_rag_graph():
    builder = StateGraph(RAGGraphState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("generate_and_evaluate", generate_and_evaluate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "rewrite_query": "rewrite_query",
            "generate_and_evaluate": "generate_and_evaluate",
        },
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate_and_evaluate", END)
    return builder.compile()


RAG_APP = build_rag_graph()


def run_agentic_rag(question: str, top_k: int = 4, max_retries: int = 2) -> RAGResponse:
    t0 = time.perf_counter()
    initial_state: RAGGraphState = {
        "question": question,
        "active_query": question,
        "top_k": top_k,
        "max_retries": max_retries,
        "retries": 0,
        "chunks": [],
        "relevant_chunks": [],
        "retrieval_latency_ms": 0.0,
        "answer": "",
        "cited_chunk_ids": [],
        "evaluation": None,
        "trace": [],
    }
    final_state = RAG_APP.invoke(initial_state)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    eval_metrics = final_state["evaluation"] or RAGEvalMetrics(
        context_precision=0.0,
        faithfulness=0.0,
        answer_relevance=0.0,
        critique="Evaluation skipped.",
    )

    return RAGResponse(
        question=question,
        final_query=final_state["active_query"],
        retries_used=final_state["retries"],
        execution_trace=final_state["trace"],
        retrieval_latency_ms=final_state["retrieval_latency_ms"],
        total_latency_ms=total_ms,
        answer=final_state["answer"],
        cited_chunk_ids=final_state["cited_chunk_ids"],
        retrieved_chunks=final_state["chunks"],
        evaluation=eval_metrics,
    )