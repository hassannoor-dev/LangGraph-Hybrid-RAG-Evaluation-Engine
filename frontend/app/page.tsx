"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Search,
  Sparkles,
  FlaskConical,
  Layers,
  FileText,
  Upload,
  CheckCircle2,
  GitBranch,
  Database,
  Activity,
  RotateCcw,
  Clock,
  ArrowUpRight,
  AlertCircle,
  Loader2,
} from "lucide-react";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

interface RetrievedChunk {
  chunk_id: number;
  doc_title: string;
  chunk_index: number;
  content: string;
  bm25_score: number;
  bm25_rank: number | null;
  vector_score: number;
  vector_rank: number | null;
  rrf_score: number;
}

interface RAGEvalMetrics {
  faithfulness: number;
  context_precision: number;
  answer_relevance: number;
  reasoning: string;
}

interface RAGResponse {
  question: string;
  final_query: string;
  retries_used: number;
  execution_trace: string[];
  retrieval_latency_ms: number;
  total_latency_ms: number;
  answer: string;
  cited_chunk_ids: number[];
  retrieved_chunks: RetrievedChunk[];
  evaluation: RAGEvalMetrics;
}

interface IndexedDocument {
  id: number;
  title: string;
  chunk_count: number;
  created_at?: string;
}

interface BenchmarkSummary {
  total_questions: number;
  avg_faithfulness: number;
  avg_context_precision: number;
  avg_answer_relevance: number;
  results: RAGResponse[];
}

const SAMPLE_QUESTIONS = [
  "Why does pure dense vector retrieval struggle with codes like ERR-503-UPSTREAM or CVE-2026-4109?",
  "How does the LangGraph StateGraph prevent hallucinations when initial retrieval returns fewer than two relevant chunks?",
  "What are the exact production SLA thresholds for Faithfulness, Context Precision, and retrieval latency?",
];

export default function HybridRAGWorkbench() {
  const [question, setQuestion] = useState(SAMPLE_QUESTIONS[0]);
  const [topK, setTopK] = useState(4);
  const [loadingQuery, setLoadingQuery] = useState(false);
  const [loadingEval, setLoadingEval] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [ragResult, setRagResult] = useState<RAGResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkSummary | null>(null);
  const [documents, setDocuments] = useState<IndexedDocument[]>([]);
  const [backendHealthy, setBackendHealthy] = useState<boolean | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

 const refreshCorpus = async () => {
    try {
      const [healthRes, docsRes] = await Promise.all([
        fetch(`${API_BASE}/health`),
        fetch(`${API_BASE}/documents`),
      ]);
      setBackendHealthy(healthRes.ok);
      if (docsRes.ok) {
        const data = await docsRes.json();
        setDocuments(Array.isArray(data) ? data : data.documents ?? []);
      }
    } catch {
      setBackendHealthy(false);
    }
  };

  useEffect(() => {
    let active = true;
    Promise.all([fetch(`${API_BASE}/health`), fetch(`${API_BASE}/documents`)])
      .then(async ([healthRes, docsRes]) => {
        if (!active) return;
        setBackendHealthy(healthRes.ok);
        if (docsRes.ok) {
          const data = await docsRes.json();
          setDocuments(Array.isArray(data) ? data : data.documents ?? []);
        }
      })
      .catch(() => {
        if (active) setBackendHealthy(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handleRunQuery = async (customQuery?: string) => {
    const q = (customQuery ?? question).trim();
    if (!q || loadingQuery) return;
    if (customQuery) setQuestion(customQuery);

    setLoadingQuery(true);
    setError(null);
    setBenchmark(null);

    try {
      const res = await fetch(`${API_BASE}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, top_k: topK, max_retries: 2 }),
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Request failed (${res.status})`);
      }
      const data: RAGResponse = await res.json();
      setRagResult(data);
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Failed to reach FastAPI backend on port 8000."
      );
    } finally {
      setLoadingQuery(false);
    }
  };

  const handleRunEvalSuite = async () => {
    if (loadingEval) return;
    setLoadingEval(true);
    setError(null);

    try {
      const res = await fetch(`${API_BASE}/eval-suite`, {
        method: "POST",
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Eval suite failed (${res.status})`);
      }
      const data: BenchmarkSummary = await res.json();
      setBenchmark(data);
      if (data.results?.length > 0) {
        setRagResult(data.results[0]);
        setQuestion(data.results[0].question);
      }
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err.message : "Failed to run benchmark suite."
      );
    } finally {
      setLoadingEval(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch(`${API_BASE}/upload`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Upload failed (${res.status})`);
      }
      await refreshCorpus();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Document upload failed.");
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const totalChunks = documents.reduce(
    (acc, doc) => acc + (doc.chunk_count || 0),
    0
  );

  return (
    <div className="min-h-screen p-3 sm:p-5 lg:p-6">
      <div className="mx-auto flex min-h-[calc(100vh-3rem)] max-w-[1440px] overflow-hidden rounded-[28px] bg-[#7638FA] shadow-[0_24px_60px_-15px_rgba(61,34,138,0.22)]">
        {/* Left Slim Violet Icon Rail */}
        <aside className="hidden w-[68px] shrink-0 flex-col items-center justify-between py-7 text-white sm:flex">
          <div className="flex flex-col items-center gap-7">
            <div
              title="LangGraph Hybrid RAG Engine"
              className="flex h-11 w-11 items-center justify-center rounded-2xl bg-white text-[#7638FA] shadow-sm"
            >
              <GitBranch className="h-5 w-5 stroke-[2.4]" />
            </div>

            <nav className="flex flex-col items-center gap-3">
              <a
                href="#workbench"
                title="Query Workbench"
                className="flex h-11 w-11 items-center justify-center rounded-2xl bg-white text-[#7638FA] shadow-sm transition"
              >
                <Search className="h-5 w-5" />
              </a>
              <a
                href="#metrics"
                title="Evaluation Metrics"
                className="flex h-11 w-11 items-center justify-center rounded-2xl text-white/75 transition hover:bg-white/15 hover:text-white"
              >
                <Activity className="h-5 w-5" />
              </a>
              <a
                href="#evidence"
                title="Retrieved Chunks"
                className="flex h-11 w-11 items-center justify-center rounded-2xl text-white/75 transition hover:bg-white/15 hover:text-white"
              >
                <Layers className="h-5 w-5" />
              </a>
              <a
                href="#corpus"
                title="Indexed Knowledge Base"
                className="flex h-11 w-11 items-center justify-center rounded-2xl text-white/75 transition hover:bg-white/15 hover:text-white"
              >
                <Database className="h-5 w-5" />
              </a>
            </nav>
          </div>

          <div
            title={
              backendHealthy
                ? "FastAPI Backend Online"
                : "FastAPI Backend Offline"
            }
            className="flex flex-col items-center gap-1.5"
          >
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                backendHealthy === null
                  ? "bg-white/50"
                  : backendHealthy
                  ? "bg-[#34D399] ring-4 ring-[#34D399]/25"
                  : "bg-[#FF9E2C] ring-4 ring-[#FF9E2C]/25"
              }`}
            />
            <span className="text-[10px] font-medium tracking-wide text-white/80">
              API
            </span>
          </div>
        </aside>

        {/* Main Rounded Inner Viewport */}
        <div className="flex flex-1 flex-col rounded-[28px] bg-white lg:flex-row">
          {/* Center Main Workbench Canvas (~68%) */}
          <main
            id="workbench"
            className="flex-1 bg-[#F6F5FB] px-5 py-6 sm:px-8 sm:py-7 lg:rounded-l-[28px]"
          >
            {/* Top Search & Action Bar */}
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-4 top-1/2 h-4 w-4 -translate-y-1/2 text-[#8E8AA8]" />
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleRunQuery()}
                  placeholder="Ask across hybrid BM25 + dense vector index..."
                  className="h-12 w-full rounded-2xl border border-[#EAE7F5] bg-white pl-11 pr-4 text-sm font-medium text-[#1E1B2E] placeholder-[#9B97B2] shadow-[0_2px_10px_rgba(30,27,46,0.03)] outline-none transition focus:border-[#7638FA] focus:ring-4 focus:ring-[#7638FA]/10"
                />
              </div>

              <div className="flex items-center gap-2.5 shrink-0">
                <select
                  aria-label="Top K Chunks"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="h-12 rounded-2xl border border-[#EAE7F5] bg-white px-3.5 text-xs font-semibold text-[#524D6B] outline-none transition focus:border-[#7638FA]"
                >
                  <option value={3}>Top 3</option>
                  <option value={4}>Top 4</option>
                  <option value={6}>Top 6</option>
                </select>

                <button
                  onClick={() => handleRunQuery()}
                  disabled={loadingQuery || !question.trim()}
                  className="inline-flex h-12 items-center gap-2 rounded-2xl bg-[#7638FA] px-5 text-sm font-semibold text-white shadow-[0_8px_20px_-6px_rgba(118,56,250,0.55)] transition hover:bg-[#6528E6] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {loadingQuery ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Sparkles className="h-4 w-4" />
                  )}
                  {loadingQuery ? "Running..." : "Run Agent"}
                </button>
              </div>
            </div>

            {/* Quick Sample Prompt Pills */}
            <div className="mt-3.5 flex flex-wrap items-center gap-2">
              <span className="text-xs font-semibold text-[#8E8AA8]">
                Test Queries:
              </span>
              {SAMPLE_QUESTIONS.map((sample, idx) => (
                <button
                  key={idx}
                  onClick={() => handleRunQuery(sample)}
                  disabled={loadingQuery}
                  className="max-w-[270px] truncate rounded-full border border-[#E6E2F5] bg-white px-3 py-1.5 text-xs font-medium text-[#524D6B] transition hover:border-[#7638FA]/40 hover:bg-[#F2ECFF] hover:text-[#7638FA]"
                >
                  {sample}
                </button>
              ))}
            </div>

            {/* Error Banner */}
            {error && (
              <div className="mt-4 flex items-center gap-2.5 rounded-2xl border border-[#FF9E2C]/40 bg-[#FFF4E5] px-4 py-3 text-xs font-medium text-[#9A5200]">
                <AlertCircle className="h-4 w-4 shrink-0 text-[#FF9E2C]" />
                <span>{error}</span>
              </div>
            )}

            {/* Hero Grounded Answer Card */}
            <section className="mt-5 rounded-[22px] border border-[#EAE7F5] bg-white p-6 shadow-[0_6px_24px_-8px_rgba(30,27,46,0.05)]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F2ECFF] px-3 py-1 text-[11px] font-semibold text-[#7638FA]">
                    <GitBranch className="h-3.5 w-3.5" />
                    LangGraph Corrective Hybrid RAG
                  </span>
                  <h1 className="mt-2 text-xl font-bold tracking-tight text-[#1E1B2E]">
                    {ragResult
                      ? "Grounded Synthesis & Citations"
                      : "Ready to Query Hybrid Corpus"}
                  </h1>
                </div>

                {ragResult && (
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center gap-1 rounded-full bg-[#FFF4E5] px-3 py-1 font-mono text-xs font-semibold text-[#D97706]">
                      <RotateCcw className="h-3 w-3" />
                      {ragResult.retries_used} retries
                    </span>
                    <span className="inline-flex items-center gap-1 rounded-full bg-[#F6F5FB] px-3 py-1 font-mono text-xs font-semibold text-[#524D6B]">
                      <Clock className="h-3 w-3 text-[#7638FA]" />
                      {ragResult.total_latency_ms} ms
                    </span>
                  </div>
                )}
              </div>

              {ragResult ? (
                <div className="mt-4 space-y-3">
                  {ragResult.final_query !== ragResult.question && (
                    <div className="rounded-xl border border-[#FF9E2C]/30 bg-[#FFF9F0] px-3.5 py-2 text-xs text-[#7C4600]">
                      <span className="font-semibold">Rewritten Query: </span>
                      {ragResult.final_query}
                    </div>
                  )}

                  <p className="whitespace-pre-line text-[15px] leading-relaxed text-[#2D2942]">
                    {ragResult.answer}
                  </p>

                  {ragResult.cited_chunk_ids?.length > 0 && (
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      <span className="text-xs font-semibold text-[#8E8AA8]">
                        Cited Chunks:
                      </span>
                      {ragResult.cited_chunk_ids.map((cid) => (
                        <span
                          key={cid}
                          className="rounded-lg bg-[#F2ECFF] px-2.5 py-1 font-mono text-xs font-semibold text-[#7638FA]"
                        >
                          Chunk #{cid}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              ) : (
                <p className="mt-2.5 text-sm leading-relaxed text-[#7B7694]">
                  Run a query above or trigger the Golden Benchmark Suite to
                  inspect BM25 keyword ranks, 768-d Gemini vector similarity,
                  Reciprocal Rank Fusion (k=60), and automated LLM-as-a-Judge
                  evaluation scores.
                </p>
              )}
            </section>

            {/* 3-Metric Evaluation Strip (Styled After Reference Report Tiles) */}
            <section id="metrics" className="mt-6">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-[#1E1B2E]">
                  Automated RAG Evaluation
                </h2>
                <button
                  onClick={handleRunEvalSuite}
                  disabled={loadingEval}
                  className="inline-flex items-center gap-1.5 rounded-full border border-[#E4DDFB] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#7638FA] shadow-xs transition hover:bg-[#F2ECFF] disabled:opacity-60"
                >
                  {loadingEval ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <FlaskConical className="h-3.5 w-3.5 text-[#FF9E2C]" />
                  )}
                  {loadingEval
                    ? "Running 3-Query Benchmark..."
                    : "Run Eval Suite"}
                </button>
              </div>

              {benchmark && (
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#22C55E]/30 bg-[#EAFBF0] px-4 py-2.5 text-xs text-[#166534]">
                  <span className="font-semibold">
                    Golden Suite ({benchmark.total_questions} benchmark queries):
                  </span>
                  <div className="flex flex-wrap gap-4 font-mono font-semibold">
                    <span>Avg Faithfulness: {benchmark.avg_faithfulness}</span>
                    <span>Avg Precision: {benchmark.avg_context_precision}</span>
                    <span>Avg Relevance: {benchmark.avg_answer_relevance}</span>
                  </div>
                </div>
              )}

              <div className="mt-3.5 grid grid-cols-1 gap-4 sm:grid-cols-3">
                {/* Tile 1: Faithfulness */}
                <div className="rounded-[20px] border border-[#EAE7F5] bg-white p-4 shadow-[0_4px_16px_-6px_rgba(30,27,46,0.04)]">
                  <div className="flex items-center justify-between">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#7638FA] text-white">
                      <CheckCircle2 className="h-5 w-5" />
                    </div>
                    <span className="rounded-full bg-[#F2ECFF] px-2.5 py-0.5 text-[11px] font-semibold text-[#7638FA]">
                      Groundedness
                    </span>
                  </div>
                  <p className="mt-3 text-xs font-semibold text-[#7B7694]">
                    Faithfulness
                  </p>
                  <div className="mt-1.5 flex items-baseline justify-between">
                    <span className="rounded-xl bg-[#7638FA] px-3 py-1 font-mono text-lg font-bold text-white">
                      {ragResult
                        ? ragResult.evaluation.faithfulness.toFixed(2)
                        : "—"}
                    </span>
                    <span className="text-[11px] font-medium text-[#9B97B2]">
                      Target ≥ 0.85
                    </span>
                  </div>
                </div>

                {/* Tile 2: Context Precision */}
                <div className="rounded-[20px] border border-[#EAE7F5] bg-white p-4 shadow-[0_4px_16px_-6px_rgba(30,27,46,0.04)]">
                  <div className="flex items-center justify-between">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#FFF4E5] text-[#FF9E2C]">
                      <Layers className="h-5 w-5" />
                    </div>
                    <span className="rounded-full bg-[#FFF4E5] px-2.5 py-0.5 text-[11px] font-semibold text-[#D97706]">
                      RRF Signal
                    </span>
                  </div>
                  <p className="mt-3 text-xs font-semibold text-[#7B7694]">
                    Context Precision
                  </p>
                  <div className="mt-1.5 flex items-baseline justify-between">
                    <span className="font-mono text-2xl font-bold text-[#1E1B2E]">
                      {ragResult
                        ? ragResult.evaluation.context_precision.toFixed(2)
                        : "—"}
                    </span>
                    <span className="text-[11px] font-medium text-[#9B97B2]">
                      Target ≥ 0.80
                    </span>
                  </div>
                </div>

                {/* Tile 3: Answer Relevance */}
                <div className="rounded-[20px] border border-[#EAE7F5] bg-white p-4 shadow-[0_4px_16px_-6px_rgba(30,27,46,0.04)]">
                  <div className="flex items-center justify-between">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EAFBF0] text-[#22C55E]">
                      <Sparkles className="h-5 w-5" />
                    </div>
                    <span className="rounded-full bg-[#EAFBF0] px-2.5 py-0.5 text-[11px] font-semibold text-[#15803D]">
                      Completeness
                    </span>
                  </div>
                  <p className="mt-3 text-xs font-semibold text-[#7B7694]">
                    Answer Relevance
                  </p>
                  <div className="mt-1.5 flex items-baseline justify-between">
                    <span className="font-mono text-2xl font-bold text-[#1E1B2E]">
                      {ragResult
                        ? ragResult.evaluation.answer_relevance.toFixed(2)
                        : "—"}
                    </span>
                    <span className="text-[11px] font-medium text-[#9B97B2]">
                      Target ≥ 0.85
                    </span>
                  </div>
                </div>
              </div>

              {ragResult?.evaluation?.reasoning && (
                <p className="mt-3 rounded-xl border border-[#EAE7F5] bg-white px-4 py-2.5 text-xs text-[#524D6B]">
                  <span className="font-semibold text-[#1E1B2E]">
                    Judge Verdict:{" "}
                  </span>
                  {ragResult.evaluation.reasoning}
                </p>
              )}
            </section>

            {/* Retrieved Hybrid Evidence Cards (2x2 Grid) */}
            <section id="evidence" className="mt-6">
              <div className="flex items-center justify-between">
                <h2 className="text-base font-bold text-[#1E1B2E]">
                  Hybrid Retrieval Breakdown (BM25 + Vector → RRF)
                </h2>
                {ragResult && (
                  <span className="font-mono text-xs font-medium text-[#7B7694]">
                    Retrieval: {ragResult.retrieval_latency_ms} ms
                  </span>
                )}
              </div>

              {ragResult?.retrieved_chunks?.length ? (
                <div className="mt-3.5 grid grid-cols-1 gap-4 md:grid-cols-2">
                  {ragResult.retrieved_chunks.map((chunk) => {
                    const isCited = ragResult.cited_chunk_ids.includes(
                      chunk.chunk_id
                    );
                    return (
                      <div
                        key={chunk.chunk_id}
                        className={`rounded-[20px] border bg-white p-4 transition ${
                          isCited
                            ? "border-[#7638FA]/45 shadow-[0_8px_24px_-10px_rgba(118,56,250,0.22)]"
                            : "border-[#EAE7F5]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <span className="rounded-md bg-[#1E1B2E] px-2 py-0.5 font-mono text-[11px] font-bold text-white">
                                #{chunk.chunk_id}
                              </span>
                              <span className="truncate text-xs font-bold text-[#1E1B2E]">
                                {chunk.doc_title}
                              </span>
                            </div>
                            <p className="mt-0.5 text-[11px] text-[#8E8AA8]">
                              Chunk index {chunk.chunk_index}
                              {isCited ? " • Cited in answer" : ""}
                            </p>
                          </div>

                          <span className="shrink-0 rounded-full bg-[#F2ECFF] px-2.5 py-1 font-mono text-[11px] font-bold text-[#7638FA]">
                            RRF {chunk.rrf_score.toFixed(4)}
                          </span>
                        </div>

                        <div className="mt-3 flex flex-wrap gap-2">
                          <span className="rounded-lg bg-[#FFF4E5] px-2.5 py-1 font-mono text-[11px] font-semibold text-[#C26100]">
                            BM25:{" "}
                            {chunk.bm25_rank ? `#${chunk.bm25_rank}` : "—"} (
                            {chunk.bm25_score.toFixed(2)})
                          </span>
                          <span className="rounded-lg bg-[#EFF6FF] px-2.5 py-1 font-mono text-[11px] font-semibold text-[#2563EB]">
                            Vector:{" "}
                            {chunk.vector_rank ? `#${chunk.vector_rank}` : "—"} (
                            {chunk.vector_score.toFixed(3)})
                          </span>
                        </div>

                        <p className="mt-3 line-clamp-3 text-xs leading-relaxed text-[#524D6B]">
                          {chunk.content}
                        </p>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="mt-3.5 rounded-[20px] border border-dashed border-[#D8D3EE] bg-white/70 p-6 text-center text-xs text-[#8E8AA8]">
                  Retrieved chunks with side-by-side BM25 lexical ranks, cosine
                  vector ranks, and RRF scores will appear here after running a
                  query.
                </div>
              )}
            </section>
          </main>

          {/* Right White Inspector Panel (~32%) */}
          <aside className="w-full shrink-0 border-t border-[#ECE9F7] bg-white px-6 py-7 lg:w-[390px] lg:rounded-r-[28px] lg:border-l lg:border-t-0">
            {/* Header Status */}
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-bold text-[#1E1B2E]">
                  Agent State & Corpus
                </h2>
                <p className="text-xs text-[#8E8AA8]">
                  SQLite + Gemini Embedding-001
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F6F5FB] px-3 py-1 text-xs font-semibold text-[#524D6B]">
                <Database className="h-3.5 w-3.5 text-[#7638FA]" />
                {documents.length} docs • {totalChunks} chunks
              </span>
            </div>

            {/* LangGraph Execution Trace */}
            <div className="mt-6">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold uppercase tracking-wider text-[#8E8AA8]">
                  LangGraph Execution Trace
                </h3>
                {ragResult && (
                  <span className="font-mono text-[11px] font-semibold text-[#7638FA]">
                    {ragResult.execution_trace.length} steps
                  </span>
                )}
              </div>

              <div className="mt-3 space-y-2.5">
                {ragResult?.execution_trace?.length ? (
                  ragResult.execution_trace.map((step, idx) => {
                    const isRetry =
                      step.toLowerCase().includes("rewrite") ||
                      step.toLowerCase().includes("retry");
                    return (
                      <div
                        key={idx}
                        className="flex items-start gap-3 rounded-2xl border border-[#EFECEF] bg-[#FAF9FE] p-3"
                      >
                        <span
                          className={`mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-lg font-mono text-xs font-bold text-white ${
                            isRetry ? "bg-[#FF9E2C]" : "bg-[#7638FA]"
                          }`}
                        >
                          {idx + 1}
                        </span>
                        <p className="text-xs leading-relaxed text-[#3B3654]">
                          {step}
                        </p>
                      </div>
                    );
                  })
                ) : (
                  <div className="rounded-2xl border border-[#EFECEF] bg-[#FAF9FE] p-4 text-xs leading-relaxed text-[#8E8AA8]">
                    Each StateGraph transition (
                    <span className="font-mono text-[#524D6B]">retrieve</span> →{" "}
                    <span className="font-mono text-[#524D6B]">
                      grade_documents
                    </span>{" "}
                    →{" "}
                    <span className="font-mono text-[#524D6B]">
                      rewrite_query
                    </span>{" "}
                    →{" "}
                    <span className="font-mono text-[#524D6B]">
                      generate_and_evaluate
                    </span>
                    ) logs live here.
                  </div>
                )}
              </div>
            </div>

            {/* Knowledge Base Upload + Indexed Docs */}
            <div id="corpus" className="mt-7">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold uppercase tracking-wider text-[#8E8AA8]">
                  Knowledge Base
                </h3>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  disabled={uploading}
                  className="inline-flex items-center gap-1 rounded-full bg-[#FF9E2C] px-3 py-1 text-xs font-semibold text-white shadow-xs transition hover:bg-[#EB8C1C] disabled:opacity-60"
                >
                  {uploading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Upload className="h-3.5 w-3.5" />
                  )}
                  {uploading ? "Indexing..." : "Upload File"}
                </button>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.txt,.md"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </div>

              <div className="mt-3 space-y-2.5">
                {documents.map((doc, idx) => {
                  const badgeStyles = [
                    "bg-[#F2ECFF] text-[#7638FA]",
                    "bg-[#FFF4E5] text-[#FF9E2C]",
                    "bg-[#EAFBF0] text-[#22C55E]",
                    "bg-[#EFF6FF] text-[#3B82F6]",
                  ];
                  const style = badgeStyles[idx % badgeStyles.length];
                  return (
                    <div
                      key={doc.id}
                      className="flex items-center justify-between gap-3 rounded-2xl border border-[#ECE9F7] bg-white p-3 transition hover:border-[#7638FA]/30"
                    >
                      <div className="flex min-w-0 items-center gap-3">
                        <div
                          className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl ${style}`}
                        >
                          <FileText className="h-4 w-4" />
                        </div>
                        <div className="min-w-0">
                          <p className="truncate text-xs font-bold text-[#1E1B2E]">
                            {doc.title}
                          </p>
                          <p className="text-[11px] text-[#8E8AA8]">
                            {doc.chunk_count} indexed chunks
                          </p>
                        </div>
                      </div>
                      <ArrowUpRight className="h-4 w-4 shrink-0 text-[#B4B0C8]" />
                    </div>
                  );
                })}
              </div>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}