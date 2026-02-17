import os
import time
import threading
import logging
import concurrent.futures
import re
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from models import (
    IngestResponse, QueryRequest, QueryResponse, ChunkRef,
    QuizRequest, QuizResponse, ScoreRequest, ScoreResponse,
    StudyPlanRequest, StudyPlanResponse
)
from settings import ALLOWED_ORIGINS, INDEX_PATH, CHUNKS_PATH
from rag import (
    ingest_files, embed_corpus, build_index, save_index, save_chunks,
    load_index, load_chunks, retrieve, rag_answer,
    load_pdf_pages, add_embeddings_to_index
)
from agents import planner_agent, summarizer_agent, quiz_agent_one
from memory import update_score
from ollama_client import ollama_chat


logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="AI Study Assistant (Agentic RAG) • Ollama")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory state
app.state.INDEX = None
app.state.CHUNKS = []
app.state.lock = threading.Lock()

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/json",
}

# Helpers
def _index_size(idx) -> int:
    """Return number of vectors stored (FAISS or NumPy fallback)."""
    if idx is None:
        return 0
    if hasattr(idx, "ntotal"):
        try:
            return int(getattr(idx, "ntotal"))
        except Exception:
            return 0
    if hasattr(idx, "Xn"):
        try:
            return int(idx.Xn.shape[0])
        except Exception:
            return 0
    return 0


def _force_auto_repair(context: str = "startup"):
    """
    Always repair the index from chunks.jsonl if counts are misaligned.
    Never fails the service—logs errors but continues.
    """
    idx_size = _index_size(app.state.INDEX)
    chunks_count = len(app.state.CHUNKS)
    if idx_size == chunks_count:
        return

    logger.warning(f"[{context}] Misalignment detected: index={idx_size}, chunks={chunks_count} — enforcing REPAIR")
    if chunks_count == 0:
        logger.warning(f"[{context}] Cannot repair: no chunks. Skipping.")
        return

    try:
        Xn, emb_metrics = embed_corpus(app.state.CHUNKS)
        index = build_index(Xn)
        save_index(index, INDEX_PATH)
        with app.state.lock:
            app.state.INDEX = index
        logger.info(f"[{context}] Auto-repair complete: index_size={_index_size(index)}")
    except Exception as e:
        logger.error(f"[{context}] Auto-repair failed: {e}")


def _ensure_loaded():
    """Load persisted index & chunks (fail-safe) and enforce auto-repair."""
    with app.state.lock:
        try:
            if app.state.INDEX is None and os.path.exists(INDEX_PATH):
                app.state.INDEX = load_index(INDEX_PATH)
        except Exception as e:
            logger.warning(f"[startup] load_index failed: {e}; using None")
            app.state.INDEX = None

        try:
            if not app.state.CHUNKS and os.path.exists(CHUNKS_PATH):
                app.state.CHUNKS = load_chunks(CHUNKS_PATH)
        except Exception as e:
            logger.warning(f"[startup] load_chunks failed: {e}; using empty list")
            app.state.CHUNKS = []

    # auto-repair at startup..
    _force_auto_repair(context="startup")


# Startup 
@app.on_event("startup")
def _startup():
    _ensure_loaded()
    # Warm-up Ollama model to reduce first-call latency
    try:
        _ = ollama_chat(
            messages=[{"role": "user", "content": "Warm up"}],
            temperature=0,
            max_tokens=16,
            timeout=15,  # small warm-up just to load the model
        )
        logger.info("[startup] Ollama model warm-up complete")
    except Exception as e:
        logger.warning(f"[startup] Ollama warm-up failed: {e}")


# Health
@app.get("/healthz")
def healthz():
    _ensure_loaded()
    return {
        "status": "ok",
        "chunks": len(app.state.CHUNKS),
        "index_size": _index_size(app.state.INDEX),
        "auto_clean": "always-repair",
    }


# Rebuild index from chunks.jsonl

@app.post("/rebuild_index")
def rebuild_index():
    """
    Rebuild the index from chunks.jsonl (use when faiss.index is missing/corrupted).
    """
    _ensure_loaded()
    chunks = app.state.CHUNKS
    if not chunks:
        raise HTTPException(status_code=404, detail="No chunks found. Ingest first.")

    try:
        Xn, emb_metrics = embed_corpus(chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed during rebuild: {e}")

    index = build_index(Xn)
    save_index(index, INDEX_PATH)
    with app.state.lock:
        app.state.INDEX = index

    return {
        "status": "rebuilt",
        "chunks": len(chunks),
        "index_size": _index_size(index),
        "embedding_time_ms": emb_metrics.get("embedding_time_ms", 0.0),
    }


# Ingestion
@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    files: List[UploadFile] = File(...),
    replace: bool = Query(True, description="Reset corpus before ingest"),
):
    """
    Ingest any file size.
    - PDFs: processed server-side in batches (to avoid timeouts/memory spikes).
    - Non-PDF text: one-shot embed & index add.
    If replace=true (default), clears existing index+chunks before ingesting.
    """
    _ensure_loaded()
    os.makedirs("./data/raw", exist_ok=True)
    t0 = time.perf_counter()

    # full reset
    if replace:
        with app.state.lock:
            app.state.INDEX = None
            app.state.CHUNKS = []
        for path in (INDEX_PATH, CHUNKS_PATH):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        logger.info("[ingest] Replace Mode: cleared in-memory and persisted index/chunks")

    total_chunks_created = 0
    files_ingested = 0
    emb_time_ms_sum = 0.0
    faiss_build_ms_sum = 0.0
    saved_paths = []

    for f in files:
        if f.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail=f"Unsupported content type: {f.content_type}")
        dest = os.path.join("./data/raw", f.filename)
        with open(dest, "wb") as out:
            out.write(await f.read())
        saved_paths.append(dest)

    with app.state.lock:
        index = app.state.INDEX
        chunks_store = list(app.state.CHUNKS)  # copy to avoid partial updates

    for dest in saved_paths:
        files_ingested += 1
        if dest.lower().endswith(".pdf"):
            try:
                import pdfplumber
                with pdfplumber.open(dest) as pdf:
                    total_pages = len(pdf.pages)
            except Exception as e:
                logger.error(f"[ingest] pdfplumber error for {dest}: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to open PDF: {os.path.basename(dest)}")

            processed_pages = 0
            BATCH_PAGES = 20

            while processed_pages < total_pages:
                to_process = min(BATCH_PAGES, total_pages - processed_pages)

                items = load_pdf_pages(dest, start_page=processed_pages + 1, num_pages=to_process)

                texts = [it["text"] for it in items if it.get("text")]
                if not texts:
                    logger.warning(f"[ingest] Empty batch texts for {dest} (pages {processed_pages+1}..{processed_pages+to_process}); skipping batch")
                    processed_pages += to_process
                    continue

                try:
                    index, emb_metrics = add_embeddings_to_index(index, texts)
                    emb_time_ms_sum += float(emb_metrics.get("embedding_time_ms", 0.0))
                except Exception as e:
                    logger.error(f"[ingest] Embedding add failed for {dest} batch: {e}")
                    processed_pages += to_process
                    continue

                chunks_store.extend(items)
                total_chunks_created += len(items)

                # store after each batch
                save_index(index, INDEX_PATH)
                save_chunks(chunks_store, CHUNKS_PATH)

                processed_pages += to_process
                logger.info(
                    f"[ingest] {os.path.basename(dest)}: processed={processed_pages}/{total_pages}, "
                    f"index_size={_index_size(index)}, chunks={len(chunks_store)}"
                )
        else:
            items, count = ingest_files([dest])
            if count == 0:
                logger.warning(f"[ingest] No chunks produced for {dest}; skipping.")
                continue

            try:
                X, emb_metrics = embed_corpus(items)
            except Exception as e:
                logger.error(f"[ingest] Embedding failed for {dest}: {e}")
                continue

            emb_time_ms_sum += float(emb_metrics.get("embedding_time_ms", 0.0))

            try:
                if index is None:
                    t_f0 = time.perf_counter()
                    index = build_index(X)
                    t_f1 = time.perf_counter()
                    faiss_build_ms_sum += (t_f1 - t_f0) * 1000.0
                else:
                    t_f0 = time.perf_counter()
                    if hasattr(index, "add"):
                        index.add(X)
                    else:
                        logger.warning("[ingest] Index object missing 'add'; rebuilding index")
                        index = build_index(X)
                    t_f1 = time.perf_counter()
                    faiss_build_ms_sum += (t_f1 - t_f0) * 1000.0
            except Exception as e:
                logger.error(f"[ingest] Index add/build failed for {dest}: {e}")
                continue

            chunks_store.extend(items)
            total_chunks_created += count

            # save
            save_index(index, INDEX_PATH)
            save_chunks(chunks_store, CHUNKS_PATH)

            logger.info(f"[ingest] {os.path.basename(dest)}: index_size={_index_size(index)}, chunks={len(chunks_store)}")

    # Update in memory
    with app.state.lock:
        app.state.INDEX = index
        app.state.CHUNKS = chunks_store

    # auto-repair after ingest
    _force_auto_repair(context="ingest")

    t1 = time.perf_counter()
    return IngestResponse(
        total_time_ms=(t1 - t0) * 1000.0,
        files_ingested=files_ingested,
        chunks_created=total_chunks_created,
        embedding_time_ms=emb_time_ms_sum,
        faiss_build_time_ms=faiss_build_ms_sum,
    )


# Ask (RAG Answer)
@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    _ensure_loaded()

    idx_size = _index_size(app.state.INDEX)
    chunks_count = len(app.state.CHUNKS)

    if chunks_count == 0:
        raise HTTPException(status_code=503, detail="No chunks found. Please ingest a file first.")

    if idx_size == 0 and chunks_count > 0:
        _force_auto_repair(context="query")
        idx_size = _index_size(app.state.INDEX)

    if idx_size == 0:
        raise HTTPException(status_code=503, detail="Index is rebuilding. Try again in a few seconds.")

    t0 = time.perf_counter()

    retrieved, r_metrics = retrieve(
        req.query,
        app.state.INDEX,
        app.state.CHUNKS,
        top_k=20,  # to improve metadata queries
    )

    def _gen():
        return rag_answer(req.query, retrieved)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            g_text, g_metrics = ex.submit(_gen).result(timeout=60)  # 60s guard
    except concurrent.futures.TimeoutError:
        g_text = "The answer is taking longer than expected. Please retry."
        g_metrics = {"generation_time_ms": 60000}
    except Exception as e:
        g_text = f"Generation failed: {e}"
        g_metrics = {"generation_time_ms": 0}

    t1 = time.perf_counter()
    metrics = {
        "total_time_ms": (t1 - t0) * 1000,
        "embedding_time_ms": r_metrics.get("embedding_time_ms", 0),
        "retrieval_time_ms": r_metrics.get("retrieval_time_ms", 0),
        "generation_time_ms": g_metrics.get("generation_time_ms", 0),
        "tokens_generated": g_metrics.get("tokens_generated", 0),
        "prompt_tokens": g_metrics.get("prompt_tokens", 0),
    }

    return QueryResponse(
        answer=g_text,
        retrieved_chunks=[
            ChunkRef(
                chunk_id=c["chunk_id"],
                source=c["source"],
                page=c.get("page"),
                section=c.get("section"),
                score=c.get("score", 0.0),
            )
            for c in retrieved
        ],
        metrics=metrics,
    )


# Quiz
@app.post("/quiz", response_model=QuizResponse)
async def quiz(req: QuizRequest):
    _ensure_loaded()

    if app.state.INDEX is None or not app.state.CHUNKS:
        raise HTTPException(status_code=503, detail="Index not built. Upload and ingest first.")
    if not (1 <= req.num_questions <= 50):
        raise HTTPException(status_code=400, detail="num_questions must be between 1 and 50")

    t0 = time.perf_counter()

    retrieved, r_metrics = retrieve(
        f"Key facts and concepts about: {req.topic}",
        app.state.INDEX, app.state.CHUNKS,
        top_k=max(8, req.num_questions + 2)
    )

    items: List[dict] = []
    gen_time_sum = 0.0
    tokens_gen_sum = 0
    prompt_tokens_sum = 0

    PER_Q_TIMEOUT = 60

    for i in range(req.num_questions):
        try:
            def _gen_one():
                return quiz_agent_one(
                    topic=req.topic,
                    retrieved=retrieved,
                    difficulty=req.difficulty,
                    limit_chars=2200,  # trimmed for speed (was 3500)
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                item, g_metrics = ex.submit(_gen_one).result(timeout=PER_Q_TIMEOUT)

            items.append(item)
            gen_time_sum += float(g_metrics.get("generation_time_ms", 0))
            tokens_gen_sum += int(g_metrics.get("tokens_generated", 0))
            prompt_tokens_sum += int(g_metrics.get("prompt_tokens", 0))

        except concurrent.futures.TimeoutError:
            items.append({
                "question": "Quiz generation timed out. Please retry.",
                "options": ["Retry now", "Reduce number of questions", "Use faster model", "Trim topic"],
                "correct_answer": "Retry now",
                "explanation": "This single question took longer than expected.",
                "source_refs": []
            })
            logger.warning("[quiz] Per-question generation timed out")
        except Exception as e:
            items.append({
                "question": f"Quiz generation failed: {e}",
                "options": [],
                "correct_answer": "",
                "explanation": "",
                "source_refs": []
            })
            logger.error(f"[quiz] Error: {e}")

    t1 = time.perf_counter()
    metrics = {
        "total_time_ms": (t1 - t0) * 1000,
        "embedding_time_ms": r_metrics.get("embedding_time_ms", 0),
        "retrieval_time_ms": r_metrics.get("retrieval_time_ms", 0),
        "generation_time_ms": gen_time_sum,
        "tokens_generated": tokens_gen_sum,
        "prompt_tokens": prompt_tokens_sum,
    }

    def to_ref(ref: dict) -> ChunkRef:
        return ChunkRef(
            chunk_id=ref.get("chunk_id", ""),
            source=ref.get("source", ""),
            page=ref.get("page"),
            section=ref.get("section"),
            score=ref.get("score", 0.0),
        )

    resp_items = []
    for it in items:
        resp_items.append({
            "question": it.get("question", ""),
            "options": it.get("options", []),
            "correct_answer": it.get("correct_answer", ""),
            "explanation": it.get("explanation", ""),
            "source_refs": [to_ref(r) for r in it.get("source_refs", [])],
        })

    return QuizResponse(items=resp_items, metrics=metrics)


# Score
@app.post("/submit_score", response_model=ScoreResponse)
async def submit_score(req: ScoreRequest):
    res = update_score(req.topic, req.score, req.questions_attempted)
    return ScoreResponse(
        topic=res["topic"],
        avg_score=res["avg"],
        attempts=res["attempts"],
        next_difficulty=res["next_difficulty"],
    )

# Study Plan
def _extractive_fallback_summary(context: str, max_sentences: int = 6):
    """
    Lightweight, non-LLM fallback summarizer:
    - Picks short, informative sentences.
    - Extracts simple 'concept' nouns/phrases.
    Returns (summary_text, concepts_list).
    """
    sentences = re.split(r"(?<=[.!?])\s+", context or "")
    cleaned = []
    for s in sentences:
        s = s.strip()
        if 8 <= len(s.split()) <= 25:  
            cleaned.append(s)
        if len(cleaned) >= max_sentences:
            break
    summary_text = " ".join(cleaned) if cleaned else (context or "")[:300]

    words = re.findall(r"\b[A-Z][a-z0-9]+\b(?:\s+[A-Z][a-z0-9]+\b)?", context or "")
    seen = set()
    concepts = []
    for w in words:
        lw = w.lower()
        if lw in seen:
            continue
        seen.add(lw)
        concepts.append(w)
        if len(concepts) >= 8:
            break
    return summary_text, concepts


def _heuristic_plan(topic: str, days: int, summary: str, concepts: List[str]) -> str:
    """
    Non-LLM fallback that assembles a concise plan based on topic/days/summary/concepts.
    """
    topic = (topic or "your topic").strip()
    days = max(1, int(days or 1))

    short_summary = re.sub(r"\s+", " ", (summary or "")).strip()
    concept_line = ""
    if concepts:
        concept_line = "Key concepts: " + ", ".join([str(c) for c in concepts[:8]]) + "."

    lines = [f"Goal: Build mastery in {topic} over {days} day(s)."]
    if short_summary:
        lines.append(f"Focus: {short_summary}")
    if concept_line:
        lines.append(concept_line)

    lines.append("Schedule:")
    if days <= 7:
        for d in range(1, days + 1):
            diff = "easy" if d == 1 else ("medium" if d <= 5 else "hard")
            lines.append(
                f"- Day {d}: Review summary; study 2–3 concepts; "
                f"practice 10 MCQs ({diff}); log errors (5 min)."
            )
        lines.append("- Final checks: Revisit weak areas; 20-min mixed review.")
    else:
        blk1 = min(3, days)
        blk2 = min(7, days)
        blk3 = min(14, days)
        lines.extend([
            f"- Days 1–{blk1}: Foundation — read, annotate, extract 6–8 key points; 10 MCQs/day.",
            f"- Days {blk1+1}–{blk2}: Practice — drill subtopics; 15 MCQs/day; build error log.",
            f"- Days {blk2+1}–{blk3}: Consolidation — mixed practice; 20 MCQs/day; timed sets.",
            f"- Final day: 30–40 MCQ mock; review mistakes; revisit weak concepts."
        ])

    return "\n".join(lines)


@app.post("/study_plan", response_model=StudyPlanResponse)
async def study_plan(req: StudyPlanRequest):
    """
    Generate a study plan with stronger guards:
    - Trimmed retrieval/context for faster summarization.
    - Two-stage summarization (normal -> retry with shorter context).
    - Extractive fallback to avoid generic timeout text.
    - Planner retry with heuristic fallback if model is slow.
    """
    _ensure_loaded()

    if app.state.INDEX is None or not app.state.CHUNKS:
        raise HTTPException(status_code=503, detail="Index not built. Upload and ingest first.")
    if not req.topic or not (1 <= req.days <= 365):
        raise HTTPException(status_code=400, detail="Invalid topic or days")

    #Retrieval
    try:
        retrieved, _ = retrieve(
            f"Overview and main ideas about: {req.topic}",
            app.state.INDEX,
            app.state.CHUNKS,
            top_k=5,  # reduced for faster summarization
        )
    except Exception as e:
        logger.error(f"[study_plan] Retrieval failed: {e}")
        retrieved = []

    raw_context = "\n\n".join([c.get("text", "") for c in retrieved]).strip()

    CONTEXT_LIMIT_PRIMARY = 1800
    CONTEXT_LIMIT_RETRY = 1000
    primary_context = raw_context[:CONTEXT_LIMIT_PRIMARY]
    retry_context = raw_context[:CONTEXT_LIMIT_RETRY]

    SUM_TIMEOUT = 90   # summarization
    PLAN_TIMEOUT = 90  # planning (raised from 60)

    summary = ""
    concepts: List[str] = []

    def _do_summary(ctx: str):
        # If your agent supports timeout/max_tokens, add them here:
        # return summarizer_agent(ctx, timeout=SUM_TIMEOUT, max_tokens=160)
        return summarizer_agent(ctx)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            summary_result = ex.submit(_do_summary, primary_context).result(timeout=SUM_TIMEOUT)
        if isinstance(summary_result, tuple) and len(summary_result) == 2:
            summary, concepts = summary_result
        elif isinstance(summary_result, dict):
            summary = summary_result.get("summary", "")
            concepts = summary_result.get("concepts", [])
        else:
            summary, concepts = str(summary_result), []
    except concurrent.futures.TimeoutError:
        logger.warning("[study_plan] Summarization timed out (primary). Retrying with shorter context...")
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                summary_result = ex.submit(_do_summary, retry_context).result(timeout=SUM_TIMEOUT)
            if isinstance(summary_result, tuple) and len(summary_result) == 2:
                summary, concepts = summary_result
            elif isinstance(summary_result, dict):
                summary = summary_result.get("summary", "")
                concepts = summary_result.get("concepts", [])
            else:
                summary, concepts = str(summary_result), []
        except concurrent.futures.TimeoutError:
            logger.warning("[study_plan] Summarization timed out again. Using extractive fallback.")
            summary, concepts = _extractive_fallback_summary(primary_context)
        except Exception as e:
            logger.error(f"[study_plan] Summarization retry error: {e}")
            summary, concepts = _extractive_fallback_summary(primary_context)
    except Exception as e:
        logger.error(f"[study_plan] Summarization error: {e}")
        summary, concepts = _extractive_fallback_summary(primary_context)

    intervals = [1, 3, 7, 14]
    schedule: List[dict] = []
    for d in intervals:
        if d <= req.days:
            schedule.append({
                "date": f"Day {d}",
                "focus": req.topic,
                "activity": (
                    f"Review summary & concepts; practice 5 MCQs "
                    f"({'easy' if d == 1 else 'medium' if d <= 7 else 'hard'})"
                ),
            })

    def _do_plan():
        # If your agent supports timeout/max_tokens, pass smaller values:
        # return planner_agent(req.topic, req.days, timeout=PLAN_TIMEOUT, max_tokens=160)
        return planner_agent(req.topic, req.days)

    plan_text = ""
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            plan_text = ex.submit(_do_plan).result(timeout=PLAN_TIMEOUT)
        if isinstance(plan_text, (list, dict)):
            plan_text = str(plan_text)
    except concurrent.futures.TimeoutError:
        logger.warning("[study_plan] Planning timed out (primary). Retrying with shorter window...")
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                plan_text = ex.submit(_do_plan).result(timeout=max(30, PLAN_TIMEOUT // 2))
            if isinstance(plan_text, (list, dict)):
                plan_text = str(plan_text)
        except concurrent.futures.TimeoutError:
            logger.warning("[study_plan] Planning timed out again. Using heuristic fallback.")
            plan_text = _heuristic_plan(req.topic, req.days, summary, concepts)
        except Exception as e:
            logger.error(f"[study_plan] Planning retry error: {e}")
            plan_text = _heuristic_plan(req.topic, req.days, summary, concepts)
    except Exception as e:
        logger.error(f"[study_plan] Planning error: {e}")
        plan_text = _heuristic_plan(req.topic, req.days, summary, concepts)

    if plan_text:
        schedule.append({"date": "Plan", "focus": req.topic, "activity": plan_text})

    return StudyPlanResponse(
        topic=req.topic,
        summary=summary,
        key_concepts=concepts,
        schedule=schedule,
    )
