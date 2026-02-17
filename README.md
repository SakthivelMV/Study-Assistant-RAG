# AI Study Assistant (Agentic RAG) · Python · FastAPI · FAISS · Ollama · React

A local-first **Agentic RAG** application that ingests study materials (PDF/TXT), retrieves relevant context using FAISS, and generates **answers** and **quizzes** with **source citations** (page/section). It includes **adaptive quizzes**, a **study plan generator** with spaced repetition, and a **multi-agent workflow** (planner, summarizer, quiz agent). The React frontend features a modern **light theme**, **progress bars**, and **skeleton loaders** with granular **latency metrics**.

---

##  Features

- **Local embeddings & generation via Ollama** (no external services)
- **FAISS vector search** (cosine/IP)
- **Multi-agent workflow:**
  - Planner agent (actionable steps)
  - Summarizer agent (summary + key concepts)
  - Quiz agent (MCQs with explanations)
- **Adaptive quizzes** (track scores per topic; adjust difficulty)
- **Source citations** (exact **page** and **section** per quiz item)
- **Better section detection** via regex on headings (e.g., “Chapter”, “Section”, “§”, numeric headings)
- **Modern light UI** (progress bars, skeleton loaders)
- **Metrics everywhere**:
  - Total time
  - **Embedding time**
  - **Retrieval time**
  - **Generation time**
  - **Tokens generated** and prompt tokens

---

##  What makes this **RAG Agentic**?

Traditional RAG = retrieve relevant chunks + generate an answer.  
**Agentic RAG** adds **autonomy, planning, and tool use**:

- **Quiz agent** **uses retrieved context** to generate fair, explainable MCQs with source citations.
- **Adaptive memory** tracks per-topic scores and **adjusts difficulty** over time (behavioral loop).
- **Tool-use orchestration**: agents **retrieve**, **plan**, **summarize**, **quiz**, and **adapt** in a multi-step pipeline.
- **Planner agent** decomposes a user goal (e.g., “master any topic in 2 weeks”) into steps and milestones.
- **Summarizer agent** curates concise summaries and **extracts key concepts** from retrieved context to guide study.
- **Metrics & introspection**: the app surfaces timing/token metrics to let the agent (and user) evaluate performance.
Together, this demonstrates **goal-oriented behavior**, **multi-step planning**, and **self-improving feedback loops** — beyond plain retrieval + generation.


##  Setup

### 1) Install Ollama and pull models
```bash
# Download: https://ollama.com/download
ollama pull llama3                 # generation model
ollama pull nomic-embed-text       # embedding model
# (alternatives: mxbai-embed-large, bge-m3, etc.)
```

### 2) Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate or .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEN_MODEL="llama3"; $env:EMB_MODEL="nomic-embed-text"; $env:OLLAMA_BASE="http://localhost:11434"
curl http://127.0.0.1:8000/healthz
Expected:
{"status":"ok","chunks":<N>,"index_size":<N>,"auto_clean":"always-repair"}
uvicorn app:app --reload --port 8000
```

### 3) Frontendoll
```bash
cd ../frontend
npm install
npm run dev
# Open http://localhost:5173
```

---

##  API Overview

- `POST /ingest` — Upload PDFs/TXT, chunk, embed, build FAISS (returns ingest metrics)
- `POST /query` — RAG answer with metrics + retrieved chunk refs (page/section)
- `POST /quiz` — Generate MCQs with explanations + source citations (page/section) and metrics
- `POST /submit_score` — Store topic score → returns avg + **next difficulty**
- `POST /study_plan` — Summary + key concepts + spaced repetition schedule + planner steps

---

## Configuration

Environment variables:
- `GEN_MODEL` — Ollama model for generation (default: `llama3`)
- `EMB_MODEL` — Ollama model for embeddings (default: `nomic-embed-text`)
- `OLLAMA_BASE` — Base URL for Ollama (default: `http://localhost:11434`)
- `MAX_TOKENS` — Generation token limit (default: `512`)

---

##  Notes & Tips

- **Embeddings quality:** `nomic-embed-text` is strong for RAG. For maximum retrieval quality on dense academic PDFs, try `mxbai-embed-large` or `bge-m3`.
- **Similarity:** Using normalized vectors with **IndexFlatIP** to simulate cosine. Switch to `IndexFlatL2` if you prefer Euclidean.
- **Section detection:** Regex-based heuristic (`Chapter`, `Section`, `§`, numeric headings). Upgrade with heading-aware parsing if your materials have consistent styles.
- **Performance:** For large corpora, ingest can be slow — add incremental indexing and background jobs if needed.

---

##  Testing

Upload a few PDFs (e.g., ML notes, math textbooks).  
Ask targeted questions like:  
> “Derive the Normal Equation for Linear Regression.”  
Generate quizzes for topics like “Gradient Descent” and watch **citations** include **page** and **section** heads.  
Submit scores and see **adaptive difficulty** suggest **easy/medium/hard** next.

---


## Included AI Book (via script)

This bundle includes a script to fetch the open-access book **Dive into Deep Learning** (Cambridge University Press, 2024) licensed under **CC BY-NC-SA**. Run:

```bash
cd backend/scripts
bash fetch_ai_book.sh
```

The PDF will be saved to `backend/data/raw/dive-into-deep-learning.pdf`.

- Book home: http://d2l.ai/
- Open-access PDF (historical mirror): http://diveintodeeplearning.org.s3-website-us-west-2.amazonaws.com/d2l-en.pdf
- License: Creative Commons **CC BY-NC-SA** (Non-Commercial, Share-Alike)

Please respect the license and provide attribution when redistributing.

---

##  Large PDF Ingestion (Batching)

For large PDFs, use **batching ingestion** to keep the UI responsive:

1. **Initialize:** `POST /ingest_init_large` with the PDF file.
2. **Process next batch:** `POST /ingest_batch` with `batch_pages` (e.g., 10).
3. **Poll progress:** `GET /ingest_status` to show pages processed.

The frontend can call `ingestInitLarge(file)`, then loop `ingestBatch(10)` until `processed_pages == total_pages`.

Under the hood, each batch:
- Parses the next slice of pages
- Embeds *only new* chunks
- Adds vectors **incrementally** to FAISS (`IndexFlatIP`) using cosine similarity (normalized vectors)
- Persists index & chunk store after each batch

---


WARNING: [startup] Misalignment: index=207, chunks=114.
Service will run; retrieval may skip missing vectors.

This message appears during server startup when your backend loads:

faiss.index (or numpy fallback index)
chunks.jsonl

It is telling you:
✅ FAISS / vector index contains 207 vectors
❌ chunks.jsonl contains only 114 chunks
These two MUST always match exactly (1:1).
Each chunk should have one embedding vector.
But right now:

You have 93 more embedding vectors than chunks (207 – 114 = 93 missing chunks)
OR you have deleted / changed chunks.jsonl without rebuilding the index


⚡ Why this happens (your case)

Old / corrupted FAISS index was left in ./data/faiss.index
Chunks were cleared or replaced after you enabled replace mode
(so chunks.jsonl became fresh)
FAISS index still contains embeddings from older ingestions
On startup, the system loads both and sees a mismatch → logs the warning.

This happens often when switching between:

Python versions
FAISS availability (sometimes numpy index, sometimes FAISS index)
Replace mode clearing only chunks but an invalid FAISS file still exists


⚠️ What problems this can create

Retrieval will work but will skip vectors that don't have corresponding chunks
Some old vectors may not map to valid chunks → retrieval inconsistency
Ask/Quiz may use fewer chunks or behave oddly (e.g., missing context)

Your system won’t crash, but answers may be incomplete or weird.

How to fix it CLEANLY
✅ Option 1 — Recommended: Delete both index + chunks and ingest fresh
Run this once in Windows PowerShell:
Remove-Item -Force .\data\faiss.index
Remove-Item -Force .\data\faiss.index.npy -ErrorAction SilentlyContinue
Remove-Item -Force .\data\chunks.jsonl
uvicorn app:app --reload --port 8000



KEY ISSUES FACED:

1) FAISS index misalignment at startup/after ingest

Symptom:
Warnings like
Misalignment detected: index=207, chunks=114 and sometimes FAISS read errors during startup.
Root cause:

Old/corrupted faiss.index on disk not matching chunks.jsonl.
Partial vector adds (chunks appended even when embedding failed).
FAISS wheels/compat issues on Windows/Python 3.13.


Fixes:

Added fail‑safe index load in rag.py: FAISS first, fallback to .npy, return None if both fail.
Implemented always‑on auto‑repair in app.py (_force_auto_repair): if counts differ → re‑embed all chunks → rebuild index → save.
Enforced embed‑first → then append chunks ordering so we never persist chunks without vectors.
Added /rebuild_index endpoint to rebuild from chunks.jsonl without re‑ingesting.




2) FAISS read crash on startup (binary file invalid)

Symptom:
faiss.read_index(...) RuntimeError about codes.size() == ntotal * code_size failing.
Root cause:
The saved FAISS index file was incompatible/corrupted (previous write or different FAISS build).
Fixes:

rag.py load_index made robust: try FAISS → if it fails, fallback to .npy → otherwise return None.
Startup _ensure_loaded() handles exceptions and logs, never crashing the app.




3) AUTO_CLEAN not taking effect

Symptom:
Logs showing AUTO_CLEAN=off even after setx AUTO_CLEAN repair.
Root cause:
setx only affects future shells; the running shell didn’t inherit the new env var.
Fixes:

Set env in the current PowerShell session: $env:AUTO_CLEAN="repair" before starting uvicorn.
Finally removed dependency on env by implementing always‑repair logic (no flag needed).




4) Embedding endpoint mismatch / empty vectors

Symptom:
Ollama embedding failed: Unexpected embed response: {'embedding': []} during ingest batches.
Root cause:

Using the wrong endpoint path (/api/embeddings vs /api/embed) for the installed Ollama version.
Client code expected only "embeddings" field but server sometimes returned "embedding" for single inputs.


Fixes:

Standardized to /api/embed (verified with curl).
ollama_client.py now normalizes both shapes (plural "embeddings" and singular "embedding") and fails fast on truly empty responses.




5) Ollama chat/embedding timeouts

Symptom:

Backend 500s and 422s.
Ask returned: “The answer is taking longer than expected. Please retry.”


Root cause:

Large RAG prompt context + slow CPU model with short timeouts in the client/server.
Use of non‑existent model tag (e.g., llama3.1:instruct) causing Ollama to stall.


Fixes:

Locked chat model to llama3.2:latest (present and fast enough).
Kept embed model nomic-embed-text:latest (your choice) and raised ollama_embed timeout to 60s for auto‑repair batches.
Added 60s guard around /query generation (ThreadPoolExecutor timeout).
Trimmed RAG context and output (limit_chars = 6000, max_tokens = 400) for faster replies.
Client (ollama_chat) now returns friendly fallback text on timeout (prevents 500).



6) PDF ingestion produces 0 chunks

Symptom:
chunks = 0 after ingest.
Root cause:

pdfplumber.extract_text() returned empty for certain PDFs (scanned/image‑only or tricky layout).


Fixes:

Enhanced _extract_page_text with fallbacks: default extract → extract_words() join → page.chars join, plus sanitizing/clamping.
Suggested OCR pre‑processing (ocrmypdf) for scanned files, if/when needed.




7) Import error: ollama_chat not found

Symptom:
ImportError: cannot import name 'ollama_chat' from 'ollama_client'.
Root cause:
After patching ollama_client.py, ollama_chat wasn’t defined (only embed was).
Fixes:

Restored/added ollama_chat in ollama_client.py (aligned to /api/chat, 60s timeout, clean fallbacks).



8) On-demand self‑healing in /query

Symptom:
Occasional 503 Service Unavailable when Ask was triggered before index finished building.
Root cause:
Index not ready yet, chunks exist.
Fixes:

/query now attempts on‑demand repair if chunks > 0 and index_size = 0, and returns a clear message to retry if still rebuilding.



9) Health/diagnostic endpoints to reduce guesswork

What we added:

/healthz: shows chunks, index_size, and auto‑clean mode.
/rebuild_index: rebuild index from chunks.jsonl.
(Optional) /embed_health: quick probe for the embeddings API.



Agents used in this project:
1️⃣ RAG Answer Agent
Purpose:
Answer factual questions grounded in documents.
Uses:
Retriever + rag_answer()
Strict system prompt: “Answer only from context”

Example:
“What is rate limiting?”
“Who is the author?”

2️⃣ Quiz Agent:
Purpose:
Generate quizzes from retrieved content.
Flow:
Retrieve chunks related to topic
Pass content to quiz_agent
Generate:
Questions
Options
Correct answer
Explanation
Attach source references per question

Example:
“Generate 10 medium‑level MCQs on System Design”

3️⃣ Study Plan Agent
Purpose:
Create a multi-day study schedule using document context.
Flow:
Retrieve overview chunks
Summarize content
Planner agent structures:
Day‑wise schedule
Concepts to revise
Practice intervals

4️⃣ Summarizer Agent
Purpose:
Condense retrieved context into key concepts.
Used by:
Study plan generation


5️⃣ Memory / Score Agent
Purpose:
Maintain learning history.
Uses:
Past quiz scores
Attempts
Difficulty adjustments
✅ This introduces stateful behavior


app.py->Orchestration, routing, safety
agents.py->Task‑specific reasoning
rag.py->Retrieval + grounding
ollama_client.py->Model execution
Storage->Persistence + memory