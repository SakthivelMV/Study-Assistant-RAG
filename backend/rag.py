import os
import json
import time
from typing import List, Dict, Tuple, Optional

import numpy as np

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

CHUNK_SIZE = 1000        
OVERLAP = 100            
FALLBACK_CHUNK_SIZE = 500
FALLBACK_OVERLAP = 50

PDF_X_TOL = 1.5    
PDF_Y_TOL = 1.0
MAX_PAGE_TEXT_LEN = 2000000  

#helpers
def sanitize_text(s: str) -> str:
    """Collapse weird whitespace, strip nulls, clamp huge texts."""
    if not s:
        return ""
    s = s.replace("\x00", " ")
    s = " ".join(s.split())
    if len(s) > MAX_PAGE_TEXT_LEN:
        s = s[:MAX_PAGE_TEXT_LEN]
    return s

def split_text_iter(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    max_chunks: Optional[int] = None,
):
    """Yield chunks lazily with overlap to reduce memory pressure."""
    if not text:
        return
    n = len(text)
    start = 0
    produced = 0
    step = max(1, chunk_size - overlap)
    while start < n:
        end = min(n, start + chunk_size)
        yield text[start:end]
        produced += 1
        if max_chunks and produced >= max_chunks:
            break
        start += step

def _extract_page_text(page) -> str:
    """
    Extract text from a pdfplumber page using tuned tolerances and sanitize it.
    Includes fallbacks for tricky PDFs that return empty text.
    """
    txt = page.extract_text(x_tolerance=PDF_X_TOL, y_tolerance=PDF_Y_TOL)
    if not txt:
        
        try:
            txt = page.extract_text()
        except Exception:
            txt = ""
    if not txt:
        
        try:
            words = page.extract_words()
            if words:
                txt = " ".join(w.get("text", "") for w in words)
        except Exception:
            pass
    if not txt:
        
        try:
            chars = page.chars
            if chars:
                txt = "".join(c.get("text", "") for c in chars)
        except Exception:
            pass
    return sanitize_text(txt or "")

# Loadinf PDFS
def load_pdf(fp: str) -> List[Dict]:
    """
    Load a PDF and return chunk items using the lazy chunker.
    Deferred import of pdfplumber to avoid import-time crashes.
    """
    import pdfplumber  # defer heavy import
    items: List[Dict] = []
    with pdfplumber.open(fp) as pdf:
        total = len(pdf.pages)
        for i in range(total):
            page = pdf.pages[i]
            txt = _extract_page_text(page)
            # simple heading heuristic: first non-empty line
            lines = [l.strip() for l in (txt.splitlines() or [])[:10] if l.strip()]
            section = lines[0] if lines else None
            try:
                ci = 0
                for chunk in split_text_iter(txt, CHUNK_SIZE, OVERLAP):
                    items.append({
                        "chunk_id": f"{os.path.basename(fp)}:p{i+1}:c{ci}",
                        "source": os.path.basename(fp),
                        "page": i + 1,
                        "section": section,
                        "text": chunk,
                    })
                    ci += 1
            except MemoryError:
            
                ci = 0
                for chunk in split_text_iter(txt, FALLBACK_CHUNK_SIZE, FALLBACK_OVERLAP):
                    items.append({
                        "chunk_id": f"{os.path.basename(fp)}:p{i+1}:c{ci}",
                        "source": os.path.basename(fp),
                        "page": i + 1,
                        "section": section,
                        "text": chunk,
                    })
                    ci += 1
    return items

def load_pdf_pages(path: str, start_page: int, num_pages: int) -> List[Dict]:
    """Load a slice of PDF pages and return chunk items."""
    import pdfplumber  # defer import
    items: List[Dict] = []
    with pdfplumber.open(path) as pdf:
        total = len(pdf.pages)
        start = max(1, start_page)
        end = min(total, start + max(1, num_pages) - 1)
        for i in range(start - 1, end):
            page = pdf.pages[i]
            txt = _extract_page_text(page)
            lines = [l.strip() for l in (txt.splitlines() or [])[:10] if l.strip()]
            section = lines[0] if lines else None
            ci = 0
            for chunk in split_text_iter(txt, CHUNK_SIZE, OVERLAP):
                items.append({
                    "chunk_id": f"{os.path.basename(path)}:p{i+1}:c{ci}",
                    "source": os.path.basename(path),
                    "page": i + 1,
                    "section": section,
                    "text": chunk,
                })
                ci += 1
    return items

#Ingest flow
def ingest_files(paths: List[str]) -> Tuple[List[Dict], int]:
    """
    Ingest multiple files. For PDFs use load_pdf; for plain text files, chunk directly.
    Returns (chunks, count).
    """
    all_items: List[Dict] = []
    for fp in paths:
        if fp.lower().endswith(".pdf"):
            items = load_pdf(fp)
            all_items.extend(items)
        else:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                txt = sanitize_text(f.read())
            ci = 0
            for chunk in split_text_iter(txt, CHUNK_SIZE, OVERLAP):
                all_items.append({
                    "chunk_id": f"{os.path.basename(fp)}:p1:c{ci}",
                    "source": os.path.basename(fp),
                    "page": 1,
                    "section": None,
                    "text": chunk,
                })
                ci += 1
    return all_items, len(all_items)

#Embeddings, indexing
from ollama_client import ollama_embed, ollama_chat  # your resilient clients (60s timeouts, /api/embed)

def normalize_vectors(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X / norms

def embed_corpus(chunks: List[Dict]) -> Tuple[np.ndarray, Dict[str, float]]:
    """Embed all chunk texts via Ollama"""
    texts = [c["text"] for c in chunks]
    t0 = time.perf_counter()
    vecs, metrics = ollama_embed(texts)  # uses /api/embed and normalizes response
    t1 = time.perf_counter()
    X = np.array(vecs, dtype=np.float32)
    Xm = normalize_vectors(X)
    metrics.setdefault("embedding_time_ms", (t1 - t0) * 1000)
    metrics["embed_count"] = float(len(texts))
    return Xm, metrics

class NumpyIndex:
    """Fallback index using NumPy"""
    def __init__(self, Xn: np.ndarray):
        self.Xn = Xn
        self.ntotal = Xn.shape[0]
    def add(self, Xn_new: np.ndarray):
        self.Xn = np.vstack([self.Xn, Xn_new])
        self.ntotal = self.Xn.shape[0]
    def search(self, qn: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        sims = qn @ self.Xn.T  # (1, n) dot product of normalized vectors ~ cosine
        idxs = np.argsort(-sims, axis=1)[:, :k]
        scores = np.take_along_axis(sims, idxs, axis=1)
        return scores.astype(np.float32), idxs.astype(np.int32)

def build_index(Xn: np.ndarray):
    """Create an index: FAISS if available; or  use  NumpyIndex."""
    if HAS_FAISS:
        d = Xn.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(Xn)
        # convenience metadata
        setattr(index, "ntotal", Xn.shape[0])
        return index
    else:
        return NumpyIndex(Xn)

def save_index(index, path: str = "./data/faiss.index"):
    """save the index. FAISS -> binary; also save .npy fallback when possible."""
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    # Try FAISS write
    try:
        import faiss  # local import for safety
        if isinstance(index, faiss.IndexFlatIP):
            faiss.write_index(index, path)
    except Exception:
        # ignore FAISS write failures; we still try npy below
        pass
    # Attempt numpy fallback when available
    Xn = getattr(index, "Xn", None)
    if Xn is not None:
        try:
            np.save(path + ".npy", Xn)
        except Exception:
            pass

def load_index(path: str = "./data/faiss.index"):
    """Load index. Prefer FAISS; if it fails, fallback to .npy; return None if neither exists."""
    # FAISS read
    try:
        import faiss
        if os.path.exists(path):
            try:
                idx = faiss.read_index(path)
                setattr(idx, "ntotal", getattr(idx, "ntotal", 0))
                return idx
            except Exception:
                # FAISS read failed: fall through to npy
                pass
    except Exception:
        # FAISS not available: fall through
        pass

    # fallback to .npy
    npy = path + ".npy"
    if os.path.exists(npy):
        try:
            Xn = np.load(npy)
            return NumpyIndex(Xn)
        except Exception:
            return None

    
    return None

def save_chunks(chunks: List[Dict], path: str = "./data/chunks.jsonl"):
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.replace(tmp, path)

def load_chunks(path: str = "./data/chunks.jsonl") -> List[Dict]:
    if not os.path.exists(path):
        return []
    out: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out

def add_embeddings_to_index(
    index,
    texts: List[str],
) -> Tuple[object, Dict[str, float]]:
    """
    Embed new texts and add them to the index (normalized vectors).
    Used by server-side batching for large PDFs.
    """
    vecs, metrics = ollama_embed(texts)  
    X = np.array(vecs, dtype=np.float32)
    Xn = normalize_vectors(X)
    if index is None:
        index = build_index(Xn)
    else:
        if HAS_FAISS and hasattr(index, "add"):
            index.add(Xn)
            setattr(index, "ntotal", getattr(index, "ntotal", 0) + Xn.shape[0])
        else:
            index.add(Xn)
    return index, {"embedding_time_ms": metrics.get("embedding_time_ms", 0.0)}

def _search(index, q: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    qn = normalize_vectors(q.astype(np.float32))
    if HAS_FAISS and hasattr(index, "search"):
        D, I = index.search(qn, k)
        return D, I
    # fallback
    D, I = index.search(qn, k)
    return D, I

def retrieve(
    query: str,
    index,
    chunks: List[Dict],
    top_k: int = 5,
) -> Tuple[List[Dict], Dict[str, float]]:
    """
    Embed the query, run search, and return top_k chunk dicts with scores and timing metrics.
    """
    t0 = time.perf_counter()
    q_vecs, q_metrics = ollama_embed([query])  
    t1 = time.perf_counter()
    q = np.array(q_vecs, dtype=np.float32)
    D, I = _search(index, q, k=top_k)
    t2 = time.perf_counter()

    out: List[Dict] = []
    for rank in range(top_k):
        idx = int(I[0, rank])
        if idx < 0 or idx >= len(chunks):
            continue
        c = dict(chunks[idx])
        c["score"] = float(D[0, rank])
        out.append(c)

    metrics = {
        "embedding_time_ms": q_metrics.get("embedding_time_ms", (t1 - t0) * 1000),
        "retrieval_time_ms": (t2 - t1) * 1000,
    }
    return out, metrics

# Aswer generation
def rag_answer(question: str, retrieved_chunks: List[Dict]) -> Tuple[str, Dict[str, float]]:
    """
    Generate a grounded answer using only the retrieved chunks.
    Returns (generated_text, metrics).
    """
    
    ctx_parts: List[str] = []
    limit_chars = 6000   
    used = 0
    for c in retrieved_chunks:
        t = c.get("text", "")
        if used + len(t) > limit_chars:
            t = t[: max(0, limit_chars - used)]
        ctx_parts.append(t)
        used += len(t)
        if used >= limit_chars:
            break
    context = "\n\n".join(ctx_parts)

    # Composed messages for Q&A
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful study assistant. Answer the user's question "
                "STRICTLY using the provided context. If the answer is not present, "
                "say 'I cannot find that in the provided context.' "
                "Limit your answer to <= 2 sentences unless asked for more detail."
            ),
        },
        {
            "role": "user",
            "content": f"Question:\n{question}\n\nContext:\n{context}",
        },
    ]

    # Generate
    t0 = time.perf_counter()
    text, gen_metrics = ollama_chat(messages, temperature=0, max_tokens=400)  # reduced max_tokens
    t1 = time.perf_counter()

    # metrics
    gen_metrics.setdefault("generation_time_ms", (t1 - t0) * 1000.0)
    return text, gen_metrics
