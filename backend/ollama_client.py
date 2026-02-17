import time
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from settings import OLLAMA_BASE, GEN_MODEL, EMB_MODEL, MAX_TOKENS


_session = requests.Session()
_retries = Retry(
    total=2,               
    backoff_factor=0.5,   
    status_forcelist=[502, 503, 504],  
)
_adapter = HTTPAdapter(max_retries=_retries)
_session.mount("http://", _adapter)
_session.mount("https://", _adapter)



def _normalize_embed_response(data: dict, n_inputs: int):
    """
    Normalize Ollama embeddings response to a list-of-vectors (length == n_inputs).

    Accepts:
      {"embeddings":[ [..], [..], ... ]}   # batch/plural
    OR
      {"embedding":[..]}                   # singular (some servers for one input)

    Raises RuntimeError if neither shape is present or vectors are empty.
    """
    
    if isinstance(data.get("embeddings"), list) and data["embeddings"]:
        vecs = data["embeddings"]
        if n_inputs == 1 and isinstance(vecs[0], (list, tuple)) is False:
            vecs = [vecs]
        return vecs

    if isinstance(data.get("embedding"), list) and data["embedding"]:
        vec = data["embedding"]
        return [vec] if n_inputs == 1 else [vec] * n_inputs

    raise RuntimeError(f"Unexpected embed response: {data}")

# Embeddings

def ollama_embed(texts, timeout: int = 60):
    """
    Embed a list of strings using Ollama's /api/embed endpoint.
    - Robust to both 'embeddings' and 'embedding' JSON shapes.
    - 60s timeout is generous and matches auto-repair workloads.
    - Returns (vectors, metrics) where vectors is List[List[float]].

    Raises:
      RuntimeError("Ollama embedding timed out") on read timeout,
      RuntimeError(...) on non-OK responses or unexpected JSON.
    """
    assert isinstance(texts, (list, tuple)) and len(texts) > 0, "texts must be a non-empty list"

    t0 = time.perf_counter()
    try:
        resp = _session.post(
            f"{OLLAMA_BASE}/api/embed",
            json={"model": EMB_MODEL, "input": texts},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        vecs = _normalize_embed_response(data, n_inputs=len(texts))
        t1 = time.perf_counter()
        return vecs, {"embedding_time_ms": (t1 - t0) * 1000}
    except requests.exceptions.ReadTimeout:
        
        raise RuntimeError("Ollama embedding timed out")
    except Exception as e:
        raise RuntimeError(f"Ollama embedding failed: {e}")

# Chat

def ollama_chat(messages, temperature: float = 0, max_tokens: int = None, timeout: int = 90):
    """
    Non-streaming chat call to Ollama's /api/chat.
    - Returns (text, metrics) on success.
    - Returns a graceful fallback string on timeout (prevents 500 at the backend).
    - 'max_tokens' is passed to 'num_predict' to cap generations for snappy replies.

    Metrics include:
      'generation_time_ms', optionally 'tokens_generated' and 'prompt_tokens'.
    """
    t0 = time.perf_counter()
    try:
        payload = {
            "model": GEN_MODEL,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(max_tokens or MAX_TOKENS),
            },
        }
        resp = _session.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()

        # Ollama variants:
        #  - {"message":{"content":"..."},"eval_count":...,"prompt_eval_count":...}
        #  - {"response":"..."} (older/simple formats)
        msg = (data.get("message") or {}).get("content")
        if msg is None:
            msg = data.get("response", "")

        t1 = time.perf_counter()
        return msg, {
            "generation_time_ms": (t1 - t0) * 1000,
            "tokens_generated": data.get("eval_count", 0),
            "prompt_tokens": data.get("prompt_eval_count", 0),
        }

    except requests.exceptions.ReadTimeout:
        #return a friendly fallback that the UI can render.
        return "The answer is taking longer than expected. Please retry.", {
            "generation_time_ms": timeout * 1000
        }
    except Exception as e:
        return f"Generation failed: {e}", {"generation_time_ms": 0}
