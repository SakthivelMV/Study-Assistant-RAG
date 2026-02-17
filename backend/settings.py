import os
from typing import List

#Ollama Models
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
GEN_MODEL = os.environ.get("GEN_MODEL", "llama3.2:3b")
EMB_MODEL = os.environ.get("EMB_MODEL", "nomic-embed-text ")#gemma3:4b
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "120"))

#Persistence paths
DATA_DIR = "./data"
INDEX_PATH = os.path.join(DATA_DIR, "faiss.index")
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.jsonl")
USER_MEMORY_PATH = os.path.join(DATA_DIR, "user_memory.json")

#Chunking
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "150"))

#Retrieval topk
TOP_K = int(os.environ.get("TOP_K", "5"))

#CORS Origins
ALLOWED_ORIGINS: List[str] = [
    os.environ.get("UI_ORIGIN", "http://localhost:5173"),
    os.environ.get("UI_ORIGIN_ALT", "http://127.0.0.1:5173"),
]
AUTO_CLEAN = os.getenv("AUTO_CLEAN", "off").lower()
