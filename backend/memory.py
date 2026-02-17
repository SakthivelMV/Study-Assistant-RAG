import json, os
from typing import Dict, Any
from settings import USER_MEMORY_PATH

def _ensure():
    os.makedirs(os.path.dirname(USER_MEMORY_PATH), exist_ok=True)
    if not os.path.exists(USER_MEMORY_PATH):
        with open(USER_MEMORY_PATH, "w") as f:
            json.dump({}, f)

def load_memory() -> Dict[str, Any]:
    _ensure()
    with open(USER_MEMORY_PATH, "r") as f:
        return json.load(f)

def save_memory(mem: Dict[str, Any]):
    with open(USER_MEMORY_PATH, "w") as f:
        json.dump(mem, f, indent=2)

def update_score(topic: str, score: float, attempted: int) -> Dict[str, Any]:
    mem = load_memory()
    t = mem.get(topic, {"scores": [], "attempts": 0})
    t["scores"].append(score)
    t["attempts"] += attempted
    mem[topic] = t
    save_memory(mem)
    avg = sum(t["scores"]) / max(1, len(t["scores"]))
    if avg >= 0.8: nxt = "hard"
    elif avg <= 0.4: nxt = "easy"
    else: nxt = "medium"
    return {"topic": topic, "avg": avg, "attempts": t["attempts"], "next_difficulty": nxt}
