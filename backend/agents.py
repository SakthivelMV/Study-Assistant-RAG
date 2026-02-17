import json
import re
import time
from typing import List, Dict, Tuple, Optional

from ollama_client import ollama_chat


#Util
def _build_compact_context(retrieved: List[Dict], limit_chars: int = 6000) -> str:
    """
    Build a compact context string by concatenating top retrieved chunks.
    Trims to 'limit_chars' to keep generation fast and avoid long prompts.
    """
    buf, used = [], 0
    for c in retrieved:
        t = c.get("text", "")
        if not t:
            continue
        if used + len(t) > limit_chars:
            t = t[: max(0, limit_chars - used)]
        buf.append(t)
        used += len(t)
        if used >= limit_chars:
            break
    return "\n\n".join(buf)


def _normalize_options(options: List[str], min_len: int = 4) -> List[str]:
    """
    Ensure we have at least 'min_len' distinct options.
    Fill with neutral distractors if missing; dedupe and strip whitespace.
    """
    opts: List[str] = []
    seen = set()
    for o in options or []:
        o_clean = (o or "").strip()
        if not o_clean:
            continue
        key = o_clean.lower()
        if key not in seen:
            seen.add(key)
            opts.append(o_clean)

    filler_pool = [
        "Not applicable", "None of the above",
        "Insufficient context", "Cannot be determined"
    ]
    i = 0
    while len(opts) < min_len and i < len(filler_pool):
        key = filler_pool[i].lower()
        if key not in seen:
            seen.add(key)
            opts.append(filler_pool[i])
        i += 1
    return opts[:min_len]


def _safe_json_parse_array(text: str) -> Optional[List[Dict]]:
    """
    Parse an array of quiz items from model output.
    Accepts:
      [ {...}, {...}, ... ]  OR  { "items": [ {...}, ... ] }
    Heuristic fallback extracts the first [...] blob that looks like JSON.
    """
    # Strict attempt
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("items"), list):
            return data.get("items")
    except Exception:
        pass

    # Heuristic: first JSON array blob
    m = re.search(r"\[\s*\{.*?\}\s*\]", text, flags=re.DOTALL)
    if m:
        blob = m.group(0)
        try:
            data = json.loads(blob)
            if isinstance(data, list):
                return data
        except Exception:
            return None
    return None


def _safe_json_parse_one(text: str) -> Optional[Dict]:
    """
    Parse a single quiz item object.
    Accepts:
      {"question": "...", "options": [...], "correct_answer": "...", "explanation": "..."}
      OR [ { ... } ] (extract the first)
    Heuristic fallback extracts the first {...} object.
    """
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and data:
            return data[0] if isinstance(data[0], dict) else None
    except Exception:
        pass

    m = re.search(r"\{\s*\"question\".*?\}", text, flags=re.DOTALL)
    if m:
        blob = m.group(0)
        try:
            data = json.loads(blob)
            return data if isinstance(data, dict) else None
        except Exception:
            return None
    return None


def _pick_source_refs_for_item(
    retrieved: List[Dict],
    question_text: str,
    max_refs: int = 3
) -> List[Dict]:
    """
    Assign simple source references for a quiz item:
    - Prefer chunks where question keywords appear (case-insensitive).
    - If none match, take top-k by semantic score.

    Returns dicts mirroring ChunkRef fields consumed by app.py.
    """
    if not retrieved:
        return []

    q_words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", question_text or "") if len(w) > 2]
    scored = []
    for c in retrieved:
        t = c.get("text", "") or ""
        semantic = float(c.get("score", 0.0))
        hits = sum(1 for w in q_words if w in t.lower())
        scored.append((hits * 0.2 + semantic, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    refs: List[Dict] = []
    for _, c in scored[:max_refs]:
        refs.append({
            "chunk_id": c.get("chunk_id", ""),
            "source": c.get("source", ""),
            "page": c.get("page"),
            "section": c.get("section"),
            "score": float(c.get("score", 0.0)),
        })
    return refs


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


#  Quiz Agent

def quiz_agent(
    topic: str,
    retrieved: List[Dict],
    num_q: int = 5,
    difficulty: str = "medium",
) -> Tuple[List[Dict], Dict[str, float]]:
    """
    Generate N MCQs in one call (JSON array).
    Returns: (items, gen_metrics)
    This is heavier; the incremental agent below is recommended for reliability.
    """
    context = _build_compact_context(retrieved, limit_chars=6000)

    sys_msg = (
        "You are a quiz generator. Create concise, well-formed multiple-choice questions "
        "STRICTLY based on the provided context. Output ONLY valid JSON with NO extra text. "
        "Use this JSON schema:\n"
        "[\n"
        "  {\n"
        '    "question": "string",\n'
        '    "options": ["A", "B", "C", "D"],\n'
        '    "correct_answer": "one of options",\n'
        '    "explanation": "short reason (1–2 lines)"\n'
        "  },\n"
        "  ... up to requested count\n"
        "]\n"
        "Rules:\n"
        "- Use only the context; do not hallucinate.\n"
        "- Provide exactly 4 options per question.\n"
        "- Keep explanations short.\n"
        "- No markdown, no prose, no prefix/suffix—JSON only.\n"
    )

    user_msg = (
        f"Topic: {topic}\n"
        f"Difficulty: {difficulty}\n"
        f"Number of questions: {num_q}\n\n"
        f"Context:\n{context}\n"
    )

    t0 = _now_ms()
    text, gen_metrics = ollama_chat(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=400,
    )
    t1 = _now_ms()
    gen_metrics.setdefault("generation_time_ms", t1 - t0)

    items_raw = _safe_json_parse_array(text)
    items: List[Dict] = []

    if not items_raw:
        items.append({
            "question": text if text else "Quiz generation failed or timed out.",
            "options": ["Retry now", "Reduce questions", "Use faster model", "Trim topic"],
            "correct_answer": "Retry now",
            "explanation": "The LLM did not produce valid JSON in time.",
            "source_refs": _pick_source_refs_for_item(retrieved, "fallback", max_refs=2)
        })
        return items, gen_metrics

    # Normalize and attach source refs
    for q in items_raw[:num_q]:
        question = (q.get("question") or "").strip()
        options = _normalize_options(q.get("options") or [])
        correct = (q.get("correct_answer") or "").strip()
        explanation = (q.get("explanation") or "").strip()

        if not correct or correct not in options:
            correct = options[0] if options else ""

        items.append({
            "question": question,
            "options": options,
            "correct_answer": correct,
            "explanation": explanation,
            "source_refs": _pick_source_refs_for_item(retrieved, question, max_refs=3),
        })

    return items, gen_metrics


def quiz_agent_one(
    topic: str,
    retrieved: List[Dict],
    difficulty: str = "medium",
    limit_chars: int = 3500,
) -> Tuple[Dict, Dict[str, float]]:
    """
    Generate EXACTLY ONE MCQ item quickly and reliably.
    Returns: (item_dict, gen_metrics)
      item fields: question, options[4], correct_answer, explanation, source_refs
    """
    context = _build_compact_context(retrieved, limit_chars=limit_chars)

    sys_msg = (
        "You are a quiz generator. Produce EXACTLY ONE multiple-choice question "
        "STRICTLY from the provided context.\n"
        "Output ONLY valid JSON for ONE object with this schema:\n"
        "{\n"
        '  "question": "string",\n'
        '  "options": ["A","B","C","D"],\n'
        '  "correct_answer": "one of options",\n'
        '  "explanation": "short reason (1–2 lines)"\n'
        "}\n"
        "Rules:\n"
        "- Use only the context; do not hallucinate.\n"
        "- Exactly 4 options.\n"
        "- No markdown, no prose—JSON only.\n"
    )
    user_msg = (
        f"Topic: {topic}\n"
        f"Difficulty: {difficulty}\n\n"
        f"Context:\n{context}\n"
    )

    t0 = _now_ms()
    text, gen_metrics = ollama_chat(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user",   "content": user_msg},
        ],
        temperature=0,
        max_tokens=200,  # smaller budget → faster and more reliable
    )
    t1 = _now_ms()
    gen_metrics.setdefault("generation_time_ms", t1 - t0)

    data = _safe_json_parse_one(text)
    if not data:
        item = {
            "question": "Could not parse the generated question. Please retry.",
            "options": ["Retry now", "Reduce questions", "Use faster model", "Trim topic"],
            "correct_answer": "Retry now",
            "explanation": "The LLM did not produce strict JSON.",
            "source_refs": _pick_source_refs_for_item(retrieved, "fallback", max_refs=2),
        }
        return item, gen_metrics

    # Normalize fields
    question = (data.get("question") or "").strip()
    options  = _normalize_options(data.get("options") or [])
    correct  = (data.get("correct_answer") or "").strip()
    expl     = (data.get("explanation") or "").strip()
    if not correct or correct not in options:
        correct = options[0] if options else ""

    item = {
        "question": question,
        "options": options,
        "correct_answer": correct,
        "explanation": expl,
        "source_refs": _pick_source_refs_for_item(retrieved, question, max_refs=2),
    }
    return item, gen_metrics


#Summarizer Agent  

def summarizer_agent(context: str, max_concepts: int = 8) -> Tuple[str, List[str]]:
    """
    Produce (summary, key_concepts) from a given context.
    Summary: 4–6 sentences, crisp and factual.
    Key concepts: a short list of key terms/phrases from the context.
    """
    sys_msg = (
        "You are a concise summarizer for study materials. "
        "Summarize the provided context in 4–6 sentences, and extract the top key concepts. "
        "Do not hallucinate—use only the given text."
    )
    user_msg = (
        f"Context:\n{context}\n\n"
        f"Return two sections:\n"
        f"1) Summary (4–6 sentences)\n"
        f"2) Key Concepts (max {max_concepts}, bullet list on separate lines)\n"
    )

    t0 = _now_ms()
    text, gen_metrics = ollama_chat(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=400,
    )
    t1 = _now_ms()
    gen_metrics.setdefault("generation_time_ms", t1 - t0)

    # Split into summary + key concepts heuristically
    parts = re.split(r"\n\s*2\)\s*Key Concepts.*?\n", text, flags=re.IGNORECASE)
    summary = parts[0].strip() if parts else text.strip()

    concepts_block_match = re.search(
        r"2\)\s*Key Concepts.*?\n(.+)$", text,
        flags=re.IGNORECASE | re.DOTALL
    )
    concepts_block = concepts_block_match.group(1).strip() if concepts_block_match else ""
    concepts: List[str] = []
    for line in concepts_block.splitlines():
        line_clean = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if line_clean:
            concepts.append(line_clean)
        if len(concepts) >= max_concepts:
            break

    return summary, concepts


#  Planner Agent 

def planner_agent(topic: str, days: int) -> str:
    """
    Produce a study plan text block (human-readable) for the given topic and days.
    The plan is concise and actionable (what to do per day and how to revise).
    This text is appended by app.py to the schedule structure.
    """
    sys_msg = (
        "You are a practical study planner. Create an actionable plan for the topic and the given days. "
        "Be concise and realistic: outline daily focus, practice items, and revision cadence. "
        "Do not hallucinate external resources; stay generic and study-method oriented."
    )
    user_msg = (
        f"Topic: {topic}\n"
        f"Days: {days}\n"
        "Constraints:\n"
        "- Prefer short daily actions (20–60 minutes).\n"
        "- Include spaced repetition (1, 3, 7, 14 days).\n"
        "- Suggest 3–5 practice MCQs per day where relevant.\n"
        "- Keep total plan under ~200 words.\n"
    )

    t0 = _now_ms()
    text, gen_metrics = ollama_chat(
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=300,
    )
    t1 = _now_ms()
    gen_metrics.setdefault("generation_time_ms", t1 - t0)

    return text.strip()
