
// src/api.js
const BASE = "http://localhost:8000";

/**
 * Upload & ingest documents (single endpoint, with optional replace)
 * By default, replace=true so each ingestion starts with a clean corpus.
 */
export async function ingest(files, { replace = true } = {}) {
  const form = new FormData();
  files.forEach((f) => form.append("files", f));

  const t0 = performance.now();
  const res = await fetch(
    `${BASE}/ingest?replace=${replace ? "true" : "false"}`,
    { method: "POST", body: form }
  );
  if (!res.ok) {
    throw new Error(`ingest failed: ${res.status} ${res.statusText}`);
  }
  const data = await res.json();
  const t1 = performance.now();

  return { data, client_total_ms: t1 - t0 };
}

/** Ask a question (RAG query) */
export async function ask(query) {
  const t0 = performance.now();
  const res = await fetch(`${BASE}/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  if (!res.ok) throw new Error(`query failed: ${res.status} ${res.statusText}`);
  const data = await res.json();
  const t1 = performance.now();
  return { data, client_total_ms: t1 - t0 };
}

/** Generate quiz */
export async function makeQuiz(topic, num_questions = 5, difficulty = "medium") {
  const t0 = performance.now();
  const res = await fetch(`${BASE}/quiz`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, num_questions, difficulty }),
  });
  if (!res.ok) throw new Error(`quiz failed: ${res.status} ${res.statusText}`);
  const data = await res.json();
  const t1 = performance.now();
  return { data, client_total_ms: t1 - t0 };
}

/** Submit score */
export async function submitScore(topic, score, questions_attempted) {
  const res = await fetch(`${BASE}/submit_score`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, score, questions_attempted }),
  });
  if (!res.ok)
    throw new Error(`submit_score failed: ${res.status} ${res.statusText}`);
  return res.json();
}

/** Generate study plan */
export async function studyPlan(topic, days = 14) {
  const t0 = performance.now();
  const res = await fetch(`${BASE}/study_plan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, days }),
  });
  if (!res.ok)
    throw new Error(`study_plan failed: ${res.status} ${res.statusText}`);
  const data = await res.json();
  const t1 = performance.now();
  return { data, client_total_ms: t1 - t0 };
}
