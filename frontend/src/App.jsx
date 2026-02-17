
// src/App.jsx
import React, { useState, useEffect } from "react";
import { ingest, ask, makeQuiz, submitScore, studyPlan } from "./api.js";
import ThemeToggle from "./ThemeToggle.jsx";
import Toast from "./Toast.jsx";
import "./styles.css";

function formatBytes(bytes) {
  const units = ["B", "KB", "MB", "GB", "TB"];
  if (bytes === 0) return "0 B";
  const i = Math.floor(Math.log(bytes) / Math.log(1024));
  return `${(bytes / Math.pow(1024, i)).toFixed(i ? 1 : 0)} ${units[i]}`;
}

export default function App() {
  // ingest
  const [files, setFiles] = useState([]);
  const [replaceMode, setReplaceMode] = useState(true); // reset corpus by default
  const [ingestStats, setIngestStats] = useState(null);
  const [ingesting, setIngesting] = useState(false);
  const [ingestProgress, setIngestProgress] = useState(0);

  // corpus version: bump this to force fresh render of Ask/Quiz/Plan
  const [corpusVersion, setCorpusVersion] = useState(0);

  // ask state
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [queryMetrics, setQueryMetrics] = useState(null);
  const [retrieved, setRetrieved] = useState([]);
  const [queryLoading, setQueryLoading] = useState(false);

  // quiz state
  const [topic, setTopic] = useState("");
  const [numQ, setNumQ] = useState(5);
  const [difficulty, setDifficulty] = useState("medium");
  const [quiz, setQuiz] = useState([]);
  const [quizMetrics, setQuizMetrics] = useState(null);
  const [quizLoading, setQuizLoading] = useState(false);

  // scoring/adaptive
  const [userAnswers, setUserAnswers] = useState({});
  const [scoreInfo, setScoreInfo] = useState(null);

  // study plan state
  const [plan, setPlan] = useState(null);
  const [planMetrics, setPlanMetrics] = useState(null);
  const [planLoading, setPlanLoading] = useState(false);

  // UI extras
  const [active, setActive] = useState("ingest");
  const [toast, setToast] = useState({ text: "", type: "success" });

  // progress animation during ingest
  useEffect(() => {
    let timer;
    if (ingesting) {
      setIngestProgress(10);
      timer = setInterval(() => {
        setIngestProgress((p) => (p < 90 ? p + 5 : p));
      }, 400);
    } else {
      setIngestProgress(0);
    }
    return () => clearInterval(timer);
  }, [ingesting]);

  // --- Clear helpers: wipe Ask/Quiz/Plan to fresh state
  const clearAsk = () => {
    setQuestion("");
    setAnswer("");
    setRetrieved([]);
    setQueryMetrics(null);
    setQueryLoading(false);
  };

  const clearQuiz = () => {
    setTopic("");
    setNumQ(5);
    setDifficulty("medium");
    setQuiz([]);
    setQuizMetrics(null);
    setQuizLoading(false);
    setUserAnswers({});
    setScoreInfo(null);
  };

  const clearPlan = () => {
    setPlan(null);
    setPlanMetrics(null);
    setPlanLoading(false);
  };

  const doIngest = async () => {
    const fs = Array.from(files);
    if (!fs.length) return;

    setIngesting(true);
    try {
      const { data, client_total_ms } = await ingest(fs, { replace: replaceMode });

      setIngesting(false);
      setIngestProgress(100);
      setIngestStats({ ...data, client_total_ms });
      setToast({ text: "Ingest completed. Ask/Quiz/Plan refreshed.", type: "success" });

      // ✅ Do NOT leave the Ingest tab; do NOT auto-run anything.
      // Refresh only the Ask/Quiz/Plan sections (reset their state)
      clearAsk();
      clearQuiz();
      clearPlan();

      // Force those sections to re-mount clean with a new key
      setCorpusVersion((v) => v + 1);
      // Remain on the ingestion page
      setActive("ingest");
    } catch (err) {
      setIngesting(false);
      setToast({ text: `Ingest failed: ${err.message}`, type: "error" });
    }
  };

  const doAsk = async () => {
    if (!question.trim()) return;
    setQueryLoading(true);
    try {
      const { data, client_total_ms } = await ask(question);
      setAnswer(data.answer);
      setRetrieved(data.retrieved_chunks || []);
      setQueryMetrics({ ...data.metrics, client_total_ms });
    } catch (err) {
      setToast({ text: `Query failed: ${err.message}`, type: "error" });
    } finally {
      setQueryLoading(false);
    }
  };

  const doQuiz = async () => {
    if (!topic.trim()) return;
    setQuizLoading(true);
    try {
      const { data, client_total_ms } = await makeQuiz(topic, Number(numQ), difficulty);
      setQuiz(data.items || []);
      setQuizMetrics({ ...data.metrics, client_total_ms });
      setUserAnswers({});
      setScoreInfo(null);
    } catch (err) {
      setToast({ text: `Quiz failed: ${err.message}`, type: "error" });
    } finally {
      setQuizLoading(false);
    }
  };

  const recordAnswer = (idx, opt) => {
    setUserAnswers((prev) => ({ ...prev, [idx]: opt }));
  };

  const submitQuizScore = async () => {
    let correct = 0;
    quiz.forEach((q, i) => {
      if ((userAnswers[i] || "").trim() === (q.correct_answer || "").trim()) correct++;
    });
    const score = quiz.length ? correct / quiz.length : 0;
    try {
      const res = await submitScore(topic, score, quiz.length);
      setScoreInfo(res);
      setToast({ text: "Score submitted.", type: "success" });
    } catch (err) {
      setToast({ text: `Submit score failed: ${err.message}`, type: "error" });
    }
  };

  const getPlan = async () => {
    if (!topic.trim()) return;
    setPlanLoading(true);
    try {
      const { data, client_total_ms } = await studyPlan(topic, 14);
      setPlan(data);
      setPlanMetrics({ client_total_ms });
    } catch (err) {
      setToast({ text: `Study plan failed: ${err.message}`, type: "error" });
    } finally {
      setPlanLoading(false);
    }
  };

  return (
    <div className="container">
      <div className="app-header">
        <h1>AI Study Assistant</h1>
        <p className="subtitle">Agentic RAG · Local Ollama · FAISS · FastAPI</p>
        <ThemeToggle />
      </div>

      {/* Navigation */}
      <div className="nav">
        <button className={`pill ${active === "ingest" ? "active" : ""}`} onClick={() => setActive("ingest")} disabled={ingesting}>Ingest</button>
        <button className={`pill ${active === "ask" ? "active" : ""}`} onClick={() => setActive("ask")} disabled={ingesting}>Ask</button>
        <button className={`pill ${active === "quiz" ? "active" : ""}`} onClick={() => setActive("quiz")} disabled={ingesting}>Quiz</button>
        <button className={`pill ${active === "plan" ? "active" : ""}`} onClick={() => setActive("plan")} disabled={ingesting}>Study Plan</button>
      </div>

      {/* 1) Upload & Ingest */}
      {active === "ingest" && (
        <section className="card" key={`ingest-${corpusVersion}`}>
          <h3>1) Upload & Ingest</h3>

          <div className="row" style={{ gap: 16, alignItems: "center" }}>
            <input type="file" multiple onChange={(e) => setFiles(e.target.files)} />
            {/* Optional toggle to keep or reset existing corpus */}
            <label style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
              <input
                type="checkbox"
                checked={replaceMode}
                onChange={(e) => setReplaceMode(e.target.checked)}
              />
              Replace corpus
            </label>
            <button className="primary" onClick={doIngest} disabled={ingesting || !(files && files.length)}>
              Ingest
            </button>
          </div>

          {files && files.length > 0 && (
            <>
              <h4>Selected files</h4>
              <ul className="list">
                {Array.from(files).map((f, i) => (
                  <li key={i}>
                    {f.name} — {formatBytes(f.size)}
                  </li>
                ))}
              </ul>
            </>
          )}

          {ingesting && (
            <div className="progress">
              <div className="progress-bar" style={{ width: `${ingestProgress}%` }} />
            </div>
          )}

          {ingestStats && (
            <div className="metrics">
              <h4>Ingest Metrics</h4>
              <div className="grid">
                <div><span>Total</span><strong>{ingestStats.total_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Embed</span><strong>{ingestStats.embedding_time_ms.toFixed(1)} ms</strong></div>
                <div><span>FAISS build</span><strong>{ingestStats.faiss_build_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Files</span><strong>{ingestStats.files_ingested}</strong></div>
                <div><span>Chunks</span><strong>{ingestStats.chunks_created}</strong></div>
                <div><span>Client total</span><strong>{ingestStats.client_total_ms.toFixed(1)} ms</strong></div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* 2) Ask a Question */}
      {active === "ask" && (
        <section className="card" key={`ask-${corpusVersion}`}>
          <h3>2) Ask a Question</h3>
          <div className="row">
            <input type="text" value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="type here" disabled={ingesting} />
            <button className="primary" onClick={doAsk} disabled={ingesting}>Ask</button>
          </div>

          {queryLoading ? (
            <div className="skeleton-card" />
          ) : (
            answer && (
              <>
                <h4>Answer</h4>
                <div className="card">{answer}</div>
              </>
            )
          )}

          {retrieved.length > 0 && (
            <>
              <h4>Retrieved Context</h4>
              <ul className="list">
                {retrieved.map((c) => (
                  <li key={c.chunk_id}>
                    {c.source} · page {c.page ?? "-"} · section {c.section ?? "-"} · score {c.score.toFixed(3)}
                  </li>
                ))}
              </ul>
            </>
          )}

          {queryMetrics && (
            <div className="metrics">
              <h4>Query Metrics</h4>
              <div className="grid">
                <div><span>Total</span><strong>{queryMetrics.total_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Embed</span><strong>{queryMetrics.embedding_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Retrieve</span><strong>{queryMetrics.retrieval_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Generation</span><strong>{queryMetrics.generation_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Tokens</span><strong>{queryMetrics.tokens_generated}</strong></div>
                <div><span>Prompt tokens</span><strong>{queryMetrics.prompt_tokens}</strong></div>
                <div><span>Client</span><strong>{queryMetrics.client_total_ms.toFixed(1)} ms</strong></div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* 3) Generate Quiz */}
      {active === "quiz" && (
        <section className="card" key={`quiz-${corpusVersion}`}>
          <h3>3) Generate Quiz</h3>
          <div className="row">
            <input type="text" value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="Topic (e.g., Linear Regression)" disabled={ingesting} />
            <input type="number" value={numQ} onChange={(e) => setNumQ(e.target.value)} disabled={ingesting} />
            <select value={difficulty} onChange={(e) => setDifficulty(e.target.value)} disabled={ingesting}>
              <option>easy</option>
              <option>medium</option>
              <option>hard</option>
            </select>
            <button className="primary" onClick={doQuiz} disabled={ingesting}>Generate Quiz</button>
          </div>

          {quizLoading ? (
            <div className="skeleton-card" />
          ) : (
            quiz.length > 0 && (
              <>
                <h4>Quiz</h4>
                {quiz.map((q, i) => (
                  <div className="quiz-item" key={i}>
                    <div>Q{i + 1}. {q.question}</div>
                    <ul className="options">
                      {(q.options || []).map((o, j) => (
                        <li key={j} onClick={() => recordAnswer(i, o)}>
                          {o}
                        </li>
                      ))}
                    </ul>
                    <div>Answer: {q.correct_answer}</div>
                    <div>Explanation: {q.explanation}</div>
                    <div><strong>Source citations</strong></div>
                    {(q.source_refs || []).map((r, k) => (
                      <div key={k}>
                        • {r.source} · page {r.page ?? "-"} · section {r.section ?? "-"} · score {(r.score ?? 0).toFixed(3)}
                      </div>
                    ))}
                  </div>
                ))}
                <button className="primary" onClick={submitQuizScore} disabled={ingesting}>Submit Score</button>
              </>
            )
          )}

          {quizMetrics && (
            <div className="metrics">
              <h4>Quiz Metrics</h4>
              <div className="grid">
                <div><span>Total</span><strong>{quizMetrics.total_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Embed</span><strong>{quizMetrics.embedding_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Retrieve</span><strong>{quizMetrics.retrieval_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Generation</span><strong>{quizMetrics.generation_time_ms.toFixed(1)} ms</strong></div>
                <div><span>Tokens</span><strong>{quizMetrics.tokens_generated}</strong></div>
                <div><span>Prompt tokens</span><strong>{quizMetrics.prompt_tokens}</strong></div>
                <div><span>Client</span><strong>{quizMetrics.client_total_ms.toFixed(1)} ms</strong></div>
              </div>
            </div>
          )}

          {scoreInfo && (
            <div className="metrics">
              <h4>Adaptive Difficulty</h4>
              <div className="grid">
                <div><span>Topic</span><strong>{scoreInfo.topic}</strong></div>
                <div><span>Avg score</span><strong>{(scoreInfo.avg_score * 100).toFixed(1)}%</strong></div>
                <div><span>Attempts</span><strong>{scoreInfo.attempts}</strong></div>
                <div><span>Next</span><strong>{scoreInfo.next_difficulty}</strong></div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* 4) Study Plan */}
      {active === "plan" && (
        <section className="card" key={`plan-${corpusVersion}`}>
          <h3>4) Study Plan</h3>
          <div className="row">
            <input type="text" value={topic} onChange={(e) => setTopic(e.target.value)} placeholder="Topic" disabled={ingesting} />
            <button className="primary" onClick={getPlan} disabled={ingesting}>Generate Study Plan</button>
          </div>

          {planLoading ? (
            <div className="skeleton-card" />
          ) : (
            plan && (
              <>
                <h4>Summary</h4>
                <div className="card">{plan.summary}</div>
                <h4>Key Concepts</h4>
                <ul className="list">
                  {plan.key_concepts.map((c, i) => (<li key={i}>• {c}</li>))}
                </ul>
                <h4>Spaced Repetition Schedule</h4>
                <ul className="list">
                  {plan.schedule.map((s, i) => (<li key={i}>• {s.date}: {s.activity}</li>))}
                </ul>
              </>
            )
          )}

          {planMetrics && (
            <div className="metrics">
              <h4>Plan Metrics</h4>
              <div className="grid">
                <div><span>Client total</span><strong>{planMetrics.client_total_ms.toFixed(1)} ms</strong></div>
              </div>
            </div>
          )}
        </section>
      )}

      <div className="footer">· Agentic RAG · Built by Sakthivel</div>
      <Toast type={toast.type} text={toast.text} />
    </div>
  );
}
