from pydantic import BaseModel
from typing import List, Optional, Dict

class IngestResponse(BaseModel):
    total_time_ms: float
    files_ingested: int
    chunks_created: int
    embedding_time_ms: float
    faiss_build_time_ms: float

class QueryRequest(BaseModel):
    query: str

class ChunkRef(BaseModel):
    chunk_id: str
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    score: float

class QueryResponse(BaseModel):
    answer: str
    retrieved_chunks: List[ChunkRef]
    metrics: Dict[str, float]

class QuizRequest(BaseModel):
    topic: str
    num_questions: int = 5
    difficulty: str = "medium"  

class QuizItem(BaseModel):
    question: str
    options: List[str]
    correct_answer: str
    explanation: str
    source_refs: List[ChunkRef]

class QuizResponse(BaseModel):
    items: List[QuizItem]
    metrics: Dict[str, float]

class ScoreRequest(BaseModel):
    topic: str
    score: float  # 0.0 - 1.0
    questions_attempted: int

class ScoreResponse(BaseModel):
    topic: str
    avg_score: float
    attempts: int
    next_difficulty: str

class StudyPlanRequest(BaseModel):
    topic: str
    days: int = 14

class StudyPlanResponse(BaseModel):
    topic: str
    summary: str
    key_concepts: List[str]
    schedule: List[Dict[str, str]]  