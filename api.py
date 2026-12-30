"""FastAPI service: ask questions about the 10-K corpus, get cited answers."""
import time

from fastapi import FastAPI
from pydantic import BaseModel

from query import answer

app = FastAPI(
    title="Legal/Finance Document Intelligence API",
    version="0.2.0",
    description="RAG over real SEC 10-K filings. Local LLM (qwen2.5:3b), "
                "local embeddings (nomic-embed-text), ChromaDB store.",
)


class Question(BaseModel):
    question: str


class Citation(BaseModel):
    source: str
    chunk_index: int
    relevance: float


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    seconds: float


@app.get("/health")
def health():
    return {"status": "ok", "models": ["qwen2.5:3b", "nomic-embed-text"]}


@app.post("/ask", response_model=AnswerResponse)
def ask(q: Question):
    t0 = time.time()
    text, retrieved = answer(q.question)
    citations = [
        Citation(source=m["source"], chunk_index=m["chunk_index"], relevance=round(d, 4))
        for _, m, d in retrieved
    ]
    return AnswerResponse(answer=text, citations=citations, seconds=round(time.time() - t0, 1))