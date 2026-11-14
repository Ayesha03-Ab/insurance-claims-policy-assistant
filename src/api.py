"""
FastAPI layer between the UI and the LangGraph workflow.

    uvicorn src.api:app --reload        (docs at http://127.0.0.1:8000/docs)
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from . import config
from .bootstrap import ensure_ready
from .graph import ask, get_graph
from .llm import llm_name
from .rag.embeddings import get_embedder
from .rag.reranker import get_reranker

logging.basicConfig(level=logging.INFO)

EXAMPLES = [
    "What is the status of claim CLM300210?",
    "What is the maternity waiting period under Health Secure Plus?",
    "Analyze claim CLM300500 and tell me if documents are missing.",
    "Which documents are missing for claim CLM300101?",
    "Is dental treatment covered under Family Care Gold?",
    "How many claims were rejected?",
    "What is the most common rejection reason?",
    "Find network hospitals in Pune with Cardiology",
    "Is hospital HOSP1009 in the network?",
    "Does the Senior Health Shield cover space travel?",
]

_last_claim: dict[str, str] = {}      # session_id -> last claim discussed (for "this claim")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_ready()
    get_graph()
    yield


app = FastAPI(title="Insurance Claims & Policy Intelligence Assistant", version="1.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str = Field(..., examples=["What is the status of claim CLM300210?"])
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    route: str | None
    method: str | None
    claim_id: str | None
    entities: dict
    sources: list[str]
    data: dict | None
    retrievals: list | None
    warnings: list[str]
    trace: list[str]
    blocked: bool
    llm: str


@app.get("/", include_in_schema=False)
def home():
    """The Claims Desk web page (same server, so no CORS setup needed)."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    from .rag.vector_store import get_client
    n = get_client().count(config.QDRANT_COLLECTION).count
    return {"status": "ok", "database": config.DB_PATH.exists(), "indexed_chunks": n,
            "embedder": get_embedder().name, "reranker": get_reranker().name, "llm": llm_name()}


@app.get("/examples")
def examples():
    return {"examples": EXAMPLES}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    sid = req.session_id or "default"
    result = ask(req.question, context_claim_id=_last_claim.get(sid))
    if result["claim_id"] and not result["blocked"]:
        _last_claim[sid] = result["claim_id"]
    return result
