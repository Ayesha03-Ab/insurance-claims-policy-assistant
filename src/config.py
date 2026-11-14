"""Central settings. Paths, thresholds and switches live here; everything can be
overridden with environment variables or a .env file (see .env.example)."""
import os
from pathlib import Path

try:  # optional: load a .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
POLICY_DOCS_DIR = DATA_DIR / "policy_documents"
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "insurance.db"))
QDRANT_DIR = Path(os.getenv("QDRANT_DIR", BASE_DIR / "qdrant_storage"))
EVAL_DIR = BASE_DIR / "eval"

# CSV file -> table name in the database
TABLES = {
    "customers": "customers.csv",
    "policies": "policies.csv",
    "claims": "claims.csv",
    "claim_documents": "claim_documents.csv",
    "hospitals": "hospitals.csv",
    "customer_interactions": "customer_interactions.csv",
}

# A claim document is a "problem" if it was never uploaded,
# or if its verification is still Pending / Rejected.
PROBLEM_VERIFICATION = ("Pending", "Rejected")

# ---- Vector DB (Qdrant, local mode: no server needed) -----------------------
QDRANT_COLLECTION = "policy_chunks"

# ---- Embeddings / reranker --------------------------------------------------
# "auto": use sentence-transformers if it works, else a built-in hashing fallback
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto")      # auto | sbert | hash
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "auto")        # auto | cross-encoder | lexical
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ---- Retrieval --------------------------------------------------------------
CANDIDATES_PER_RETRIEVER = 8   # taken from vector search and from BM25
FINAL_TOP_K = 3                # chunks passed to the LLM after reranking
RRF_K = 60                     # reciprocal-rank-fusion constant

# ---- LLM --------------------------------------------------------------------
# auto: OpenRouter (Llama) if OPENROUTER_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set,
#       else no LLM (template answers).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")                # auto | openrouter | anthropic | none
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
# Free Llama model on OpenRouter. Free model IDs rotate: check https://openrouter.ai/models
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
# Tried in order if the main model fails (rate limit, model removed, ...). Comma-separated.
OPENROUTER_FALLBACK_MODELS = [m.strip() for m in os.getenv("OPENROUTER_FALLBACK_MODELS", "openrouter/free").split(",") if m.strip()]
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "Insurance Claims Assistant")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
LLM_TEMPERATURE = 0.0
ROUTER_MODE = os.getenv("ROUTER_MODE", "rules")                 # rules | llm_first

# ---- Guardrails -------------------------------------------------------------
MAX_QUESTION_CHARS = 1000
MASK_PII = os.getenv("MASK_PII", "true").lower() == "true"      # mask customer names
