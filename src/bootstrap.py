"""First-run setup: build the SQLite database and the Qdrant index if missing."""
import logging
from . import config
from .db import build_database
from .rag.vector_store import build_index

log = logging.getLogger(__name__)


def ensure_ready() -> None:
    if not (config.DATA_DIR / "claims.csv").exists() and not config.DB_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found in {config.DATA_DIR}. Copy the CSV files and the "
            "policy_documents/ folder into the data/ folder (see README).")
    if not config.DB_PATH.exists():
        log.info("Building database (one time, ~20 seconds)...")
        build_database()
    build_index()          # no-op when the index is already current
