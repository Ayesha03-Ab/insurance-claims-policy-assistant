import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.rag.vector_store import build_index
from src.rag.embeddings import get_embedder

if __name__ == "__main__":
    n = build_index(force="--force" in sys.argv)
    print(f"{n} chunks indexed in Qdrant with embedder: {get_embedder().name}")
