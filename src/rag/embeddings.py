"""
Embedding models. `get_embedder()` returns an object with `.embed(list[str])`.

* SentenceTransformerEmbedder: real semantic embeddings (default, needs a one-time
  model download from Hugging Face).
* HashingEmbedder: dependency-free fallback so the project still runs offline.
  It matches words, not meaning, so retrieval is weaker, and the app warns you.
"""
import hashlib
import logging
import math
import re
from functools import lru_cache
from .. import config

log = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = f"sbert:{model_name}"
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


class HashingEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash:{dim}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            words = re.findall(r"[a-z0-9]+", text.lower())
            for w in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 100) & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@lru_cache(maxsize=1)
def get_embedder():
    backend = config.EMBEDDING_BACKEND
    if backend in ("auto", "sbert"):
        try:
            return SentenceTransformerEmbedder(config.EMBEDDING_MODEL)
        except Exception as exc:
            if backend == "sbert":
                raise
            log.warning("sentence-transformers unavailable (%s). Using hashing fallback: "
                        "install it and re-run for better retrieval.", exc)
    return HashingEmbedder()
