"""BM25 keyword search over policy chunks (the 'keyword' half of hybrid search)."""
import re
from rank_bm25 import BM25Okapi
from .chunker import Chunk, load_all_chunks


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class KeywordIndex:
    def __init__(self, chunks: list[Chunk] | None = None):
        self.chunks = chunks or load_all_chunks()
        self.bm25 = BM25Okapi([tokens(c.text) for c in self.chunks])

    def search(self, query: str, product_name: str | None = None, top_k: int = 5):
        """Returns [(chunk, score)]. `product_name` filters to one policy."""
        scores = self.bm25.get_scores(tokens(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        if product_name:
            ranked = [r for r in ranked if r[0].product_name.lower() == product_name.lower()]
        return [(c, float(s)) for c, s in ranked[:top_k] if s > 0]
