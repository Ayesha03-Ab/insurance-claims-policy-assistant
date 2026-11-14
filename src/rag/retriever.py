r"""
The full policy-RAG retrieval pipeline:

    question --> metadata filter (product) --> vector search (Qdrant)
                                           \-> BM25 keyword search
             --> Reciprocal Rank Fusion --> rerank --> relevance check --> top chunks
"""
from dataclasses import dataclass, field
from functools import lru_cache
from .. import config
from .chunker import Chunk
from .hybrid import reciprocal_rank_fusion
from .keyword_search import KeywordIndex
from .reranker import get_reranker
from .vector_store import vector_search


@dataclass
class Retrieval:
    query: str
    product_name: str | None
    results: list[tuple[Chunk, float]] = field(default_factory=list)   # (chunk, relevance 0..1)
    relevant: bool = False        # False => the documents do not answer this question
    reranker: str = ""

    @property
    def chunks(self) -> list[Chunk]:
        return [c for c, _ in self.results]


@lru_cache(maxsize=1)
def _keyword_index() -> KeywordIndex:
    return KeywordIndex()


def retrieve(query: str, product_name: str | None = None,
             top_k: int = config.FINAL_TOP_K) -> Retrieval:
    n = config.CANDIDATES_PER_RETRIEVER
    vec = vector_search(query, product_name, top_k=n)
    kw = _keyword_index().search(query, product_name, top_k=n)
    fused = reciprocal_rank_fusion([vec, kw])
    reranker = get_reranker()
    ranked = reranker.rerank(query, [c for c, _ in fused[: n * 2]])
    relevant = bool(ranked) and ranked[0][1] >= reranker.min_relevance
    keep = [(c, s) for c, s in ranked if s >= reranker.min_relevance][:top_k]
    return Retrieval(query, product_name, keep, relevant and bool(keep), reranker.name)


def retrieve_many(queries: list[str], product_name: str | None,
                  top_k: int = config.FINAL_TOP_K) -> list[Retrieval]:
    return [retrieve(q, product_name, top_k) for q in queries]
