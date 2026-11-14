"""
Reranking: re-scores the hybrid-search candidates with a slower, more accurate
model and keeps the best few.  Every reranker returns relevance in 0..1 so the
rest of the code can use one threshold ("is anything relevant at all?").

* CrossEncoderReranker: reads (question, passage) together. Best quality.
* LexicalReranker: offline fallback based on how many question words the passage covers.
"""
import logging
import math
import re
from functools import lru_cache
from .. import config
from .chunker import Chunk
from .keyword_search import tokens

log = logging.getLogger(__name__)

STOPWORDS = set("""a an the is are was were be been of to in on for and or not no do does did can could
should would will what which who whom whose how why when where this that these those it its my me i you
your we our their them they from by with as at about any there under policy plan cover covers covered
coverage tell please give explain details detail information info rule rules apply applies insurance insurer pay long must start before after get benefit benefits""".split())


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def content_terms(text: str, exclude: set[str] = frozenset()) -> set[str]:
    return {_stem(t) for t in tokens(text) if t not in STOPWORDS and t not in exclude and len(t) > 1}


class LexicalReranker:
    name = "lexical"
    min_relevance = 0.3   # at least ~a third of the question's content words must appear

    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]:
        scored = []
        for ch in chunks:
            product_words = set(tokens(ch.product_name))       # every chunk contains these
            q = content_terms(query, exclude=product_words)
            if not q:
                scored.append((ch, 0.0)); continue
            body = content_terms(ch.text, exclude=product_words)
            title = content_terms(ch.section_title)
            score = len(q & body) / len(q) + (0.15 if q & title else 0.0)
            scored.append((ch, min(score, 1.0)))
        return sorted(scored, key=lambda x: x[1], reverse=True)


class CrossEncoderReranker:
    name = "cross-encoder"
    min_relevance = 0.05

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, chunks: list[Chunk]) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        logits = self.model.predict([(query, c.text) for c in chunks])
        scored = [(c, 1.0 / (1.0 + math.exp(-float(x)))) for c, x in zip(chunks, logits)]
        return sorted(scored, key=lambda x: x[1], reverse=True)


@lru_cache(maxsize=1)
def get_reranker():
    backend = config.RERANKER_BACKEND
    if backend in ("auto", "cross-encoder"):
        try:
            return CrossEncoderReranker(config.RERANKER_MODEL)
        except Exception as exc:
            if backend == "cross-encoder":
                raise
            log.warning("Cross-encoder unavailable (%s). Using lexical reranker.", exc)
    return LexicalReranker()
