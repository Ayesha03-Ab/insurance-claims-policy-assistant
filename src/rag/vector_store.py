"""Qdrant vector store (local, on-disk mode: no Docker or server required)."""
import atexit
import json
import logging
from qdrant_client import QdrantClient, models
from .. import config
from .chunker import Chunk, load_all_chunks
from .embeddings import get_embedder

log = logging.getLogger(__name__)
_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    """One client per process (Qdrant local mode locks its folder)."""
    global _client
    if _client is None:
        config.QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=str(config.QDRANT_DIR))
    return _client


def close_client() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


def _meta_path():
    return config.QDRANT_DIR / "index_meta.json"


def index_is_current(chunks: list[Chunk]) -> bool:
    """True if the stored index was built with the same embedder and chunks."""
    try:
        meta = json.loads(_meta_path().read_text())
        client = get_client()
        return (client.collection_exists(config.QDRANT_COLLECTION)
                and meta["embedder"] == get_embedder().name
                and meta["n_chunks"] == len(chunks)
                and client.count(config.QDRANT_COLLECTION).count == len(chunks))
    except Exception:
        return False


def build_index(force: bool = False) -> int:
    """Embed every policy chunk and store it with its metadata in Qdrant."""
    chunks = load_all_chunks()
    if not force and index_is_current(chunks):
        return len(chunks)
    embedder, client = get_embedder(), get_client()
    if client.collection_exists(config.QDRANT_COLLECTION):
        client.delete_collection(config.QDRANT_COLLECTION)
    client.create_collection(
        config.QDRANT_COLLECTION,
        vectors_config=models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE))
    # (With a Qdrant *server* you would also create a payload index on
    #  "product_name" here; local mode filters without one.)
    vectors = embedder.embed([c.text for c in chunks])
    client.upsert(config.QDRANT_COLLECTION, points=[
        models.PointStruct(id=i, vector=v, payload={**c.metadata(), "text": c.text})
        for i, (c, v) in enumerate(zip(chunks, vectors))])
    _meta_path().write_text(json.dumps({"embedder": embedder.name, "n_chunks": len(chunks)}))
    log.info("indexed %d chunks with %s", len(chunks), embedder.name)
    return len(chunks)


def vector_search(query: str, product_name: str | None = None, top_k: int = 8):
    """Semantic search. `product_name` is a metadata filter, so only that
    policy's chunks are searched. Returns [(Chunk, score)]."""
    flt = None
    if product_name:
        flt = models.Filter(must=[models.FieldCondition(
            key="product_name", match=models.MatchValue(value=product_name))])
    qvec = get_embedder().embed([query])[0]
    res = get_client().query_points(config.QDRANT_COLLECTION, query=qvec,
                                    query_filter=flt, limit=top_k, with_payload=True)
    out = []
    for p in res.points:
        pl = dict(p.payload)
        text = pl.pop("text")
        out.append((Chunk(text=text, **pl), float(p.score)))
    return out


atexit.register(close_client)
