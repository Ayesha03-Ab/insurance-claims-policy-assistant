"""Hybrid search = vector (meaning) + BM25 (exact words), merged with
Reciprocal Rank Fusion: a chunk ranked high by either list rises to the top."""
from .. import config
from .chunker import Chunk


def reciprocal_rank_fusion(result_lists: list[list[tuple[Chunk, float]]],
                           k: int = config.RRF_K) -> list[tuple[Chunk, float]]:
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for results in result_lists:
        for rank, (chunk, _score) in enumerate(results, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id[chunk.chunk_id] = chunk
    return [(by_id[cid], s) for cid, s in sorted(fused.items(), key=lambda x: x[1], reverse=True)]
