from typing import List, Tuple

from app.data.devices import DEVICE_DOCUMENTS
from app.utils.bm25_index import bm25_search
from app.utils.embeddings import dense_search

RRF_K = 60


def rrf(sparse_ranking, dense_ranking, k=RRF_K):
    scores = {}

    for rank, doc_id in enumerate(sparse_ranking):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    for rank, doc_id in enumerate(dense_ranking):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)

    return scores


def hybrid_search(query: str, k: int = 3) -> List[Tuple[str, float]]:
    sparse = bm25_search(query)
    dense = dense_search(query)

    fused = rrf(sparse, dense)
    top = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]

    results = []
    for doc_id, score in top:
        results.append((DEVICE_DOCUMENTS[doc_id], score))
    return results
