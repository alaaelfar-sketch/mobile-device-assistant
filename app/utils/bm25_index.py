from rank_bm25 import BM25Okapi

from app.data.devices import DEVICE_DOCUMENTS


def tokenize(text: str):
    return text.lower().split()


# build the index one time when the module is imported (not every request)
tokenized_docs = [tokenize(doc) for doc in DEVICE_DOCUMENTS]
bm25 = BM25Okapi(tokenized_docs)


def bm25_search(query: str):
    scores = bm25.get_scores(tokenize(query))
    # sort the indices from highest score to lowest
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return ranked
