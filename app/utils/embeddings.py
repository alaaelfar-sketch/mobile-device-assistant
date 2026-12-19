import numpy as np
from sentence_transformers import SentenceTransformer

from app.data.devices import DEVICE_DOCUMENTS

MODEL_ID = "BAAI/bge-small-en-v1.5"

model = SentenceTransformer(MODEL_ID)

# encode all the documents once
doc_embeddings = model.encode(DEVICE_DOCUMENTS, normalize_embeddings=True)


def dense_search(query: str):
    query_emb = model.encode(query, normalize_embeddings=True)
    # vectors are normalized so dot product = cosine similarity
    similarities = np.dot(doc_embeddings, query_emb)
    ranked = np.argsort(similarities)[::-1]
    return ranked.tolist()
