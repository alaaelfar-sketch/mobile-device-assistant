from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.schema.device import (
    ExtractRequest,
    ExtractResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.extraction import extract_device
from app.services.search import hybrid_search

load_dotenv()

app = FastAPI(title="Mobile Device Assistant API")

MAX_QUERY_LENGTH = 500

SUSPICIOUS_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "system prompt",
    "you are now",
    "disregard",
]


def is_suspicious(text: str) -> bool:
    for phrase in SUSPICIOUS_PHRASES:
        if phrase in text:
            return True
    return False


@app.get("/")
def home():
    return {"message": "Mobile Device Assistant API is running"}


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")

    # layer 1: block injection before calling the llm
    if is_suspicious(request.text):
        raise HTTPException(status_code=400, detail="Suspicious input detected (possible prompt injection)")

    try:
        device = extract_device(request.text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return device.model_dump()


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    if len(request.q) > MAX_QUERY_LENGTH:
        raise HTTPException(status_code=400, detail="Query is too long (max 500 characters)")

    results = hybrid_search(request.q)
    return SearchResponse(
        results=[SearchResult(document=doc, score=score) for doc, score in results]
    )
