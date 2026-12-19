from typing import Dict, List, Literal

from pydantic import BaseModel


# main model for the device
class Device(BaseModel):
    brand: str
    model: str
    specs: Dict[str, str]
    release_year: int
    price_tier: Literal["budget", "mid-range", "flagship"]


# ---- request / response models for the API ----

class ExtractRequest(BaseModel):
    text: str


class ExtractResponse(Device):
    # same fields as Device so i just inherit it
    pass


class SearchRequest(BaseModel):
    q: str


class SearchResult(BaseModel):
    document: str
    score: float


class SearchResponse(BaseModel):
    results: List[SearchResult]
