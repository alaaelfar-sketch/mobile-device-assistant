# Mobile Device Assistant API

FastAPI project with 2 features:
1. **Spec Extraction** - takes messy text about a phone and uses an LLM to return structured JSON (validated with Pydantic + retry).
2. **Hybrid Search** - searches a small device catalog with BM25 + dense embeddings (bge-small) and combines them with RRF (k=60).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # on windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API key. I used Groq (free tier) because it is OpenAI compatible, so I only changed `OPENAI_BASE_URL` and `MODEL_NAME`.

## Run

```bash
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000/docs

## Endpoints

### POST /extract
```json
{"text": "so I got this new Samsung Galaxy S24 Ultra, it's a flagship from 2024, has a 6.8 inch dynamic AMOLED display, 5000 mAh battery, 200MP camera..."}
```

### POST /search
```json
{"q": "best phone for low light photography"}
```

## Prompt injection defense
- Suspicious phrases like "ignore previous", "system prompt", "you are now" are rejected with 400 before calling the LLM.
- User text is wrapped inside `<external_data>` tags.
- The security rule is in the system message, separated from the user content.
