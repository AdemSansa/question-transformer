"""
api.py
──────
FastAPI server exposing the Question Transformer as a REST API.

Start the server:
    python api.py
    OR
    uvicorn api:app --reload

Then call the API:
    POST http://localhost:8000/transform
    Body: { "question": "I feel stressed when deadlines approach." }
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformer import transform_question
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="Question Transformer API",
    description="Transforms any question into 5 different styles using Llama AI (via Groq).",
    version="1.0.0",
)

# Allow Java (or any client) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request & Response models ────────────────────────────────
class TransformRequest(BaseModel):
    question: str
    api_key: str | None = None  # Optional: override the .env key per request


class TransformResponse(BaseModel):
    original: str
    rewritten: dict


# ── Endpoints ────────────────────────────────────────────────
@app.get("/")
def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "message": "Question Transformer API is live!",
        "usage": "POST /transform with { 'question': 'your question here' }",
        "docs": "/docs",
    }


@app.post("/transform", response_model=TransformResponse)
def transform(request: TransformRequest):
    """
    Transform a question into 5 different writing styles.

    - **question**: The input sentence or question (required)
    - **api_key**: Your Groq API key (optional — uses GROQ_API_KEY env var if not provided)
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = transform_question(
            question=request.question.strip(),
            api_key=request.api_key,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Llama API error: {str(e)}")

    return TransformResponse(original=request.question, rewritten=result)


# ── Run directly ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port, reload=False)
