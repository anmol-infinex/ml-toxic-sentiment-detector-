from pathlib import Path
import logging
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from detector import classify_sentence
from inference import load_model
from preprocess import normalize_tokens

app = FastAPI(title="ML Toxic Sentiment Detector", version="2.0")
try:
    MODEL = load_model()
except (OSError, ValueError, KeyError):
    logging.exception("Unable to load bundled sentiment model")
    MODEL = None


class PredictionRequest(BaseModel):
    text: str = Field(max_length=1500)


@app.get("/")
def root(request: Request):
    if "text/html" in request.headers.get("accept", ""):
        return FileResponse(ROOT / "api" / "workbench.html")
    return {**health(), "service": app.title, "message": 'POST JSON {"text":"..."} to /predict'}


@app.get("/health")
def health():
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return {"status": "healthy", "model": "bundled-tfidf-logreg-v2"}


@app.post("/predict")
def predict(request: PredictionRequest):
    health()
    text = request.text.strip()
    if not text or not any(any(c.isalpha() for c in t) for t in normalize_tokens(text)):
        raise HTTPException(status_code=400, detail="Enter a sentence containing English words.")
    result = classify_sentence(text, model=MODEL)
    return {"text": text, "prediction": result["label"], "confidence": result["confidence"],
            "model_probability": result["model_probability"], "bad_terms": result["bad_terms"],
            "source": result["source"]}
