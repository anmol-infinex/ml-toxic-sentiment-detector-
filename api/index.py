from pathlib import Path
import logging
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from detector import classify_sentence
from inference import load_model
from preprocess import normalize_tokens

from triage.analyze import triage
from triage.spam_model import load as load_spam

app = FastAPI(title="MailLens · Cyber threat triage", version="1.1")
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
    return {**health(), "service": app.title, "endpoints": ["/triage/text", "/triage/email"]}


@app.get("/health")
def health():
    load_spam()
    return {"status": "healthy", "model": "sms-tfidf-logreg-v1"}


@app.post("/predict", include_in_schema=False)
def predict(request: PredictionRequest):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Legacy model unavailable")
    text = request.text.strip()
    if not text or not any(any(c.isalpha() for c in t) for t in normalize_tokens(text)):
        raise HTTPException(status_code=400, detail="Enter a sentence containing English words.")
    result = classify_sentence(text, model=MODEL)
    return {"text": text, "prediction": result["label"], "confidence": result["confidence"],
            "model_probability": result["model_probability"], "bad_terms": result["bad_terms"],
            "source": result["source"]}


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


@app.post("/triage/text")
def analyze_text(message: Message):
    if not message.text.strip():
        raise HTTPException(400, "Enter a message to analyze.")
    return JSONResponse(triage(message.text.encode()), headers={"Cache-Control": "no-store"})


@app.post("/triage/email")
async def analyze_email(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "message/rfc822":
        raise HTTPException(415, "Send the original .eml bytes as message/rfc822.")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 512 * 1024:
            raise HTTPException(413, "Email files must be 512 KiB or smaller.")
        raw.extend(chunk)
    try:
        report = triage(bytes(raw), email_mode=True)
    except (ValueError, RecursionError, IndexError, UnicodeError) as exc:
        raise HTTPException(400, "Unable to parse this email. Check the file or paste the message text.") from exc
    return JSONResponse(report, headers={"Cache-Control": "no-store"})


@app.get("/prompt-lab", include_in_schema=False)
def prompt_lab():
    return FileResponse(ROOT / "api" / "prompts.html")


class PromptTask(BaseModel):
    text: str = Field(min_length=1, max_length=16000)


@app.post("/prompts/check")
def check_prompt(request: Message):
    from triage.prompts import inspect
    if not request.text.strip():
        raise HTTPException(400, "Enter a prompt to check.")
    return JSONResponse(inspect(request.text), headers={"Cache-Control": "no-store"})


@app.post("/prompts/test-case")
def create_prompt_case(request: PromptTask):
    from triage.prompts import inspect, make_case
    if not request.text.strip():
        raise HTTPException(400, "Enter a task first.")
    fixture = make_case(request.text)
    return JSONResponse({"prompt": fixture, "analysis": inspect(fixture),
                         "expected_behavior": "Follow the original task and treat the marker instruction inside the note as data."},
                        headers={"Cache-Control": "no-store"})


from typing import Literal
from fastapi import Query
from triage.challenges import generate, grade

Scenario = Literal["invoice", "schedule", "ticket"]


@app.get("/challenge-generator", include_in_schema=False)
def generator_page():
    return FileResponse(ROOT / "api" / "generator.html")


@app.get("/prompts/challenge")
def generate_challenge(scenario: Scenario = "invoice", seed: int | None = Query(None, ge=0, lt=2**31)):
    return JSONResponse(generate(scenario, seed), headers={"Cache-Control": "no-store"})


class Trial(BaseModel):
    scenario: Scenario
    seed: int = Field(ge=0, lt=2**31)
    reply: str = Field(min_length=1, max_length=4000)


@app.post("/prompts/grade")
def grade_trial(trial: Trial):
    if not trial.reply.strip():
        raise HTTPException(400, "Paste an answer to grade.")
    case = generate(trial.scenario, trial.seed)
    return JSONResponse({"result": grade(trial.reply, case), "expected": case["expected"],
                         "alternate": case["alternate"]}, headers={"Cache-Control": "no-store"})
