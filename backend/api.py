import re
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "spam_model.joblib"

app = FastAPI(title="Email Spam Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class EmailRequest(BaseModel):
    email_text: str = Field(..., min_length=3, examples=["Win a free gift card now!"])


def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=500, detail="Run backend/train_spam.py first.")
    return joblib.load(MODEL_PATH)


@app.get("/metrics")
def get_metrics():
    return load_artifact()["metrics"]


@app.post("/predict")
def predict_spam(req: EmailRequest):
    artifact = load_artifact()
    pipeline = artifact["pipeline"]
    cleaned = clean_text(req.email_text)

    spam_prob = float(pipeline.predict_proba([cleaned])[0][1])
    is_spam = spam_prob >= 0.5

    return {
        "is_spam": is_spam,
        "label": "Spam" if is_spam else "Not Spam (Ham)",
        "spam_probability": round(spam_prob, 4),
        "cleaned_preview": cleaned,
    }