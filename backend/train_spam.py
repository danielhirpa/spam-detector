import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent


def clean_text(text: str) -> str:
    """Basic NLP text preprocessing: lowercase, strip URLs/non-letters, collapse spaces."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " url ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_sample_emails() -> pd.DataFrame:
    """Sample labeled emails (1 = spam, 0 = ham/legitimate). Replace with a CSV later."""
    rows = [
        ("WIN A FREE IPHONE 16 NOW! Click here to claim your prize today.", 1),
        ("Urgent: Your bank account is suspended. Verify password immediately.", 1),
        ("Congratulations! You won $10,000 cash reward. Reply with details.", 1),
        ("Limited offer! Cheap meds and crypto signals guaranteed profit.", 1),
        ("Get rich quick from home! No experience needed, earn $500 daily.", 1),
        ("Exclusive bonus! Free gift card waiting for you, act now.", 1),
        ("You have been selected for a free vacation voucher. Claim now!", 1),
        ("Reset your billing info today or your subscription will expire.", 1),
        ("Earn extra income fast! Click the link below to start.", 1),
        ("Winner alert! Free lottery ticket and instant cash payout.", 1),
        ("Hi Daniel, are we still meeting at 2 PM to review the project?", 0),
        ("Please find the attached notes from today's team standup.", 0),
        ("Reminder: Your lab report is due on Thursday at 5 PM.", 0),
        ("Can you push the latest commit to the dev branch when ready?", 0),
        ("Lunch at the cafeteria around 12:30? Let me know.", 0),
        ("Thanks for sharing the slides, they were super clear.", 0),
        ("Your GitHub pull request was merged into main.", 0),
        ("Let's schedule a quick call tomorrow morning to debug the API.", 0),
        ("Attached is the invoice for this month's hosting service.", 0),
        ("See you at the study session in the library this evening.", 0),
    ]
    # Repeat with slight variations so train/test split has enough samples
    expanded = []
    for idx, (text, label) in enumerate(rows):
        expanded.append((f"{text} #{idx}", label))
    return pd.DataFrame(expanded, columns=["text", "label"])


def main() -> None:
    df = get_sample_emails()
    df["cleaned"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=1000,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.5)),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
    }

    print("Accuracy :", metrics["accuracy"])
    print("Precision:", metrics["precision"])
    print("Recall   :", metrics["recall"])

    artifact = {"pipeline": pipeline, "metrics": metrics}
    joblib.dump(artifact, BASE_DIR / "spam_model.joblib")
    print("Saved model to backend/spam_model.joblib")


if __name__ == "__main__":
    main()