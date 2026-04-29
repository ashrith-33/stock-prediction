import yfinance as yf
import pandas as pd
import numpy as np
import requests
import torch

from datetime import datetime, timezone
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
from transformers import AutoTokenizer, AutoModelForSequenceClassification


TICKER = "GOLDBEES.NS"
WINDOW = 20

FEATURES = [
    "Close",
    "Volume",
    "MA10",
    "MA20",
    "Volatility",
    "Sentiment"
]

NEWS_API_KEY = "YOUR_NEWSAPI_KEY"

# ------------------------------
# LOAD FinBERT
# ------------------------------
MODEL_NAME = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
sentiment_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

def finbert_score(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = sentiment_model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1).detach().numpy()[0]
    return probs[2] - probs[0]

# ------------------------------
# MACRO SENTIMENT
# ------------------------------
def fetch_macro_sentiment():
    url = (
        "https://newsapi.org/v2/everything?"
        "q=gold OR inflation OR war OR conflict OR sanctions OR "
        "Federal Reserve OR interest rates OR USD&"
        "language=en&sortBy=publishedAt&"
        f"apiKey={NEWS_API_KEY}"
    )

    r = requests.get(url)
    articles = r.json().get("articles", [])

    scores = []
    now = datetime.now(timezone.utc)

    for a in articles[:30]:
        text = ((a.get("title") or "") + " " + (a.get("description") or "")).lower()
        if len(text) < 20:
            continue

        score = finbert_score(text)

        published = a.get("publishedAt")
        if published:
            t = datetime.fromisoformat(published.replace("Z", "+00:00"))
            age = (now - t).total_seconds() / 3600
        else:
            age = 72

        weight = 1.3 if age <= 6 else 0.8 if age <= 24 else 0.4
        scores.append(score * weight)

    return float(np.mean(scores)) if scores else 0.0

# ------------------------------
# INPUT WINDOW
# ------------------------------
def get_latest_window():
    df = yf.download(TICKER, period="6mo")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["Return"] = df["Close"].pct_change()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["Volatility"] = df["Return"].rolling(10).std()

    sentiment = fetch_macro_sentiment()
    df["Sentiment"] = sentiment

    df.dropna(inplace=True)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[FEATURES])

    return np.expand_dims(scaled[-WINDOW:], axis=0), sentiment, df["Close"].iloc[-1]

# ------------------------------
# PREDICT
# ------------------------------
def predict_next_day():
    model = load_model("goldbees_lstm.keras", compile=False)

    X, sentiment, current_price = get_latest_window()
    predicted_return, direction = model.predict(X)

    variation_pct = predicted_return[0][0] * 100

    return (
        variation_pct,
        float(direction[0][0]),
        sentiment,
        current_price
    )
