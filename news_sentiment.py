import requests
from datetime import datetime
from sentiment import get_sentiment_score

NEWS_API_KEY = "bcc4d2329de546f7b61cbe9583836c98"

def fetch_gold_news():
    url = (
        "https://newsapi.org/v2/everything?"
        "q=gold OR inflation OR interest rates OR geopolitics&"
        "language=en&"
        "sortBy=publishedAt&"
        f"apiKey={NEWS_API_KEY}"
    )

    response = requests.get(url)
    articles = response.json().get("articles", [])

    sentiments = []

    for article in articles[:10]:  # limit to avoid overload
        text = (article["title"] or "") + " " + (article["description"] or "")
        score = get_sentiment_score(text)
        sentiments.append(score)

    if len(sentiments) == 0:
        return 0.0

    return sum(sentiments) / len(sentiments)
