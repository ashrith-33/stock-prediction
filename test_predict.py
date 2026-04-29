from predict import predict_next_day

price, prob, sentiment = predict_next_day()

print("Expected Price:", price)
print("Direction:", "UP 📈" if prob > 0.5 else "DOWN 📉")
print("Confidence:", prob)
print("News Sentiment:", sentiment)
