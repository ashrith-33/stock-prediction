import streamlit as st
from predict import predict_next_day

st.set_page_config(
    page_title="GOLDBEES AI",
    layout="centered"
)

st.title("🪙 GOLDBEES AI Next Day Prediction")
st.write(
    "This model predicts the **expected percentage variation** for the next trading day "
    "using technical indicators and macro & geopolitical news sentiment."
)

if st.button("Predict Next Trading Day"):
    variation_pct, prob, sentiment, current_price = predict_next_day()

    # --------------------------
    # Core Metrics
    # --------------------------
    st.metric(
        "Expected Variation (%)",
        f"{variation_pct:+.2f}%"
    )

    st.metric(
        "Direction",
        "UP 📈" if prob > 0.5 else "DOWN 📉"
    )

    st.metric(
        "Confidence",
        f"{prob * 100:.1f}%"
    )

    # --------------------------
    # Optional: Estimated Price
    # --------------------------
    estimated_price = current_price * (1 + variation_pct / 100)

    st.metric(
        "Estimated Next Price (₹)",
        f"{estimated_price:.2f}"
    )

    # --------------------------
    # Sentiment Interpretation
    # --------------------------
    st.subheader("📰 Macro News Sentiment")

    if sentiment > 0.2:
        st.success(f"Strong Positive Sentiment ({sentiment:.2f}) — Risk-off / Gold Bullish")
    elif sentiment < -0.2:
        st.error(f"Strong Negative Sentiment ({sentiment:.2f}) — Risk-on / Gold Bearish")
    else:
        st.info(f"Neutral / Mixed Sentiment ({sentiment:.2f})")
