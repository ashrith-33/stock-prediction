
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import LSTM, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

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

print("Downloading data...")
df = yf.download(TICKER, period="3y")

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# ------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------
df["Return"] = df["Close"].pct_change()

df["MA10"] = df["Close"].rolling(10).mean()
df["MA20"] = df["Close"].rolling(20).mean()
df["Volatility"] = df["Return"].rolling(10).std()

# 🎯 TARGET: next-day percentage variation
df["Next_Return"] = df["Return"].shift(-1)

# Direction label
df["Direction"] = (df["Next_Return"] > 0).astype(int)

# Neutral sentiment during training
df["Sentiment"] = 0.0

df.dropna(inplace=True)

# ------------------------------
# 3. DATA PREP
# ------------------------------
X = df[FEATURES]
y_return = df["Next_Return"]
y_dir = df["Direction"]

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------------
# 4. CREATE SEQUENCES
# ------------------------------
def create_sequences(X, y_return, y_dir, window):
    Xs, yr, yd = [], [], []
    for i in range(window, len(X)):
        Xs.append(X[i-window:i])
        yr.append(y_return.iloc[i])
        yd.append(y_dir.iloc[i])
    return np.array(Xs), np.array(yr), np.array(yd)

X_seq, y_return_seq, y_dir_seq = create_sequences(
    X_scaled, y_return, y_dir, WINDOW
)

# ------------------------------
# 5. MODEL
# ------------------------------
inputs = Input(shape=(X_seq.shape[1], X_seq.shape[2]))
x = LSTM(64)(inputs)

return_out = Dense(1, name="return")(x)
dir_out = Dense(1, activation="sigmoid", name="direction")(x)

model = Model(inputs, [return_out, dir_out])

model.compile(
    optimizer="adam",
    loss={
        "return": "mse",
        "direction": "binary_crossentropy"
    }
)

model.summary()


model.fit(
    X_seq,
    {"return": y_return_seq, "direction": y_dir_seq},
    epochs=25,
    batch_size=32,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)],
    verbose=1
)

model.save("goldbees_lstm.keras")
print("✅ Model saved (return-based)")
