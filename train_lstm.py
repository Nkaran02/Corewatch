# train_lstm.py — train LSTM model for CoreWatch
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import os

CSV_PATH = "system_metrics.csv"
MODEL_FILE = "lstm_corewatch.h5"
SCALER_FILE = "scaler_corewatch.pkl"
SEQ_LEN = 10  # sequence length (must match app.py)

# ---------------- Load and preprocess ----------------
print(f"📂 Loading data from {CSV_PATH} ...")
df = pd.read_csv(CSV_PATH)

if not {'cpu_usage', 'gpu_usage'}.issubset(df.columns):
    raise ValueError("CSV must contain cpu_usage and gpu_usage columns!")

# Drop NaNs and reset index
df = df.dropna().reset_index(drop=True)

data = df[['cpu_usage', 'gpu_usage']].values.astype(np.float32)

# Scale 0-1 for LSTM
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# ---------------- Create sequences ----------------
X, y = [], []
for i in range(len(data_scaled) - SEQ_LEN):
    X.append(data_scaled[i:i+SEQ_LEN])
    y.append(data_scaled[i+SEQ_LEN])  # predict next CPU & GPU usage

X = np.array(X)
y = np.array(y)
print(f"✅ Data shape: X={X.shape}, y={y.shape}")

# ---------------- Split train/test ----------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ---------------- Define LSTM model ----------------
model = Sequential([
    LSTM(64, activation='tanh', return_sequences=True, input_shape=(SEQ_LEN, 2)),
    Dropout(0.2),
    LSTM(32, activation='tanh'),
    Dense(2)  # predict CPU and GPU
])

model.compile(optimizer='adam', loss='mse')

# ---------------- Train ----------------
print("🚀 Training model (this may take 1–2 minutes)...")
history = model.fit(X_train, y_train, epochs=20, batch_size=16,
                    validation_data=(X_test, y_test), verbose=1)

# ---------------- Save model & scaler ----------------
model.save(MODEL_FILE)
joblib.dump(scaler, SCALER_FILE)
print(f"✅ Model saved as {MODEL_FILE}")
print(f"✅ Scaler saved as {SCALER_FILE}")

# ---------------- Optional: Evaluate ----------------
loss = model.evaluate(X_test, y_test)
print(f"📉 Final test loss: {loss:.6f}")

# ---------------- Optional: Plot ----------------
try:
    import matplotlib.pyplot as plt
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='val')
    plt.legend()
    plt.title('Training vs Validation Loss')
    plt.show()
except Exception as e:
    print("Plot skipped:", e)
