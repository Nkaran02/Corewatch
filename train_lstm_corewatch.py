import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
import joblib

# ---------------- Parameters ----------------
SEQ_LEN = 30       # match app.py
FEATURES = 2       # CPU + GPU
MODEL_FILE = "lstm_corewatch.h5"
SCALER_FILE = "scaler_corewatch.pkl"

# ---------------- Load your dataset ----------------
# CSV with columns: timestamp, cpu_percent, gpu_percent
data = pd.read_csv("system_metrics.csv")

# Normalize and select relevant columns
values = data[['cpu_percent', 'gpu_percent']].values.astype('float32')

# ---------------- Scaling ----------------
scaler = MinMaxScaler()
scaled_values = scaler.fit_transform(values)
joblib.dump(scaler, SCALER_FILE)
print("✅ Scaler saved:", SCALER_FILE)

# ---------------- Sequence building ----------------
X, y = [], []
for i in range(len(scaled_values) - SEQ_LEN):
    X.append(scaled_values[i:i+SEQ_LEN])   # (SEQ_LEN, 2)
    y.append(scaled_values[i+SEQ_LEN])     # predict next step (2 features)
X, y = np.array(X), np.array(y)
print("Training data shape:", X.shape, y.shape)

# ---------------- Train/Test split ----------------
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

# ---------------- LSTM model ----------------
model = Sequential([
    LSTM(128, input_shape=(SEQ_LEN, FEATURES), return_sequences=True),
    Dropout(0.2),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(FEATURES)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

callbacks = [
    EarlyStopping(patience=8, restore_best_weights=True),
    ModelCheckpoint(MODEL_FILE, save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    shuffle=False,
    callbacks=callbacks,
    verbose=1
)

model.save(MODEL_FILE)
print("✅ Model saved:", MODEL_FILE)
