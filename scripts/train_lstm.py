"""
scripts/train_lstm.py

Train an LSTM to predict short-term CPU/GPU usage from historical CSV.
Updated to support multi-step prediction (10 seconds ahead by default)

CSV format expected: timestamp, value
"""

import os
import argparse
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib

def load_data(csv_path):
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    df = df.sort_values('timestamp')
    # Use only the value column
    return df['value'].values.reshape(-1, 1), df['timestamp'].values

def create_sequences(values, window_size, steps_ahead=5):
    """
    Create sequences for multi-step prediction training.
    
    Args:
        values: input data array
        window_size: number of lookback steps (e.g., 30 = 60 seconds with 2s sampling)
        steps_ahead: how many steps into future to predict (e.g., 5 = 10 seconds with 2s sampling)
    
    Returns:
        X: input sequences of shape (samples, window_size, 1)
        y: target values (steps_ahead steps in the future)
    """
    X, y = [], []
    for i in range(len(values) - window_size - steps_ahead + 1):
        X.append(values[i:i+window_size])
        # Predict the value steps_ahead steps into the future
        y.append(values[i+window_size+steps_ahead-1])
    return np.array(X), np.array(y)

def build_model(window_size, dropout=0.2):
    model = Sequential()
    model.add(LSTM(64, input_shape=(window_size, 1), return_sequences=True))
    model.add(Dropout(dropout))
    model.add(LSTM(32, return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='linear'))
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def main(args):
    os.makedirs('models', exist_ok=True)

    values, timestamps = load_data(args.csv)
    if len(values) < args.window_size + args.steps_ahead + 2:
        raise SystemExit(f"Not enough data to train. Need at least {args.window_size + args.steps_ahead + 2} samples, got {len(values)}")

    scaler = MinMaxScaler(feature_range=(0, 1))
    values_scaled = scaler.fit_transform(values)

    X, y = create_sequences(values_scaled, args.window_size, steps_ahead=args.steps_ahead)
    
    if len(X) < 10:
        raise SystemExit(f"Not enough sequences created ({len(X)}). Try collecting more data or reducing window_size.")
    
    # shuffle split
    split_idx = int(len(X) * (1 - args.val_split))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    # reshape for LSTM: (samples, window_size, 1)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))
    
    model = build_model(args.window_size, dropout=args.dropout)

    checkpoint_path = os.path.join('models', 'lstm_cpu_best.h5')
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
        ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True)
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Save final model and scaler
    model.save('lstm_corewatch.h5')  # Save to root directory for CoreWatch
    joblib.dump(scaler, 'scaler_corewatch.pkl')  # Save scaler with proper name

    print("Training complete.")
    print(f"Model saved to lstm_corewatch.h5")
    print(f"Scaler saved to scaler_corewatch.pkl")
    print(f"Configuration: window_size={args.window_size}, steps_ahead={args.steps_ahead}")
    print(f"Prediction horizon: {args.steps_ahead * 2} seconds into the future")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train LSTM for CPU/GPU prediction")
    parser.add_argument('--csv', default='data/cpu_history.csv', help='Path to cpu history CSV')
    parser.add_argument('--window_size', type=int, default=30, help='Lookback window (e.g., 30 = 60 seconds with 2s sampling)')
    parser.add_argument('--steps_ahead', type=int, default=5, help='Steps ahead to predict (e.g., 5 = 10 seconds with 2s sampling)')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--dropout', type=float, default=0.2)
    args = parser.parse_args()
    main(args)
