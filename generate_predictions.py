#!/usr/bin/env python3
"""
generate_predictions.py

Generates predictions for 10 seconds into the future using trained LSTM + scaler or fallback.
"""

import argparse
import os
from datetime import datetime, timedelta
import warnings

import numpy as np
import pandas as pd

try:
    from tensorflow.keras.models import load_model
except Exception:
    load_model = None

try:
    import joblib
except Exception:
    joblib = None

from sklearn.preprocessing import MinMaxScaler

DEFAULT_MODEL = "lstm_corewatch.h5"
DEFAULT_SCALER = "scaler_corewatch.pkl"
SEQ_LEN = 30  # 60 seconds of history (30 samples × 2 seconds)
PREDICTION_STEPS = 5  # 5 steps = 10 seconds ahead

def find_columns(df):
    """Return (ts_col, cpu_col, gpu_col) by trying common names."""
    ts_candidates = ['timestamp', 'time', 'datetime']
    cpu_candidates = ['cpu', 'cpu_usage', 'cpu_percent']
    gpu_candidates = ['gpu', 'gpu_usage', 'gpu_percent']

    ts = None
    for c in ts_candidates:
        if c in df.columns:
            ts = c
            break
    if ts is None:
        ts = df.columns[0]

    cpu = next((c for c in cpu_candidates if c in df.columns), None)
    gpu = next((c for c in gpu_candidates if c in df.columns), None)
    return ts, cpu, gpu

def safe_to_float_list(series):
    out = []
    for v in series:
        try:
            out.append(float(v))
        except Exception:
            out.append(0.0)
    return out

def fallback_predict_series(vals, steps_ahead=PREDICTION_STEPS):
    """
    Simple predictor with multi-step (10-second) support.
    """
    if not vals:
        return 0.0
    if len(vals) == 1:
        return float(vals[-1])
    n = len(vals)
    start = max(0, n - 10)
    diffs = [float(vals[i+1]) - float(vals[i]) for i in range(start, n-1)]
    avg_delta = float(np.mean(diffs)) if diffs else 0.0
    pred = float(vals[-1]) + (avg_delta * steps_ahead)
    pred = max(0.0, min(100.0, pred))
    return pred

def pad_left(seq, length):
    if len(seq) >= length:
        return list(seq[-length:])
    if not seq:
        return [0.0]*length
    return [seq[0]] * (length - len(seq)) + list(seq)

class Predictor:
    def __init__(self, seq_len=SEQ_LEN, model_path=None, scaler_path=None):
        self.seq_len = seq_len
        self.model = None
        self.scaler = None

        if model_path is None:
            model_path = DEFAULT_MODEL
        if os.path.exists(model_path):
            try:
                if load_model:
                    self.model = load_model(model_path, compile=False)
                    print(f"[INFO] Loaded model from {model_path}")
            except Exception as e:
                print(f"[WARN] Could not load model: {e}")
                self.model = None
        else:
            print(f"[WARN] Model file not found: {model_path}. Will use fallback.")

        if scaler_path is None:
            scaler_path = DEFAULT_SCALER
        if os.path.exists(scaler_path):
            try:
                if joblib:
                    self.scaler = joblib.load(scaler_path)
                    print(f"[INFO] Loaded scaler from {scaler_path}")
            except Exception as e:
                print(f"[WARN] Could not load scaler: {e}")
                self.scaler = None
        else:
            print(f"[WARN] Scaler file not found: {scaler_path}. Will use fallback.")

    def predict_once(self, cpu_seq, gpu_seq):
        """
        Predict next CPU/GPU values 10 seconds ahead.
        """
        if self.model is None or self.scaler is None:
            cpu_p = fallback_predict_series(cpu_seq, steps_ahead=PREDICTION_STEPS)
            gpu_p = fallback_predict_series(gpu_seq, steps_ahead=PREDICTION_STEPS)
            return cpu_p, gpu_p

        xs = pad_left(cpu_seq, self.seq_len)
        ys = pad_left(gpu_seq, self.seq_len)
        arr = np.stack([xs, ys], axis=1).astype(np.float32)

        try:
            scaled = self.scaler.transform(arr)
            X = np.expand_dims(scaled, axis=0)
            p_scaled = self.model.predict(X, verbose=0)
            inv = self.scaler.inverse_transform(p_scaled)
            cpu_p = float(inv[0, 0])
            gpu_p = float(inv[0, 1])
            cpu_p = max(0.0, min(100.0, cpu_p))
            gpu_p = max(0.0, min(100.0, gpu_p))
            return cpu_p, gpu_p
        except Exception as e:
            print(f"[WARN] Prediction failed: {e}. Using fallback.")
            cpu_p = fallback_predict_series(cpu_seq, steps_ahead=PREDICTION_STEPS)
            gpu_p = fallback_predict_series(gpu_seq, steps_ahead=PREDICTION_STEPS)
            return cpu_p, gpu_p

def main(args):
    df_in = pd.read_csv(args.input)
    ts_col, cpu_col, gpu_col = find_columns(df_in)

    if cpu_col is None:
        print("[ERROR] No CPU column found in input CSV")
        return

    predictor = Predictor(seq_len=SEQ_LEN, model_path=args.model, scaler_path=args.scaler)

    cpu_hist = safe_to_float_list(df_in[cpu_col]) if cpu_col else []
    gpu_hist = safe_to_float_list(df_in[gpu_col]) if gpu_col else []

    predictions = []
    last_ts = None
    if ts_col:
        try:
            last_ts = pd.to_datetime(df_in[ts_col].iloc[-1])
        except Exception:
            last_ts = None

    for i in range(args.num_steps):
        cpu_pred, gpu_pred = predictor.predict_once(cpu_hist[-SEQ_LEN:], gpu_hist[-SEQ_LEN:])
        
        if last_ts:
            ts_pred = last_ts + timedelta(seconds=args.step_interval * (i + 1))
        else:
            ts_pred = None

        pred_row = {'timestamp': ts_pred if ts_pred else None, 'cpu': cpu_pred, 'gpu': gpu_pred}
        predictions.append(pred_row)

        cpu_hist.append(cpu_pred)
        gpu_hist.append(gpu_pred)

    df_pred = pd.DataFrame(predictions)

    if args.output:
        df_pred.to_csv(args.output, index=False)
        print(f"[OK] Predictions written to {args.output}")

    if args.append:
        df_combined = pd.concat([df_in, df_pred], ignore_index=True)
        df_combined.to_csv(args.input, index=False)
        print(f"[OK] Predictions appended to {args.input}")

    print(f"[INFO] Generated {args.num_steps} predictions ({args.num_steps * args.step_interval} seconds ahead)")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate future CPU/GPU predictions")
    parser.add_argument('-i', '--input', default='data/cpu_history.csv', help='Input CSV file')
    parser.add_argument('-o', '--output', default=None, help='Output CSV file (optional)')
    parser.add_argument('-n', '--num_steps', type=int, default=50, help='Number of prediction steps')
    parser.add_argument('-t', '--step_interval', type=int, default=2, help='Seconds per step')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Path to LSTM model')
    parser.add_argument('--scaler', default=DEFAULT_SCALER, help='Path to scaler')
    parser.add_argument('--append', action='store_true', help='Append predictions to input CSV')
    args = parser.parse_args()
    main(args)
