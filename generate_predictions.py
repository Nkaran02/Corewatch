#!/usr/bin/env python3
"""
generate_predictions.py

Generates prediction CSV using either a trained LSTM + scaler or a fallback predictor.

New: add `--append` flag to append predicted rows to the original input CSV
(using the same timestamp/cpu/gpu column names).

Usage examples:
  # produce 50 future steps (2s apart) -> separate file
  python generate_predictions.py -i system_metrics.csv -o predictions.csv -n 50 -t 2

  # produce 10 steps and append them to the input CSV (in-place)
  python generate_predictions.py -i system_metrics.csv -n 10 -t 2 --append

  # produce 10 steps, append to input but also write separate file
  python generate_predictions.py -i system_metrics.csv -o predictions.csv -n 10 -t 2 --append
"""

import argparse
import os
from datetime import datetime, timedelta
import warnings

import numpy as np
import pandas as pd

# Optional ML imports
try:
    from tensorflow.keras.models import load_model
except Exception:
    load_model = None

try:
    import joblib
except Exception:
    joblib = None

from sklearn.preprocessing import MinMaxScaler

# --------- Config defaults ----------
DEFAULT_MODEL = "lstm_corewatch.h5"
DEFAULT_SCALER = "scaler_corewatch.pkl"
SEQ_LEN = 10

# --------- Helpers ----------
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

def fallback_predict_series(vals):
    """Simple short-term predictor used when no ML model exists."""
    if not vals:
        return 0.0
    if len(vals) == 1:
        return float(vals[-1])
    n = len(vals)
    start = max(0, n - 6)
    diffs = [float(vals[i+1]) - float(vals[i]) for i in range(start, n-1)]
    avg_delta = float(np.mean(diffs)) if diffs else 0.0
    pred = float(vals[-1]) + avg_delta
    pred = max(0.0, min(100.0, pred))
    return pred

def pad_left(seq, length):
    if len(seq) >= length:
        return list(seq[-length:])
    if not seq:
        return [0.0]*length
    return [seq[0]] * (length - len(seq)) + list(seq)

# --------- Prediction engine ----------
class Predictor:
    def __init__(self, seq_len=SEQ_LEN, model_path=None, scaler_path=None):
        self.seq_len = seq_len
        self.model = None
        self.scaler = None
        self.scaler_min = None
        self.scaler_max = None

        if model_path and load_model and os.path.exists(model_path):
            try:
                self.model = load_model(model_path, compile=False)
                print(f"Loaded LSTM model from {model_path}")
            except Exception as e:
                print("Failed to load model:", e)
                self.model = None
        if scaler_path and joblib and os.path.exists(scaler_path):
            try:
                self.scaler = joblib.load(scaler_path)
                print(f"Loaded scaler from {scaler_path}")
            except Exception as e:
                print("Failed to load scaler joblib:", e)
                self.scaler = None

        # fallback min/max arrays if present (optional)
        min_path = "scaler_min.npy"
        max_path = "scaler_max.npy"
        if self.scaler is None and os.path.exists(min_path) and os.path.exists(max_path):
            try:
                self.scaler_min = np.load(min_path)
                self.scaler_max = np.load(max_path)
                self.scaler_max = np.where(self.scaler_max == self.scaler_min, self.scaler_min + 1e-6, self.scaler_max)
                print("Loaded scaler min/max fallback arrays.")
            except Exception as e:
                print("Failed to load scaler min/max:", e)
                self.scaler_min = None
                self.scaler_max = None

    def predict_once(self, cpu_seq, gpu_seq):
        """cpu_seq and gpu_seq are lists (most recent last). Return (cpu_pred, gpu_pred)."""
        try:
            cpu_seq = [float(x) for x in cpu_seq]
            gpu_seq = [float(x) for x in gpu_seq]
        except:
            cpu_seq = safe_to_float_list(cpu_seq)
            gpu_seq = safe_to_float_list(gpu_seq)

        if self.model is None:
            return fallback_predict_series(cpu_seq), fallback_predict_series(gpu_seq)

        xs = pad_left(cpu_seq, self.seq_len)
        ys = pad_left(gpu_seq, self.seq_len)
        arr = np.stack([xs, ys], axis=1).astype(np.float32)

        if self.scaler is not None:
            try:
                scaled = self.scaler.transform(arr)
                X = np.expand_dims(scaled, axis=0)
                p_scaled = self.model.predict(X, verbose=0)
                inv = self.scaler.inverse_transform(p_scaled)
                return float(inv[0,0]), float(inv[0,1])
            except Exception as e:
                warnings.warn(f"Model+scaler predict failed: {e}")

        if self.scaler_min is not None and self.scaler_max is not None:
            try:
                denom = (self.scaler_max - self.scaler_min)
                denom = np.where(denom == 0, denom + 1e-6, denom)
                scaled = (arr - self.scaler_min) / denom
                X = np.expand_dims(scaled, axis=0)
                p_scaled = self.model.predict(X, verbose=0)
                pred = p_scaled[0] * denom + self.scaler_min
                return float(pred[0]), float(pred[1])
            except Exception as e:
                warnings.warn(f"Model+minmax fallback predict failed: {e}")

        try:
            local_scaler = MinMaxScaler()
            scaled = local_scaler.fit_transform(arr)
            X = np.expand_dims(scaled, axis=0)
            p_scaled = self.model.predict(X, verbose=0)
            inv = local_scaler.inverse_transform(p_scaled)
            return float(inv[0,0]), float(inv[0,1])
        except Exception as e:
            warnings.warn(f"Local-scaler model predict failed: {e}")
            return fallback_predict_series(cpu_seq), fallback_predict_series(gpu_seq)

# --------- CLI & main ----------
def main():
    parser = argparse.ArgumentParser(description="Generate prediction CSV using model or fallback.")
    parser.add_argument("--input", "-i", required=True, help="Input CSV file with historical data")
    parser.add_argument("--output", "-o", default="predictions.csv", help="Output CSV path (ignored if --append and --no-output)")
    parser.add_argument("--steps", "-n", type=int, default=10, help="Number of future steps to generate")
    parser.add_argument("--interval", "-t", type=float, default=2.0, help="Seconds between predicted timestamps")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Path to keras model (optional)")
    parser.add_argument("--scaler", default=DEFAULT_SCALER, help="Path to joblib scaler (optional)")
    parser.add_argument("--append", action="store_true", help="Append predicted rows to the input CSV (in-place)")
    parser.add_argument("--no-output", action="store_true", help="When --append is used, skip writing separate output file")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print("Input file not found:", args.input)
        return

    df = pd.read_csv(args.input)
    ts_col, cpu_col, gpu_col = find_columns(df)

    if cpu_col is None:
        print("Could not find CPU column. Make sure CSV has one of: cpu, cpu_usage, cpu_percent")
        return
    if gpu_col is None:
        print("Could not find GPU column. Make sure CSV has one of: gpu, gpu_usage, gpu_percent")
        return

    # parse timestamps if possible
    try:
        df[ts_col] = pd.to_datetime(df[ts_col])
    except Exception:
        df[ts_col] = pd.date_range(end=datetime.now(), periods=len(df), freq=f"{int(args.interval)}S")

    cpu_hist = safe_to_float_list(df[cpu_col].tolist())
    gpu_hist = safe_to_float_list(df[gpu_col].tolist())
    last_ts = pd.to_datetime(df[ts_col].iloc[-1])

    predictor = Predictor(seq_len=SEQ_LEN, model_path=args.model, scaler_path=args.scaler)
    method = "model" if predictor.model is not None else "fallback"

    out_rows = []
    for step in range(args.steps):
        cpu_pred, gpu_pred = predictor.predict_once(cpu_hist[-SEQ_LEN:], gpu_hist[-SEQ_LEN:])
        if cpu_pred is None:
            cpu_pred = 0.0
        if gpu_pred is None:
            gpu_pred = 0.0
        next_ts = last_ts + timedelta(seconds=args.interval * (step + 1))
        out_rows.append({
            'timestamp': next_ts,
            'cpu_predicted': float(cpu_pred),
            'gpu_predicted': float(gpu_pred),
            'method': method
        })
        cpu_hist.append(float(cpu_pred))
        gpu_hist.append(float(gpu_pred))

    out_df = pd.DataFrame(out_rows)

    # ------------- APPEND MODE -------------
    if args.append:
        # We'll append rows to the original input CSV using the same column names for timestamp/cpu/gpu
        append_rows = []
        for r in out_rows:
            append_rows.append({
                ts_col: r['timestamp'].isoformat(),
                cpu_col: r['cpu_predicted'],
                gpu_col: r['gpu_predicted']
            })
        append_df = pd.DataFrame(append_rows)

        # Write with no header and mode='a'
        append_df.to_csv(args.input, mode='a', index=False, header=False)
        print(f"Appended {len(append_df)} predicted rows to {args.input} (columns: {ts_col}, {cpu_col}, {gpu_col})")

    # ------------- OUTPUT FILE MODE -------------
    if not (args.append and args.no_output):
        # default CSV uses ISO timestamps and prediction columns plus method
        save_path = args.output
        out_df_to_save = out_df.copy()
        out_df_to_save['timestamp'] = out_df_to_save['timestamp'].astype(str)
        out_df_to_save.to_csv(save_path, index=False)
        print(f"Wrote {len(out_df_to_save)} predictions to {save_path}  (method={method})")

if __name__ == "__main__":
    main()
