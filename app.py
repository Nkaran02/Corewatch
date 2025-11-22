# app.py (FULLY UPDATED) — CoreWatch Flask Backend with Complete Fixes
import psutil
from flask import Flask, render_template, jsonify, request
from flask_socketio import SocketIO, emit
import time
import threading
from datetime import datetime
import platform
import subprocess
import requests
import json
import os
import signal
import traceback
import shutil
import csv
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'system_monitor_secret'
socketio = SocketIO(app, cors_allowed_origins="*", logger=False, engineio_logger=False)

# ---------------- In-memory histories ----------------
cpu_history = []
memory_history = []
disk_history = []
network_history = []
gpu_history = []
temperature_history = []
battery_history = []

# Alert thresholds
ALERT_THRESHOLDS = {
    'cpu_threshold': 95,
    'gpu_threshold': 95,
    'battery_threshold': 10,
    'temperature_threshold': 40
}

_threshold_lock = threading.Lock()
_persistent_thresholds = ALERT_THRESHOLDS.copy()

active_alerts = []
alert_history = []  # Added persistent alert history (in-memory, no DB needed)
MAX_ALERT_HISTORY = 100

latest_system_state = {}
monitoring_running = True

# CSV data buffer for export
csv_data_buffer = []
CSV_BUFFER_MAX = 500  # Added CSV buffer management

# ---------------- LSTM / scaler config ----------------
MODEL_FILE = "lstm_corewatch.h5"      # place your trained model here
SCALER_FILE = "scaler_corewatch.pkl"  # place your fitted scaler here (joblib)
SEQ_LEN = 30                          # sequence length: 30 samples × 2 seconds = 60 seconds of history
PREDICTION_STEPS_AHEAD = 5            # Predict 5 steps ahead = 10 seconds into future

try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception:
    load_model = None
    TF_AVAILABLE = False

try:
    import joblib
except Exception:
    joblib = None

import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Predictor objects
_model = None
_scaler = None

def try_load_model_and_scaler():
    """Attempt to load the Keras model and a joblib scaler — fail gracefully."""
    global _model, _scaler
    _model = None
    _scaler = None

    if TF_AVAILABLE and os.path.exists(MODEL_FILE):
        try:
            _model = load_model(MODEL_FILE, compile=False)
            app.logger.info("✅ LSTM model loaded: %s", MODEL_FILE)
        except Exception as e:
            _model = None
            app.logger.warning("Failed to load LSTM model (%s): %s", MODEL_FILE, e)
    else:
        if not TF_AVAILABLE:
            app.logger.info("TensorFlow not installed — LSTM disabled.")
        else:
            app.logger.info("No LSTM model file found at %s — using fallback predictor.", MODEL_FILE)

    if joblib and os.path.exists(SCALER_FILE):
        try:
            _scaler = joblib.load(SCALER_FILE)
            app.logger.info("✅ Scaler loaded: %s", SCALER_FILE)
        except Exception as e:
            _scaler = None
            app.logger.warning("Failed to load scaler (%s): %s", SCALER_FILE, e)
    else:
        if not joblib:
            app.logger.info("joblib not available; scaler disabled.")
        else:
            app.logger.info("No scaler file found at %s — will attempt local scaling/fallback.", SCALER_FILE)

# Try load at startup
try_load_model_and_scaler()

# ---------------- small helper predictors ----------------
# Improved trend estimator with None handling.
def fallback_predict_series(vals, steps_ahead=PREDICTION_STEPS_AHEAD):
    """Improved trend estimator with multi-step prediction support."""
    if not vals:
        return 0.0
    try:
        vals = [float(v) if v is not None else 0.0 for v in vals]
    except:
        vals = [0.0]
    if len(vals) == 1:
        return float(vals[-1])
    last = vals[-6:] if len(vals) >= 6 else vals
    diffs = [last[i+1] - last[i] for i in range(len(last)-1)] if len(last) > 1 else [0.0]
    avg_delta = float(np.mean(diffs)) if diffs else 0.0
    pred = float(vals[-1]) + (avg_delta * steps_ahead)
    return max(0.0, min(100.0, pred))

def predict_once(cpu_seq, gpu_seq):
    """
    Fixed prediction to handle None values and ensure valid output for 10-second horizon
    Input sequences ordered [oldest ... newest].
    Returns (cpu_pred, gpu_pred) floats. Uses model+scaler if available otherwise fallback.
    """
    try:
        cpu_seq = [float(x) if x is not None else 0.0 for x in cpu_seq]
        gpu_seq = [float(x) if x is not None else 0.0 for x in gpu_seq]
    except:
        cpu_seq = [0.0 if x is None else float(x) for x in cpu_seq]
        gpu_seq = [0.0 if x is None else float(x) for x in gpu_seq]

    def pad_left(arr, L):
        if len(arr) >= L:
            return arr[-L:]
        if not arr:
            return [0.0] * L
        return [arr[0]] * (L - len(arr)) + list(arr)

    # if model/scaler missing -> simple fallback
    if _model is None or _scaler is None:
        cpu_p = fallback_predict_series(cpu_seq, steps_ahead=PREDICTION_STEPS_AHEAD)
        gpu_p = fallback_predict_series(gpu_seq, steps_ahead=PREDICTION_STEPS_AHEAD)
        return float(cpu_p), float(gpu_p)

    # build input arr shape (SEQ_LEN, 2)
    xs = pad_left(cpu_seq, SEQ_LEN)
    ys = pad_left(gpu_seq, SEQ_LEN)
    arr = np.stack([xs, ys], axis=1).astype(np.float32)  # (SEQ_LEN,2)

    # try model+scaler flow
    try:
        scaled = _scaler.transform(arr)           # shape (SEQ_LEN,2)
        X = np.expand_dims(scaled, axis=0)        # (1, SEQ_LEN, 2)
        p_scaled = _model.predict(X, verbose=0)   # model outputs shape (1, 2) (expected)
        inv = _scaler.inverse_transform(p_scaled) # (1,2)
        cpu_p = float(inv[0, 0])
        gpu_p = float(inv[0, 1])
        # clamp to sensible range
        cpu_p = max(0.0, min(100.0, cpu_p))
        gpu_p = max(0.0, min(100.0, gpu_p))
        return cpu_p, gpu_p
    except Exception as e:
        app.logger.warning("Model prediction failed, falling back: %s", e)
        # fallback to simple predictors for each series
        cpu_p = fallback_predict_series(cpu_seq, steps_ahead=PREDICTION_STEPS_AHEAD)
        gpu_p = fallback_predict_series(gpu_seq, steps_ahead=PREDICTION_STEPS_AHEAD)
        return float(cpu_p), float(gpu_p)

# ---------------- existing helpers (unchanged behavior) ----------------
def get_gpu_info():
    """Get GPU information using nvidia-smi if available"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3
        )
        if result.returncode == 0 and result.stdout.strip():
            lines = result.stdout.strip().split('\n')
            gpus = []
            for i, line in enumerate(lines):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 4:
                    try:
                        usage = float(parts[0])
                        temp = float(parts[3])
                        mem_used = float(parts[1])
                        mem_total = float(parts[2])
                        gpus.append({'id': i, 'utilization': usage, 'temperature': temp,
                                     'memory_used': mem_used, 'memory_total': mem_total})
                    except:
                        continue
            return gpus
    except Exception:
        pass
    return []

def get_system_info():
    """Collect all system stats — Added comprehensive temperature extraction"""
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_count = psutil.cpu_count()
    cpu_freq = psutil.cpu_freq()

    # top processes snapshot
    num_cores = psutil.cpu_count(logical=True)
    processes = []
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            cpu_usage = proc.cpu_percent(interval=None) / num_cores
            processes.append({
                'pid': proc.info['pid'],
                'name': proc.info['name'] or "Unknown",
                'cpu_percent': round(cpu_usage, 2)
            })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    processes = sorted(processes, key=lambda p: p['cpu_percent'], reverse=True)[:10]

    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk_usage = psutil.disk_usage(os.path.abspath(os.sep))
    disk_io = psutil.disk_io_counters()
    network_io = psutil.net_io_counters()

    temperatures = {}
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for name, entries in temps.items():
                temp_list = []
                for i, entry in enumerate(entries):
                    temp_list.append({
                        'label': entry.label or f'{name}_{i}',
                        'current': float(entry.current) if entry.current is not None else 0.0,
                        'high': float(entry.high) if entry.high is not None else None,
                        'critical': float(entry.critical) if entry.critical is not None else None
                    })
                temperatures[name] = temp_list
    except Exception as e:
        app.logger.debug(f"Temperature sensor error: {e}")
        temperatures = {}

    battery = None
    try:
        b = psutil.sensors_battery()
        if b:
            battery = {
                'percent': b.percent,
                'power_plugged': b.power_plugged,
                'secsleft': None if b.secsleft == psutil.POWER_TIME_UNLIMITED else b.secsleft
            }
    except Exception:
        pass

    gpu_info = get_gpu_info()

    global csv_data_buffer
    csv_row = {
        'timestamp': datetime.now().isoformat(),
        'cpu_percent': cpu_percent,
        'memory_percent': memory.percent,
        'disk_percent': (disk_usage.used / disk_usage.total) * 100 if disk_usage.total else 0,
        'gpu_utilization': (gpu_info[0]['utilization'] if gpu_info else 0),
        'gpu_temperature': (gpu_info[0]['temperature'] if gpu_info else 0)
    }
    csv_data_buffer.append(csv_row)
    if len(csv_data_buffer) > CSV_BUFFER_MAX:
        csv_data_buffer.pop(0)

    return {
        'timestamp': datetime.now().isoformat(),
        'cpu': {
            'percent': cpu_percent,
            'count': cpu_count,
            'frequency': cpu_freq._asdict() if cpu_freq else None,
            'per_cpu': psutil.cpu_percent(percpu=True),
            'top_processes': processes
        },
        'memory': {
            'total': memory.total,
            'available': memory.available,
            'percent': memory.percent,
            'used': memory.used,
            'free': memory.free
        },
        'swap': swap._asdict(),
        'disk': {
            'total': disk_usage.total,
            'used': disk_usage.used,
            'free': disk_usage.free,
            'percent': (disk_usage.used / disk_usage.total) * 100 if disk_usage.total else 0,
            'io': disk_io._asdict() if disk_io else None
        },
        'network': {'io': network_io._asdict() if network_io else None},
        'temperatures': temperatures,
        'battery': battery,
        'gpu': gpu_info,
        'system': {
            'platform': platform.platform(),
            'processor': platform.processor(),
            'architecture': platform.architecture(),
            'boot_time': psutil.boot_time()
        }
    }

# ---------------- alerts (unchanged) ----------------
def check_alerts(system_info):
    global active_alerts, alert_history
    current_alerts = []
    
    with _threshold_lock:
        thresholds = _persistent_thresholds.copy()

    try:
        if system_info['cpu']['percent'] > thresholds['cpu_threshold']:
            current_alerts.append({
                'type': 'cpu',
                'message': f"High CPU Usage: {system_info['cpu']['percent']:.1f}%",
                'severity': 'critical',
                'timestamp': datetime.now().isoformat()
            })
    except Exception:
        pass

    for gpu in system_info.get('gpu', []):
        try:
            if gpu.get('utilization', 0) > thresholds['gpu_threshold']:
                current_alerts.append({
                    'type': 'gpu',
                    'message': f"High GPU Usage: GPU {gpu.get('id')} at {gpu.get('utilization'):.1f}%",
                    'severity': 'critical',
                    'timestamp': datetime.now().isoformat()
                })
        except Exception:
            continue

    try:
        if system_info.get('battery') and system_info['battery'].get('percent', 100) < thresholds['battery_threshold']:
            current_alerts.append({
                'type': 'battery',
                'message': f"Low Battery: {system_info['battery']['percent']:.1f}%",
                'severity': 'warning',
                'timestamp': datetime.now().isoformat()
            })
    except Exception:
        pass

    for sensor_name, sensors in system_info.get('temperatures', {}).items():
        for sensor in sensors:
            try:
                if sensor.get('current', 0) > thresholds['temperature_threshold']:
                    current_alerts.append({
                        'type': 'temperature',
                        'message': f"High Temperature: {sensor.get('label')} at {sensor.get('current'):.1f}°C",
                        'severity': 'warning',
                        'timestamp': datetime.now().isoformat()
                    })
            except Exception:
                continue

    active_alerts = current_alerts
    
    for alert in current_alerts:
        alert_key = f"{alert['type']}_{alert['timestamp']}"
        if not any(h.get('key') == alert_key for h in alert_history):
            alert_history.insert(0, {**alert, 'key': alert_key})
    
    # Keep history size manageable
    if len(alert_history) > MAX_ALERT_HISTORY:
        alert_history = alert_history[:MAX_ALERT_HISTORY]
    
    return current_alerts

@app.route('/api/thresholds', methods=['GET', 'POST'])
def api_thresholds():
    global _persistent_thresholds
    
    if request.method == 'POST':
        data = request.get_json() or {}
        with _threshold_lock:
            for key in ['cpu_threshold', 'gpu_threshold', 'battery_threshold', 'temperature_threshold']:
                if key in data:
                    try:
                        _persistent_thresholds[key] = float(data[key])
                    except (ValueError, TypeError):
                        pass
        return jsonify({'success': True, 'thresholds': _persistent_thresholds}), 200
    else:
        with _threshold_lock:
            return jsonify(_persistent_thresholds), 200

@app.route('/api/export-csv', methods=['GET'])
def api_export_csv():
    """Export collected metrics as CSV"""
    try:
        if not csv_data_buffer:
            return jsonify({'error': 'No data available'}), 400
        
        # Create CSV in memory
        import io
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=csv_data_buffer[0].keys())
        writer.writeheader()
        writer.writerows(csv_data_buffer)
        
        response = app.response_class(
            response=output.getvalue(),
            status=200,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment;filename=system_metrics.csv"}
        )
        return response
    except Exception as e:
        app.logger.error(f"CSV export error: {e}")
        return jsonify({'error': str(e)}), 500

# ---------------- background monitoring (with prediction) ----------------
def background_monitoring():
    """Improved monitoring with better error handling and disconnect recovery"""
    global cpu_history, memory_history, disk_history, network_history, gpu_history, battery_history, latest_system_state, monitoring_running

    consecutive_errors = 0
    while monitoring_running:
        try:
            system_info = get_system_info()
            alerts = check_alerts(system_info)

            # update in-memory history
            latest_system_state = system_info
            cpu_history.append({'timestamp': system_info['timestamp'], 'value': system_info['cpu']['percent']})
            memory_history.append({'timestamp': system_info['timestamp'], 'value': system_info['memory']['percent']})
            disk_history.append({'timestamp': system_info['timestamp'], 'value': system_info['disk']['percent']})

            if system_info.get('network', {}).get('io'):
                network_history.append({
                    'timestamp': system_info['timestamp'],
                    'bytes_sent': system_info['network']['io'].get('bytes_sent'),
                    'bytes_recv': system_info['network']['io'].get('bytes_recv')
                })

            if system_info.get('gpu'):
                gpu_history.append({
                    'timestamp': system_info['timestamp'],
                    'gpus': [{'id': g.get('id'), 'utilization': g.get('utilization')} for g in system_info.get('gpu', [])]
                })
            else:
                gpu_history.append({'timestamp': system_info['timestamp'], 'gpus': []})

            if system_info.get('battery'):
                battery_history.append({'timestamp': system_info['timestamp'], 'value': system_info['battery'].get('percent')})

            # trim histories
            for hist in [cpu_history, memory_history, disk_history, network_history, gpu_history, battery_history]:
                if len(hist) > 100:
                    hist.pop(0)

            # build sequences for prediction (use last SEQ_LEN from history)
            cpu_vals = [h['value'] for h in cpu_history[-SEQ_LEN:]] if cpu_history else []
            gpu_vals = []
            for entry in gpu_history[-SEQ_LEN:]:
                g = entry.get('gpus', [])
                if g:
                    try:
                        gpu_vals.append(float(np.mean([gg.get('utilization', 0.0) for gg in g])))
                    except Exception:
                        gpu_vals.append(0.0)
                else:
                    gpu_vals.append(0.0)

            # predict next step
            cpu_pred, gpu_pred = predict_once(cpu_vals, gpu_vals)
            
            cpu_pred = None if (cpu_pred is None or np.isnan(cpu_pred)) else float(cpu_pred)
            gpu_pred = None if (gpu_pred is None or np.isnan(gpu_pred)) else float(gpu_pred)

            payload = {
                'system_info': system_info,
                'alerts': alerts,
                'predictions': {
                    'cpu': cpu_pred,
                    'gpu': gpu_pred,
                    'cpu_predicted': cpu_pred,
                    'gpu_predicted': gpu_pred
                },
                'history': {
                    'cpu': cpu_history[-20:],
                    'memory': memory_history[-20:],
                    'disk': disk_history[-20:],
                    'network': network_history[-20:],
                    'gpu': gpu_history[-20:],
                    'battery': battery_history[-20:]
                }
            }

            try:
                socketio.emit('system_update', payload)
                consecutive_errors = 0  # Reset error counter on success
            except Exception as e:
                consecutive_errors += 1
                app.logger.warning(f"socketio.emit failed (attempt {consecutive_errors}): {e}")
                if consecutive_errors > 5:
                    app.logger.error("Too many consecutive emit failures, restarting socketio...")
                    consecutive_errors = 0

            time.sleep(2)
        except Exception as e:
            app.logger.exception(f"Error in background monitoring: {e}")
            time.sleep(5)

    print("Background monitoring thread terminated.")

# ---------------- audit helper & action endpoints (NEW) ----------------
def audit_log(action: str, details: dict):
    """Append a timestamped audit line to audit.log"""
    try:
        line = f"{datetime.now().isoformat()} ACTION {action} {json.dumps(details)}\n"
        with open('audit.log', 'a') as f:
            f.write(line)
    except Exception:
        app.logger.exception("Failed to write audit log")

def _is_local_request(req):
    """Allow only localhost requests to action endpoints by default"""
    addr = req.remote_addr
    return addr in ('127.0.0.1', '::1', 'localhost')

@app.route('/api/action/kill_process', methods=['POST'])
def api_action_kill():
    """
    Request body: { "pid": 1234, "confirm": true }
    Only allowed from localhost and requires confirm:true.
    """
    data = request.get_json() or {}
    pid = data.get('pid')
    confirm = data.get('confirm', False)

    audit_entry = {"endpoint": "kill_process", "request": data, "remote": request.remote_addr}
    if not _is_local_request(request):
        audit_log("kill_process_blocked", audit_entry)
        return jsonify({'success': False, 'error': 'Action not allowed from remote address'}), 403

    if not confirm:
        audit_log("kill_process_noconfirm", audit_entry)
        return jsonify({'success': False, 'error': 'Confirmation required'}), 400

    try:
        pid = int(pid)
    except Exception:
        audit_log("kill_process_badpid", audit_entry)
        return jsonify({'success': False, 'error': 'Invalid pid'}), 400

    try:
        os.kill(pid, signal.SIGTERM)
        audit_log("kill_process_executed", {"pid": pid, "remote": request.remote_addr})
        return jsonify({'success': True, 'message': f'Process {pid} terminated (SIGTERM)'}), 200
    except PermissionError as e:
        audit_log("kill_process_permerror", {"pid": pid, "error": str(e)})
        return jsonify({'success': False, 'error': 'Permission denied'}), 500
    except ProcessLookupError as e:
        audit_log("kill_process_notfound", {"pid": pid, "error": str(e)})
        return jsonify({'success': False, 'error': f'Process {pid} not found'}), 404
    except Exception as e:
        audit_log("kill_process_error", {"pid": pid, "error": str(e)})
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/action/restart_service', methods=['POST'])
def api_action_restart_service():
    """
    Request body: { "service": "nginx", "confirm": true }
    Attempts to restart named service using system tools (systemctl/service).
    Only allowed from localhost and requires confirm:true.
    """
    data = request.get_json() or {}
    service = data.get('service')
    confirm = data.get('confirm', False)
    audit_entry = {"endpoint": "restart_service", "request": data, "remote": request.remote_addr}

    if not _is_local_request(request):
        audit_log("restart_service_blocked", audit_entry)
        return jsonify({'success': False, 'error': 'Action not allowed from remote address'}), 403
    if not confirm:
        audit_log("restart_service_noconfirm", audit_entry)
        return jsonify({'success': False, 'error': 'Confirmation required'}), 400
    if not service:
        audit_log("restart_service_noservice", audit_entry)
        return jsonify({'success': False, 'error': 'Missing service name'}), 400

    try:
        # prefer systemctl if available
        sysctl_path = shutil.which('systemctl')
        if sysctl_path:
            res = subprocess.run(['systemctl', 'restart', service], capture_output=True, text=True, timeout=30)
            if res.returncode == 0:
                audit_log("restart_service_executed", {"service": service, "method": "systemctl"})
                return jsonify({'success': True, 'message': f'Service {service} restarted (systemctl).'}), 200
            else:
                # include stderr
                audit_log("restart_service_failed", {"service": service, "method": "systemctl", "stderr": res.stderr})
                return jsonify({'success': False, 'error': res.stderr.strip() or 'systemctl failed'}), 500
        else:
            svc_path = shutil.which('service')
            if svc_path:
                res = subprocess.run(['service', service, 'restart'], capture_output=True, text=True, timeout=30)
                if res.returncode == 0:
                    audit_log("restart_service_executed", {"service": service, "method": "service"})
                    return jsonify({'success': True, 'message': f'Service {service} restarted (service).'}), 200
                else:
                    audit_log("restart_service_failed", {"service": service, "method": "service", "stderr": res.stderr})
                    return jsonify({'success': False, 'error': res.stderr.strip() or 'service restart failed'}), 500
            else:
                audit_log("restart_service_unsupported", {"service": service})
                return jsonify({'success': False, 'error': 'Service management tools not available on this platform'}), 400
    except Exception as e:
        audit_log("restart_service_error", {"service": service, "error": str(e)})
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/action/cleanup_tmp', methods=['POST'])
def api_action_cleanup_tmp():
    """
    Request body: { "path": "/tmp", "older_than_days": 7, "confirm": true }
    POSIX only; deletes files older than `older_than_days` using find -mtime +N -delete.
    Only allowed from localhost and requires confirm:true.
    """
    data = request.get_json() or {}
    path = data.get('path', '/tmp')
    older_than_days = int(data.get('older_than_days', 7))
    confirm = data.get('confirm', False)
    audit_entry = {"endpoint": "cleanup_tmp", "request": data, "remote": request.remote_addr}

    if not _is_local_request(request):
        audit_log("cleanup_tmp_blocked", audit_entry)
        return jsonify({'success': False, 'error': 'Action not allowed from remote address'}), 403
    if not confirm:
        audit_log("cleanup_tmp_noconfirm", audit_entry)
        return jsonify({'success': False, 'error': 'Confirmation required'}), 400

    if os.name == 'nt':
        audit_log("cleanup_tmp_unsupported_windows", audit_entry)
        return jsonify({'success': False, 'error': 'Cleanup not supported on Windows via this endpoint'}), 400

    # Security: ensure path is absolute and within /tmp or explicitly allowed
    path = os.path.abspath(path)
    if not path.startswith('/tmp') and path != '/var/tmp':
        audit_log("cleanup_tmp_disallowed_path", {"path": path})
        return jsonify({'success': False, 'error': 'Path not allowed for automated cleanup (only /tmp or /var/tmp)'}), 400

    try:
        # Use find to remove files older than N days (POSIX)
        cmd = ['find', path, '-mindepth', '1', '-mtime', f'+{older_than_days}', '-delete']
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode == 0:
            audit_log("cleanup_tmp_executed", {"path": path, "older_than_days": older_than_days})
            return jsonify({'success': True, 'message': f'Cleanup of {path} older than {older_than_days} days executed.'}), 200
        else:
            audit_log("cleanup_tmp_failed", {"path": path, "stderr": res.stderr})
            return jsonify({'success': False, 'error': res.stderr.strip() or 'cleanup failed'}), 500
    except Exception as e:
        audit_log("cleanup_tmp_error", {"path": path, "error": str(e)})
        return jsonify({'success': False, 'error': str(e)}), 500

# ---------------- Local analysis helper (REPLACED) ----------------
def analyze_system_data(user_prompt: str, system_metrics: dict):
    """Local system analyzer with suggestion generation"""
    try:
        p = (user_prompt or "").strip().lower()
        m = system_metrics or {}

        # component intent detection
        intent_components = set()
        if any(k in p for k in ['cpu', 'processor', 'core']):
            intent_components.add('cpu')
        if any(k in p for k in ['gpu', 'graphics', 'vram']):
            intent_components.add('gpu')
        if any(k in p for k in ['mem', 'memory', 'ram']):
            intent_components.add('memory')
        if any(k in p for k in ['disk', 'storage', 'space']):
            intent_components.add('disk')
        if any(k in p for k in ['temperature', 'temp', 'thermal']):
            intent_components.add('temperature')
        if any(k in p for k in ['process', 'processes', 'top', 'proc']):
            intent_components.add('processes')

        # safe getters
        def safe_get(path, default=None):
            try:
                cur = m
                for part in path.split('.'):
                    if cur is None:
                        return default
                    cur = cur.get(part, None)
                return cur if cur is not None else default
            except Exception:
                return default

        # Collect metrics safely
        cpu = None
        try:
            cpu = float(safe_get('cpu.percent', None)) if safe_get('cpu', None) else None
        except Exception:
            cpu = None

        per_cpu = safe_get('cpu.per_cpu', None)
        top_procs = safe_get('cpu.top_processes', []) or []
        mem_pct = None
        try:
            mem_pct = float(safe_get('memory.percent', None)) if safe_get('memory', None) else None
        except Exception:
            mem_pct = None

        mem_used = safe_get('memory.used', None)
        mem_total = safe_get('memory.total', None)

        disk_pct = None
        try:
            disk_pct = float(safe_get('disk.percent', None)) if safe_get('disk', None) else None
        except Exception:
            disk_pct = None

        disk_free = safe_get('disk.free', None)
        disk_total = safe_get('disk.total', None)

        gpus = safe_get('gpu', []) or []
        temps = safe_get('temperatures', {}) or {}
        battery = safe_get('battery', None)
        ts = safe_get('timestamp', None)

        # --- format helpers ---
        def fmt_pct(x):
            try:
                return f"{float(x):.1f}%"
            except Exception:
                return str(x) if x is not None else "N/A"

        def fmt_bytes(b):
            try:
                b = float(b)
                for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
                    if b < 1024:
                        return f"{b:.1f}{unit}"
                    b /= 1024
                return f"{b:.1f}PB"
            except Exception:
                return str(b) if b is not None else "N/A"

        # --- summary text ---
        parts = []
        if cpu is not None:
            parts.append(f"CPU {fmt_pct(cpu)}")
        if mem_pct is not None:
            parts.append(f"Mem {fmt_pct(mem_pct)}")
        if disk_pct is not None:
            parts.append(f"Disk {fmt_pct(disk_pct)}")
        if gpus:
            try:
                avg_gpu = float(np.mean([g.get('utilization', 0.0) for g in gpus]))
                parts.append(f"GPU {fmt_pct(avg_gpu)}")
            except Exception:
                pass
        summary_text = (" | ".join(parts) + (f" (measured at {ts})" if ts else "")) if parts else "No system metrics available."

        # --- build suggestions heuristics (collect all, then filter by intent) ---
        suggestions = []
        explanation = []

        # CPU suggestions
        try:
            if cpu is not None and cpu > 80 and len(top_procs) > 0:
                top = top_procs[0]
                tname = top.get('name') or top.get('cmdline') or 'unknown'
                tpid = top.get('pid')
                tcpu = top.get('cpu_percent', None)
                if tpid and tcpu is not None:
                    suggestions.append({
                        "id": f"kill-topproc-{tpid}",
                        "component": "cpu",
                        "text": f"Terminate high-CPU process '{tname}' (PID {tpid}) using ~{float(tcpu):.1f}% CPU.",
                        "confidence": 0.78,
                        "risk": "medium",
                        "action": {"type": "kill_process", "pid": int(tpid), "signal": "SIGTERM"},
                        "evidence": [f"total_cpu={cpu}", f"proc_cpu={tcpu}", f"proc_name={tname}"]
                    })
                    explanation.append(f"Top process {tname} (PID {tpid}) reported at ~{tcpu}% CPU while total CPU is {cpu}%")
        except Exception:
            pass

        # Restart common services (map to cpu/memory)
        try:
            svc_candidates = {
                "apache2": "apache2",
                "httpd": "httpd",
                "nginx": "nginx",
                "mysql": "mysql",
                "mariadb": "mariadbd",
                "postgres": "postgres"
            }
            present_services = set()
            proc_names = [ (p.get('name') or '').lower() for p in top_procs ]
            for p_name in proc_names:
                for key, svc in svc_candidates.items():
                    if key in p_name:
                        present_services.add(svc)

            if (cpu is not None and cpu > 70) or (mem_pct is not None and mem_pct > 80):
                for svc in present_services:
                    suggestions.append({
                        "id": f"restart-svc-{svc}",
                        "component": "cpu",  # also relevant to memory
                        "text": f"Restart service '{svc}' (detected in process list) — can free resources for web/db workloads.",
                        "confidence": 0.6,
                        "risk": "medium",
                        "action": {"type": "restart_service", "service": svc},
                        "evidence": [f"service_detected={svc}", f"cpu={cpu}", f"mem={mem_pct}"]
                    })
                    explanation.append(f"Service {svc} detected and system load is elevated (cpu={cpu}, mem={mem_pct})")
        except Exception:
            pass

        # Reduce monitoring refresh (cpu)
        try:
            if cpu is not None and cpu > 75:
                suggestions.append({
                    "id": "reduce-refresh-5s",
                    "component": "cpu",
                    "text": "Reduce monitoring refresh frequency to 5s to lower monitoring overhead.",
                    "confidence": 0.5,
                    "risk": "low",
                    "action": {"type": "adjust_refresh", "interval_seconds": 5},
                    "evidence": [f"cpu={cpu}"]
                })
                explanation.append("High CPU detected — lowering monitoring frequency may reduce overhead.")
        except Exception:
            pass

        # Cleanup /tmp (disk)
        try:
            if disk_pct is not None and disk_pct > 85:
                suggestions.append({
                    "id": "cleanup-tmp",
                    "component": "disk",
                    "text": "Disk usage is high — consider cleaning /tmp and rotating old logs (remove files older than 7 days).",
                    "confidence": 0.65,
                    "risk": "low",
                    "action": {"type": "cleanup_tmp", "path": "/tmp", "older_than_days": 7},
                    "evidence": [f"disk_percent={disk_pct}", f"disk_free={fmt_bytes(disk_free)}"]
                })
                explanation.append(f"Disk usage at {disk_pct}%, cleanup recommended.")
        except Exception:
            pass

        # Swap advice (memory)
        try:
            if mem_pct is not None and mem_pct > 90:
                suggestions.append({
                    "id": "increase-swap",
                    "component": "memory",
                    "text": "Memory usage critical — consider increasing swap or restarting memory-heavy services. (Informational.)",
                    "confidence": 0.5,
                    "risk": "low",
                    "action": {"type": "increase_swap_advice"},
                    "evidence": [f"mem_percent={mem_pct}"]
                })
                explanation.append(f"Memory critical at {mem_pct}%.")
        except Exception:
            pass

        # GPU suggestions
        try:
            if gpus:
                for g in gpus:
                    util = g.get('utilization')
                    temp = g.get('temperature')
                    gid = g.get('id', '?')
                    if util is not None and util > 90:
                        suggestions.append({
                            "id": f"gpu-high-util-{gid}",
                            "component": "gpu",
                            "text": f"GPU {gid} utilization is high ({util}%) — consider stopping GPU-heavy tasks.",
                            "confidence": 0.6,
                            "risk": "medium",
                            "action": {"type": "stop_gpu_jobs", "gpu_id": gid},
                            "evidence": [f"gpu_util={util}"]
                        })
                        explanation.append(f"GPU {gid} util {util}%")
                    if temp is not None and temp > 85:
                        suggestions.append({
                            "id": f"gpu-high-temp-{gid}",
                            "component": "gpu",
                            "text": f"GPU {gid} temperature high ({temp}°C) — reduce workload or check cooling.",
                            "confidence": 0.7,
                            "risk": "medium",
                            "action": {"type": "reduce_gpu_load", "gpu_id": gid},
                            "evidence": [f"gpu_temp={temp}"]
                        })
                        explanation.append(f"GPU {gid} temp {temp}°C")
        except Exception:
            pass

        # Network / battery generic suggestions (if needed you can add heuristics)
        # For now we add none unless metrics require it.

        # --- deduplicate (preserve order) ---
        seen = set()
        uniq_suggestions = []
        for s in suggestions:
            sid = s.get('id')
            if sid and sid not in seen:
                uniq_suggestions.append(s)
                seen.add(sid)

        # --- If user requested specific components, filter suggestions to those components ---
        if intent_components:
            filtered = [s for s in uniq_suggestions if s.get('component') in intent_components]
        else:
            filtered = uniq_suggestions

        # --- If a component was requested but we found nothing, add component-specific safe fallbacks ---
        if intent_components and not filtered:
            # component -> fallback mapping (safe / informational or low-risk endpoints)
            for comp in sorted(intent_components):
                if comp == 'cpu':
                    # Suggest reduce refresh and inspect top process
                    if cpu is not None:
                        filtered.append({
                            "id": "fb-cpu-reduce-refresh",
                            "component": "cpu",
                            "text": "Reduce monitoring refresh frequency to 5s to lower overhead (non-destructive).",
                            "confidence": 0.3,
                            "risk": "low",
                            "action": {"type": "adjust_refresh", "interval_seconds": 5},
                            "evidence": ["fallback_cpu"]
                        })
                    if top_procs:
                        top = top_procs[0]
                        tname = top.get('name') or top.get('cmdline') or 'unknown'
                        tpid = top.get('pid', None)
                        if tpid:
                            filtered.append({
                                "id": f"fb-cpu-inspect-kill-{tpid}",
                                "component": "cpu",
                                "text": f"Inspect or terminate top process '{tname}' (PID {tpid}) if safe.",
                                "confidence": 0.35,
                                "risk": "medium",
                                "action": {"type": "kill_process", "pid": int(tpid), "signal": "SIGTERM"},
                                "evidence": ["fallback_cpu_topproc"]
                            })
                elif comp == 'memory':
                    filtered.append({
                        "id": "fb-memory-swap",
                        "component": "memory",
                        "text": "Consider adding a swap file or restarting memory-heavy services (informational).",
                        "confidence": 0.3,
                        "risk": "low",
                        "action": {"type": "increase_swap_advice"},
                        "evidence": ["fallback_memory"]
                    })
                elif comp == 'disk':
                    filtered.append({
                        "id": "fb-disk-cleanup",
                        "component": "disk",
                        "text": "Consider cleaning /tmp and rotating logs (remove files older than 7 days).",
                        "confidence": 0.35,
                        "risk": "low",
                        "action": {"type": "cleanup_tmp", "path": "/tmp", "older_than_days": 7},
                        "evidence": ["fallback_disk"]
                    })
                elif comp == 'gpu':
                    filtered.append({
                        "id": "fb-gpu-inspect",
                        "component": "gpu",
                        "text": "Inspect GPU jobs and reduce GPU-heavy workloads if necessary (informational).",
                        "confidence": 0.3,
                        "risk": "low",
                        "action": {"type": "inspect_gpu_jobs"},
                        "evidence": ["fallback_gpu"]
                    })
                elif comp == 'network':
                    filtered.append({
                        "id": "fb-network-inspect",
                        "component": "network",
                        "text": "Inspect network interfaces and connections (informational).",
                        "confidence": 0.25,
                        "risk": "low",
                        "action": {"type": "inspect_network"},
                        "evidence": ["fallback_network"]
                    })
                elif comp == 'battery':
                    filtered.append({
                        "id": "fb-battery-check",
                        "component": "battery",
                        "text": "Check battery status and power settings (informational).",
                        "confidence": 0.25,
                        "risk": "low",
                        "action": {"type": "inspect_battery"},
                        "evidence": ["fallback_battery"]
                    })
                elif comp == 'processes':
                    filtered.append({
                        "id": "fb-process-inspect",
                        "component": "processes",
                        "text": "Inspect running processes to identify resource-heavy tasks (informational).",
                        "confidence": 0.25,
                        "risk": "low",
                        "action": {"type": "inspect_processes"},
                        "evidence": ["fallback_processes"]
                    })
                elif comp == 'temperature':
                    filtered.append({
                        "id": "fb-temp-inspect",
                        "component": "temperature",
                        "text": "Inspect temperature sensors and ensure adequate cooling (informational).",
                        "confidence": 0.25,
                        "risk": "low",
                        "action": {"type": "inspect_temperatures"},
                        "evidence": ["fallback_temperature"]
                    })

        # If no intent restriction and still no suggestions, add general fallbacks
        if not intent_components and not filtered:
            filtered = [
                {
                    "id": "fallback-reduce-refresh",
                    "component": "cpu",
                    "text": "Reduce monitoring refresh to 5s to lower monitoring overhead.",
                    "confidence": 0.35,
                    "risk": "low",
                    "action": {"type": "adjust_refresh", "interval_seconds": 5},
                    "evidence": ["fallback_general"]
                },
                {
                    "id": "fallback-cleanup-tmp",
                    "component": "disk",
                    "text": "Consider cleaning /tmp and rotating logs (remove files older than 7 days).",
                    "confidence": 0.4,
                    "risk": "low",
                    "action": {"type": "cleanup_tmp", "path": "/tmp", "older_than_days": 7},
                    "evidence": ["fallback_general"]
                }
            ]
            explanation.append("Provided fallback suggestions because no heuristic matched.")

        # If a tailored text answer is requested for the same prompt, prefer it
        tailored_text = None
        if p:
            if "cpu" in p and ("temp" in p or "temperature" in p):
                for sens_name, entries in temps.items():
                    for entry in entries:
                        label = entry.get('label', '')
                        if 'cpu' in label.lower() or 'package' in label.lower() or 'core' in label.lower():
                            tailored_text = f"CPU temperature {entry.get('current')}°C (sensor {label})"
                            break
                    if tailored_text:
                        break
                if not tailored_text:
                    tailored_text = "CPU temperature not available on this system."
            elif "cpu" in p or "processor" in p:
                parts2 = []
                if cpu is not None:
                    parts2.append(f"Overall CPU: {fmt_pct(cpu)}")
                if per_cpu:
                    try:
                        per = ", ".join(f"{val:.0f}%" for val in (per_cpu[:8] if len(per_cpu) > 8 else per_cpu))
                        parts2.append(f"Per-core (up to 8 shown): {per}")
                    except Exception:
                        pass
                tailored_text = (", ".join(parts2) + (f" (measured at {ts})" if ts else "")) or None
            elif "memory" in p or "ram" in p:
                if mem_pct is not None:
                    t = f"Memory usage: {fmt_pct(mem_pct)}"
                    if mem_used is not None and mem_total is not None:
                        t += f" ({fmt_bytes(mem_used)} / {fmt_bytes(mem_total)})"
                    tailored_text = t
            elif "disk" in p or "storage" in p:
                if disk_pct is not None:
                    t = f"Disk usage: {fmt_pct(disk_pct)}"
                    if disk_free is not None and disk_total is not None:
                        t += f" ({fmt_bytes(disk_free)} free / {fmt_bytes(disk_total)} total)"
                    tailored_text = t
            elif "gpu" in p:
                if gpus:
                    items = []
                    for g in gpus:
                        items.append(f"GPU{g.get('id','?')}: util {fmt_pct(g.get('utilization',0))}, temp {g.get('temperature','N/A')}°C")
                    tailored_text = "; ".join(items)
                else:
                    tailored_text = "No GPU information available."
            elif "temperature" in p or "temp" in p:
                temp_parts = []
                if temps:
                    for name, entries in temps.items():
                        for entry in entries:
                            label = entry.get('label', name)
                            current = entry.get('current')
                            if current is not None:
                                temp_parts.append(f"{label}: {current:.1f}°C")
                if temp_parts:
                    tailored_text = "; ".join(temp_parts)
                else:
                    tailored_text = "No temperature sensor data available."

            # QA trigger for extra test suggestion
            if "test-suggestions" in p and all(s.get('id') != 'test-suggestion-1' for s in filtered):
                filtered.insert(0, {
                    "id": "test-suggestion-1",
                    "component": list(intent_components)[0] if intent_components else "general",
                    "text": "This is a test suggestion: show the interactive Apply flow.",
                    "confidence": 0.1,
                    "risk": "low",
                    "action": {"type": "inspect_processes"},
                    "evidence": ["trigger=test-suggestions"]
                })
                explanation.append("Added test suggestion due to 'test-suggestions' trigger.")

        final_text = tailored_text if tailored_text else summary_text

        return {
            "text": final_text,
            "suggestions": filtered,
            "explanation": explanation or ["summary generated by local analyzer"]
        }

    except Exception as e:
        app.logger.exception("analyze_system_data error: %s", e)
        return {"text": f"Error analyzing metrics: {e}", "suggestions": [], "explanation": []}

# ---------------- routes (unchanged) ----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/cpu')
def cpu_page():
    return render_template('cpu.html')

@app.route('/gpu')
def gpu_page():
    return render_template('gpu.html')

@app.route('/memory')
def memory_page():
    return render_template('memory.html')

@app.route('/network')
def network_page():
    return render_template('network.html')

@app.route('/disk')
def disk_page():
    return render_template('disk.html')

@app.route('/system')
def system_page():
    return render_template('system.html')

@app.route('/alerts')
def alerts_page():
    return render_template('alerts.html')

@app.route('/ai')
def ai_page():
    return render_template('aii.html')

@app.route('/api/system-info')
def api_system_info():
    return jsonify(get_system_info())

@app.route('/api/alerts')
def api_alerts():
    return jsonify(active_alerts)

@app.route('/api/local_query', methods=['POST'])
def api_local_query():
    data = request.get_json()
    user_prompt = data.get('prompt')
    if not user_prompt:
        return jsonify({'response': "Please provide a query."}), 400
    global latest_system_state
    system_metrics = latest_system_state
    if not system_metrics:
        return jsonify({'response': "System metrics are not yet available. Please wait a moment and try again."}), 503
    
    local_response_text = analyze_system_data(user_prompt, system_metrics)
    # local_response_text can be a string or dict; respond with a consistent envelope
    return jsonify({'response': local_response_text})

@app.route('/api/shutdown', methods=['POST'])
def api_shutdown():
    global monitoring_running
    monitoring_running = False
    def shutdown_server():
        func = request.environ.get('werkzeug.server.shutdown')
        if func:
            func()
        else:
            os.kill(os.getpid(), signal.SIGINT)
    shutdown_server()
    print("Server shutdown requested via API.")
    return jsonify({'success': True, 'message': 'Server shutting down...'})

@socketio.on('connect')
def handle_connect():
    system_info = get_system_info()
    with _threshold_lock:
        thresholds = _persistent_thresholds.copy()
    
    emit('system_update', {
        'system_info': system_info,
        'alerts': active_alerts,
        'thresholds': thresholds,
        'history': {
            'cpu': cpu_history[-20:],
            'memory': memory_history[-20:],
            'disk': disk_history[-20:],
            'network': network_history[-20:],
            'gpu': gpu_history[-20:],
            'battery': battery_history[-20:]
        }
    })

@socketio.on('disconnect')
def handle_disconnect():
    pass

@socketio.on('set_threshold')
def handle_set_threshold(data):
    """Update thresholds via socket event - thresholds now persist across reconnections"""
    global _persistent_thresholds
    with _threshold_lock:
        for key in ['cpu_threshold', 'gpu_threshold', 'battery_threshold', 'temperature_threshold']:
            if key in data:
                try:
                    _persistent_thresholds[key] = float(data[key])
                except (ValueError, TypeError):
                    pass
    emit('threshold_updated', _persistent_thresholds.copy())

# ---------------- main ----------------
if __name__ == '__main__':
    # Start background monitor thread
    t = threading.Thread(target=background_monitoring, daemon=True)
    t.start()
    print("System Monitor Dashboard starting...")
    print("Access at: http://localhost:5000")
    # Run server
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)